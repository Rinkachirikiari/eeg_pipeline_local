import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
import torch.nn as nn
from sklearn.svm import SVC

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils.data_utils import load_subject_data
from utils.plot_utils import plot_and_save_confusion_matrix
from eeg_ssl.ssl_utils import save_results  
import config

class WithinSessionSSL:
    def __init__(self, 
                 data_path='./data', 
                 results_path='.eeg_ssl/results', 
                 ssl_model=None, 
                 classifier=None, 
                 model_name="ssl_model",
                 verbose=True):
        """
        Within-Session training for SSL models with validation & classification.

        Args:
            data_path: Path to the directory containing EEG data.
            results_path: Path where results (CM) will be saved.
            ssl_model: Self-supervised learning model (ex: AutoEncoder, SimCLR, BYOL, etc.).
            classifier: Classifier model (ex: SVM, MLP, RandomForest, etc.).
            model_name: Name of the SSL model for saving results.
            verbose: If True, print results for each participant.
        """
        self.data_path = data_path
        self.results_path = results_path  
        self.ssl_model = ssl_model
        self.classifier = classifier
        self.model_name = model_name
        self.verbose = verbose

        # Hyperparameters from config.py
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.learning_rate = config.LEARNING_RATE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Label mapping: 1 -> 0 (audio), 2 -> 1 (pain)
        self.label_mapping = {1: 0, 2: 1}

    def run(self, subject_names=None):
        """
        Runs Within-Session training for each subject with validation accuracy for AE
        and test accuracy for classifier.

        Args:
            subject_names: List of subject names to evaluate. If None, all subjects are used.
        """
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {
            "subjects": {}, 
            "avg_validation_accuracy_AE": 0.0, 
            "avg_test_accuracy_classifier": 0.0
        }
        validation_accuracies_AE = []
        test_accuracies_classifier = []

        with tqdm(total=len(subject_names), desc="Processing Subjects", unit="subject") as pbar:
            for subject_name in subject_names:
                session_folder = os.path.join(self.data_path, subject_name)
                if not os.path.exists(session_folder):
                    print(f"The folder {session_folder} does not exist. Skipped.")
                    continue

                # 🔹 Charger les données EEG du sujet (`session_0` + `session_1`)
                X, y = load_subject_data(subject_name, self.data_path, self.label_mapping)

                # 🔹 Vérifier la forme des données
                if len(X.shape) == 3:
                    seq_len = X.shape[-1]  # Longueur temporelle réelle

                # 🔹 Séparer en `train/valid/test` (70% / 15% / 15%)
                X_train, X_temp, _, y_temp = train_test_split(X, y, test_size=0.3, stratify=y.numpy(), random_state=42)
                X_valid, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

                # 🔹 Création des DataLoaders pour l'AutoEncoder (`train` et `valid`)
                dataset_train = TensorDataset(X_train, X_train)
                dataset_valid = TensorDataset(X_valid, X_valid)
                dataloader_train = DataLoader(dataset_train, batch_size=self.batch_size, shuffle=True)
                dataloader_valid = DataLoader(dataset_valid, batch_size=self.batch_size, shuffle=True)

                # 🔹 Initialiser le modèle SSL
                model = self.ssl_model(input_channels=64, seq_len=seq_len, latent_dim=config.LATENT_DIM).to(self.device)

                optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
                criterion = nn.L1Loss()

                # 🔹 Entraînement du modèle SSL (`train`), suivi de `valid`
                for epoch in range(self.epochs):
                    model.train()
                    total_loss = 0

                    for x, _ in dataloader_train:
                        x = x.to(self.device)
                        optimizer.zero_grad()
                        x_recon = model(x)
                        loss = criterion(x_recon, x)
                        loss.backward()
                        optimizer.step()
                        total_loss += loss.item()

                    # 🔹 Validation de l'AE : Accuracy sur `valid`
                    model.eval()
                    correct = 0
                    total = 0

                    with torch.no_grad():
                        for x, _ in dataloader_valid:
                            x = x.to(self.device)
                            x_recon = model(x)
                            correct += (torch.argmax(x_recon, dim=-1) == torch.argmax(x, dim=-1)).sum().item()
                            total += x.shape[0]  

                    valid_acc_AE = correct / total
                    validation_accuracies_AE.append(valid_acc_AE)

                    if self.verbose:
                        print(f"🔹 Sujet {subject_name} - Epoch {epoch+1}/{self.epochs}, Train Loss: {total_loss / len(dataloader_train):.6f}, Valid Accuracy AE: {valid_acc_AE:.4f}")

                # 🔹 Extraction des embeddings sur `test`
                model.eval()
                with torch.no_grad():
                    embeddings_test = model.extract_features(X_test.to(self.device)).cpu().numpy()
                    
                if isinstance(self.classifier(), SVC):
                    if len(embeddings_test.shape) > 2:
                        embeddings_test = embeddings_test.reshape(embeddings_test.shape[0], -1)  # Aplatir pour SVM

                # 🔹 Entraîner le classificateur sur `test`
                classifier = self.classifier()
                classifier.fit(embeddings_test, y_test.numpy())

                # 🔹 Tester le modèle sur `test`
                y_test_pred = classifier.predict(embeddings_test)
                test_acc_classifier = accuracy_score(y_test.numpy(), y_test_pred)
                test_accuracies_classifier.append(test_acc_classifier)

                # 🔹 Stocker les résultats pour chaque sujet
                all_results["subjects"][subject_name] = {
                    "validation_accuracy_AE": valid_acc_AE,
                    "test_accuracy_classifier": test_acc_classifier
                }

                print(f"\n✅ Sujet {subject_name} - Valid Accuracy AE: {valid_acc_AE:.4f} | Test Accuracy Classifier: {test_acc_classifier:.4f}")


                save_results(
                        results_path=self.results_path,
                        model_name=self.model_name,
                        subject_name=subject_name,
                        validation_accuracy_AE=valid_acc_AE,
                        test_accuracy_classifier=test_acc_classifier,
                        model_state_dict=model.state_dict(),
                        epochs=self.epochs,
                        learning_rate=self.learning_rate,
                        batch_size=self.batch_size
                )
                
                plot_and_save_confusion_matrix(
                    results_path=self.results_path,
                    model_name=self.model_name,
                    subject_name=subject_name,
                    y_true=y_test.numpy(),
                    y_pred=y_test_pred
                )

                pbar.update(1)

        # 🔹 Calculer les moyennes sur tous les sujets
        all_results["avg_validation_accuracy_AE"] = np.mean(validation_accuracies_AE)
        all_results["avg_test_accuracy_classifier"] = np.mean(test_accuracies_classifier)

        print(f"\n🔥 Average Validation Accuracy (AE): {all_results['avg_validation_accuracy_AE']:.4f}")
        print(f"🎯 Average Test Accuracy (Classifier): {all_results['avg_test_accuracy_classifier']:.4f}")

        return all_results

    def _get_available_subjects(self):
        """
        Helper function to retrieve available subject folders.

        Returns:
            List of subject folder names.
        """
        return [
            name for name in os.listdir(self.data_path)
            if os.path.isdir(os.path.join(self.data_path, name)) and not name.startswith('__')
        ]
