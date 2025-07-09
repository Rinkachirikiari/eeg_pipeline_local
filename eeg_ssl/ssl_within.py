import os
import torch
import numpy as np
import sys
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.model_selection import KFold, train_test_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils.data_utils import load_subject_data, fit_scaler_and_transform_train, transform_set
from utils.plot_utils import plot_training_curves_by_fold, plot_and_save_confusion_matrix
from utils.train_utils import EarlyStopping
from eeg_ssl.ssl_utils import save_results, select_loss_from_model_name
from eeg_ssl.ssl_classifiers.MLP import MLPClassifier
import config

class WithinSessionSSL:
    def __init__(self, 
                 data_path='./data', 
                 results_path='.eeg_ssl/results', 
                 ssl_model=None, 
                 classifier=None,
                 loss_fn=None,
                 n_splits=3,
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
        
        self.loss_fn = loss_fn
        self.n_splits = n_splits
        self.model_name = model_name
        self.verbose = verbose

        # Hyperparameters from config.py
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.learning_rate = config.LEARNING_RATE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Label mapping: 1 -> 0 (audio), 2 -> 1 (pain)
        self.label_mapping = {1: 0, 2: 1}
        
        if self.loss_fn is None:
            self.loss_fn = select_loss_from_model_name(self.model_name)
            print(f"📚 Using loss function: {getattr(self.loss_fn, '__name__', self.loss_fn.__class__.__name__)}")
            sys.stdout.flush()



    def run(self, subject_names=None):
        """
        Runs Within-Session training for each subject with validation accuracy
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
            "reconstruction_loss": 0.0, 
            "test_accuracy": 0.0
        }
        all_val_losses, all_test_accuracies = [], []

        with tqdm(total=len(subject_names), desc="Processing Subjects", unit="subject") as pbar:
            for subject_name in subject_names:
                session_folder = os.path.join(self.data_path, subject_name)

                result_file = os.path.join(self.results_path, self.model_name, subject_name,
                                       f"{subject_name}_results.json")
                if os.path.exists(result_file):
                    print(f"✅ Résultats déjà existants pour {subject_name}, passage au suivant.")
                    continue

                if not os.path.exists(session_folder):
                    print(f"The folder {session_folder} does not exist. Skipped.")
                    sys.stdout.flush()
                    continue

                # 🔹 Charger les données EEG du sujet (`session_0` + `session_1`)
                X, y = load_subject_data(subject_name, self.data_path, self.label_mapping)
                
                # 🔹 Vérifier la forme des données
                if len(X.shape) == 3:
                    seq_len = X.shape[-1]  # Longueur temporelle réelle

                X_main, X_test, _, y_test = train_test_split(X, y, test_size=0.15, stratify=y.numpy(), random_state=42)
                
                fold_data = []
                kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
                
                for fold, (train_idx, valid_idx) in enumerate(kf.split(X_main)):
                    print(f"\n📁 Sujet: {subject_name} | Fold {fold+1}/{self.n_splits}")
                    sys.stdout.flush()
                    X_train, X_valid = X_main[train_idx], X_main[valid_idx]

                    X_train, scaler, shape_info = fit_scaler_and_transform_train(X_train, is_ml_model=False)
                    X_valid = transform_set(X_valid, scaler, is_ml_model=False, shape_info=shape_info)
                    X_test_scaled = transform_set(X_test, scaler, is_ml_model=False, shape_info=shape_info)

                    dataloader_train = DataLoader(TensorDataset(X_train, X_train), batch_size=self.batch_size, shuffle=True)
                    dataloader_valid = DataLoader(TensorDataset(X_valid, X_valid), batch_size=self.batch_size, shuffle=False)

                    model = self.ssl_model(input_channels=64, seq_len=seq_len, latent_dim=config.LATENT_DIM).to(self.device)
                    optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
                    early_stopper = EarlyStopping(patience=config.PATIENCE, min_delta=0.001)
                    
                    train_losses_by_epoch = []
                    val_losses_by_epoch = []

                    for epoch in range(self.epochs):
                        model.train()
                        epoch_loss = 0

                        for x, _ in dataloader_train:
                            x = x.to(self.device)
                            output = model(x)
                            x_recon = output[0] if isinstance(output, tuple) else output

                            if x_recon.shape[-1] != x.shape[-1]:
                                min_len = min(x_recon.shape[-1], x.shape[-1])
                                x_recon = x_recon[..., :min_len]
                                x = x[..., :min_len]

                            loss = self.loss_fn(x_recon, x)
                            loss.backward()
                            optimizer.step()
                            optimizer.zero_grad()
                            epoch_loss += loss.item()

                        avg_epoch_train_loss = epoch_loss / len(dataloader_train)
                        train_losses_by_epoch.append(avg_epoch_train_loss)

                        # 🔍 Validation
                        model.eval()
                        val_loss = 0
                        with torch.no_grad():
                            for x, _ in dataloader_valid:
                                x = x.to(self.device)
                                output = model(x)
                                x_recon = output[0] if isinstance(output, tuple) else output
                                if x_recon.shape[-1] != x.shape[-1]:
                                    min_len = min(x_recon.shape[-1], x.shape[-1])
                                    x_recon = x_recon[..., :min_len]
                                    x = x[..., :min_len]
                                val_loss += self.loss_fn(x_recon, x).item()

                        avg_val_loss = val_loss / len(dataloader_valid)
                        fold_data.append({
                            "val_loss": avg_val_loss,
                            "model": model
                        })
                        val_losses_by_epoch.append(avg_val_loss)

                        print(f"🔹 Epoch {epoch+1:02}/{self.epochs} | Train Loss: {avg_epoch_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
                        sys.stdout.flush()
                        
                        if early_stopper(avg_val_loss):
                            print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                            sys.stdout.flush()
                            break
                        
                    plot_training_curves_by_fold(
                        results_path="./eeg_pipeline_local/results",
                        model_name=self.model_name,
                        session_name=subject_name,
                        train_losses=train_losses_by_epoch,
                        valid_losses=val_losses_by_epoch,
                        k_fold=fold + 1)

                    
                best_fold = min(fold_data, key=lambda d: d["val_loss"])
                print(f"🏆 Best fold selected (Val Loss = {best_fold['val_loss']:.6f})")
                sys.stdout.flush()
                best_model = best_fold["model"]
                    
                # Embeddings + classification sur test
                with torch.no_grad():
                    embeddings = best_model.extract_features(X_test_scaled.to(self.device)).cpu().numpy()
                
                print(self.classifier.__name__)
                if self.classifier.__name__ == "MLPClassifier":
                    
                    # Split embeddings for supervised training
                    X_train_embed, X_val_embed, y_train_embed, y_val_embed = train_test_split(
                        embeddings, y_test.numpy(), test_size=0.2, random_state=42, stratify=y_test.numpy()
                    )

                    device = self.device
                    model_clf = self.classifier(input_dim=X_train_embed.shape[1], num_classes=2).to(device)

                    criterion = nn.CrossEntropyLoss()
                    optimizer = torch.optim.Adam(model_clf.parameters(), lr=0.0005)
                    num_epochs = 100

                    X_train_tensor = torch.tensor(X_train_embed, dtype=torch.float32).to(device)
                    y_train_tensor = torch.tensor(y_train_embed, dtype=torch.long).to(device)
                    X_val_tensor   = torch.tensor(X_val_embed, dtype=torch.float32).to(device)
                    y_val_tensor   = torch.tensor(y_val_embed, dtype=torch.long).to(device)

                    for epoch in range(num_epochs):
                        model_clf.train()
                        optimizer.zero_grad()
                        outputs = model_clf(X_train_tensor)
                        loss = criterion(outputs, y_train_tensor)
                        loss.backward()
                        optimizer.step()

                        if epoch % 10 == 0 or epoch == num_epochs - 1:
                            model_clf.eval()
                            with torch.no_grad():
                                val_outputs = model_clf(X_val_tensor)
                                val_loss = criterion(val_outputs, y_val_tensor).item()
                            print(f"🧠 Epoch {epoch} - Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}")

                    # 🔍 Final evaluation on full test embeddings
                    model_clf.eval()
                    X_test_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
                    with torch.no_grad():
                        logits = model_clf(X_test_tensor)
                        test_preds = torch.argmax(logits, dim=1).cpu().numpy()
                        test_acc = accuracy_score(y_test.numpy(), test_preds)

                else:
                    # 🔁 Standard sklearn classifier
                    if isinstance(self.classifier(), SVC) and embeddings.ndim > 2:
                        embeddings = embeddings.reshape(embeddings.shape[0], -1)

                    clf = self.classifier()
                    clf.fit(embeddings, y_test.numpy())
                    test_preds = clf.predict(embeddings)
                    test_acc = accuracy_score(y_test.numpy(), test_preds)

                    
                plot_and_save_confusion_matrix(
                        results_path=self.results_path,
                        model_name=self.model_name,
                        subject_name=f"{subject_name}",
                        y_true=y_test.numpy(),
                        y_pred=test_preds
                    )

                all_val_losses.append(best_fold["val_loss"])
                all_test_accuracies.append(test_acc)
                
                all_results["subjects"][subject_name] = {
                    "reconstruction_loss": best_fold["val_loss"],
                    "test_accuracy": test_acc
                }
                
                save_results(
                    results_path=self.results_path,
                    model_name=self.model_name,
                    subject_name=subject_name,
                    reconstruction_loss=best_fold["val_loss"],
                    test_accuracy_classifier=test_acc,
                    model_state_dict=best_model.state_dict(),
                    epochs=self.epochs,
                    learning_rate=self.learning_rate,
                    batch_size=self.batch_size
                )

                pbar.update(1)

        all_results["reconstruction_loss"] = np.mean(all_val_losses)
        all_results["test_accuracy"] = np.mean(all_test_accuracies)

        print(f"\n🔥 Average Reconstruction Loss : {all_results['reconstruction_loss']:.6f}")
        print(f"🎯 Average Test Accuracy (Classifier): {all_results['test_accuracy']:.6f}")
        sys.stdout.flush()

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
