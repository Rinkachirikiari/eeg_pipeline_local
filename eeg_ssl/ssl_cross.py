import os
import torch
import sys
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils.data_utils import load_subject_data, fit_scaler_and_transform_train, transform_set, prepare_dataloader
from utils.plot_utils import plot_and_save_confusion_matrix
from eeg_ssl.ssl_utils import save_results, select_loss_from_model_name, plot_and_save_loss_curves
from utils.train_utils import EarlyStopping
from eeg_ssl.ssl_classifiers.MLP import MLPClassifier
import config

class CrossSubjectSSL:
    def __init__(self, 
                 data_path='./data', 
                 results_path='./results', 
                 ssl_model=None, 
                 classifier=None,
                 loss_fn=None,
                 model_name="ssl_model",
                 verbose=True):

        self.data_path = data_path
        self.results_path = results_path
        self.ssl_model = ssl_model
        self.classifier = classifier
        self.loss_fn = loss_fn or select_loss_from_model_name(model_name)
        self.model_name = model_name
        self.verbose = verbose

        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.learning_rate = config.LEARNING_RATE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        self.label_mapping = {1: 0, 2: 1}

    def run(self, subject_names):
        
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []
        total_subject = len(subject_names)

        for i, excluded_subject in enumerate(subject_names, start=1):

            result_file = os.path.join(self.results_path, self.model_name, excluded_subject,
                                       f"{excluded_subject}_results.json")
            if os.path.exists(result_file):
                print(f"✅ Résultats déjà existants pour {excluded_subject}, passage au suivant.")
                continue

            print(f"\n{'_' * 60}")
            print(f"🚀 [{i}/{total_subject}] Exclusion du sujet : {excluded_subject}")
            print(f"{'_' * 60}")
            sys.stdout.flush()
            
            train_subjects = [s for s in subject_names if s != excluded_subject]
            test_subject = excluded_subject
            
            train_subs, valid_subs = train_test_split(train_subjects, test_size=config.CROSS_VALID_SIZE,
                                                    random_state=config.RANDOM_STATE)

            print(f"👥 Sujets entraînement: {train_subs}")
            print(f"🧐 Sujets validation: {valid_subs}")
            sys.stdout.flush()

            X_train_all, y_train_all, X_valid_all, y_valid_all = [], [], [], []

            for train_subject in train_subs:
                X_sub, y_sub = load_subject_data(train_subject, self.data_path, self.label_mapping)
                X_train_all.append(X_sub)
                y_train_all.append(y_sub)

            for valid_subject in valid_subs:
                X_sub, y_sub = load_subject_data(valid_subject, self.data_path, self.label_mapping)
                X_valid_all.append(X_sub)
                y_valid_all.append(y_sub)

            X_train_all = torch.cat(X_train_all, dim=0)
            y_train_all = torch.cat(y_train_all, dim=0)
            X_valid_all = torch.cat(X_valid_all, dim=0)
            y_valid_all = torch.cat(y_valid_all, dim=0)
            X_test, y_test = load_subject_data(test_subject, self.data_path, self.label_mapping)

            seq_len = X_train_all.shape[-1]

            # Normalisation
            X_train_all, scaler, shape_info = fit_scaler_and_transform_train(X_train_all, is_ml_model=False)
            X_valid_all = transform_set(X_valid_all, scaler, is_ml_model=False, shape_info=shape_info)
            X_test = transform_set(X_test, scaler, is_ml_model=False, shape_info=shape_info)

            train_loader = DataLoader(TensorDataset(X_train_all, X_train_all), batch_size=self.batch_size, shuffle=True)
            valid_loader = DataLoader(TensorDataset(X_valid_all, X_valid_all), batch_size=self.batch_size, shuffle=False)

            # Initialisation du modèle
            model = self.ssl_model(input_channels=64, seq_len=seq_len, latent_dim=config.LATENT_DIM).to(self.device)
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            early_stopper = EarlyStopping(patience=config.PATIENCE, min_delta=0.001)


            train_losses_by_epoch = []
            val_losses_by_epoch = []

            for epoch in range(self.epochs):
                model.train()
                epoch_loss = 0
                for x, _ in train_loader:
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
                avg_train_loss = epoch_loss / len(train_loader)
                train_losses_by_epoch.append(avg_train_loss)

                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for x, _ in valid_loader:
                        x = x.to(self.device)
                        output = model(x)
                        x_recon = output[0] if isinstance(output, tuple) else output
                        if x_recon.shape[-1] != x.shape[-1]:
                            min_len = min(x_recon.shape[-1], x.shape[-1])
                            x_recon = x_recon[..., :min_len]
                            x = x[..., :min_len]
                        val_loss += self.loss_fn(x_recon, x).item()
                avg_val_loss = val_loss / len(valid_loader)
                val_losses_by_epoch.append(avg_val_loss)

                print(f"🔹 Epoch {epoch+1:02}/{self.epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
                if early_stopper(avg_val_loss):
                    print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                    break

            # Plot des pertes
            plot_and_save_loss_curves(
                train_losses=train_losses_by_epoch,
                val_losses=val_losses_by_epoch,
                subject_name=test_subject,
                fold=1,
                save_dir=os.path.join(self.results_path, self.model_name, test_subject)
            )
            
            with torch.no_grad():
                    embeddings = model.extract_features(X_test_scaled.to(self.device)).cpu().numpy()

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
                subject_name=test_subject,
                y_true=y_test.numpy(),
                y_pred= test_preds
            )

            save_results(
                results_path=self.results_path,
                model_name=self.model_name,
                subject_name=test_subject,
                reconstruction_loss=avg_val_loss,
                test_accuracy_classifier=test_acc,
                model_state_dict=model.state_dict(),
                epochs=self.epochs,
                learning_rate=self.learning_rate,
                batch_size=self.batch_size
            )

            print(f"\n✅ {test_subject} | Final Test Accuracy: {test_acc:.6f} | Final Val Loss: {avg_val_loss:.6f}")

            all_results["subjects"][test_subject] = {
                    "reconstruction_loss": best_fold["val_loss"],
                    "test_accuracy": test_acc
                }
            accuracies.append(test_acc)

        print(f"\n{'=' * 60}")
        print(f"📊 Précision moyenne sur tous les sujets: {np.mean(accuracies):.6}")
        print(f"{'=' * 60}")
        sys.stdout.flush()
        
        return all_results
        

    def _get_available_subjects(self):
            return [name for name in os.listdir(self.data_path)
                    if os.path.isdir(os.path.join(self.data_path, name)) and not name.startswith('__')]