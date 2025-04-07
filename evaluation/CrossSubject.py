import os
import time

import torch
import numpy as np
import glob
import re

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, ConcatDataset

from datasets.SubjectDataset import SubjectDataset
from pipeline.train import EEGModelTrainer
from pipeline.train_ml import train_ml_model
import config
from utils.plot_utils import plot_and_save_confusion_matrix, plot_training_loss
from utils.save_utils import save_results, save_results_ml
from utils.data_utils import load_subject_data, evaluate_test_set
from utils.train_utils import EarlyStopping


class CrossSubject:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True,
                 is_ml_model=False):
        """
        CrossSubject evaluation mode supporting deep learning and machine learning models.

        Args:
            model: Le modèle de classification (deep learning ou machine learning).
            model_name: Nom du modèle pour sauvegarder les résultats.
            data_path: Chemin des données EEG.
            results_path: Dossier pour sauvegarder les résultats.
            verbose: Afficher les logs détaillés.
            is_ml_model: Indique si le modèle est un modèle ML (scikit-learn, MOABB).
        """
        self.model = model
        self.model_name = model_name
        self.data_path = data_path
        self.results_path = results_path
        self.verbose = verbose
        self.is_ml_model = is_ml_model

        # Hyperparameters
        self.valid_size = config.CROSS_VALID_SIZE
        self.epochs = config.EPOCHS if not is_ml_model else None  # Pas d'epochs pour ML
        self.batch_size = config.BATCH_SIZE if not is_ml_model else None  # Pas de batch pour ML
        self.learning_rate = config.LEARNING_RATE if not is_ml_model else None
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Mapping des labels
        self.label_mapping = {1: 0, 2: 1}

        self.preprocessed_path = os.path.join("./cross_subject_data")

        # Création des répertoires si nécessaire
        os.makedirs(self.results_path, exist_ok=True)

    def run(self, subject_names=None):
        """
        Exécute l'évaluation cross-subject où chaque sujet est exclu tour à tour pour être utilisé en test.

        Args:
            subject_names: Liste des sujets à inclure dans l'expérience. Si None, tous les sujets disponibles sont utilisés.

        Returns:
            Dictionnaire contenant les résultats d'évaluation pour chaque sujet.
        """
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []

        total_subject = len(subject_names)

        for i, excluded_subject in enumerate(subject_names, start=1):
            print(f"\n{'_' * 60}")
            print(f"🚀 [{i}/{total_subject}] Exclusion du sujet : {excluded_subject}")
            print(f"{'_' * 60}")

            model = self._initialize_model()
            checkpoint_dir = os.path.join(self.results_path, self.model_name, "checkpoints")
            latest_ckpt = self._get_latest_checkpoint(checkpoint_dir,
                                                      excluded_subject) if not self.is_ml_model else None

            accs = self._train_on_other_subjects(subject_names, excluded_subject, model, checkpoint_dir,
                                                 latest_ckpt, all_results, accuracies)
            del model
            torch.cuda.empty_cache()

        if accuracies:
            avg_accuracy = sum(accuracies) / len(accuracies)
            print(f"\n{'=' * 60}")
            print(f"📊 Précision moyenne sur tous les sujets: {avg_accuracy:.5f}")
            print(f"{'=' * 60}")

        return all_results

    def _train_on_other_subjects(self, subject_names, excluded_subject, model, checkpoint_dir, latest_ckpt,
                                 all_results, accuracies):
        """
        Entraîne le modèle sur tous les sujets sauf le sujet exclu.
        """

        subject_results_dir = os.path.join(self.results_path, self.model_name, excluded_subject)
        os.makedirs(subject_results_dir, exist_ok=True)

        if latest_ckpt:
            try:
                # 🔍 Extraction propre du numéro d'époque avec regex
                match = re.search(r"epoch=(\d+)", latest_ckpt)
                if match:
                    start_epoch = int(match.group(1)) + 1
                else:
                    raise ValueError  # Forcer l'erreur si le format ne correspond pas
                print(f"⏳ Reprise de l'entraînement à l'époque {start_epoch} pour {excluded_subject}")

            except ValueError:
                print("⚠️ Impossible d'extraire l'époque du checkpoint, reprise à 0.")
                start_epoch = 0

        train_subjects = [subj for subj in subject_names if subj != excluded_subject]
        train_subs, valid_subs = train_test_split(train_subjects, test_size=self.valid_size,
                                                  random_state=config.RANDOM_STATE)

        for subject in train_subs + valid_subs + [excluded_subject]:
            self._ensure_preprocessed(subject)

        print(f"👥 Sujets entraînement: {train_subs}")
        print(f"🧐 Sujets validation: {valid_subs}")

        if self.is_ml_model:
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

            print("🚀 Training ML model...")

            result = train_ml_model(model, X_train_all, y_train_all, X_valid_all, y_valid_all)
            accuracy_valid = result["valid_accuracy"]
            trained_model = result["trained_model"]

            X_test, y_test = load_subject_data(excluded_subject, self.data_path, self.label_mapping)

            # 🎯 Évaluation finale sur le sujet exclu
            requires_covariance = hasattr(model, 'transform') or any(
                key in str(model).lower() for key in ["mdm", "tslr", "csp"])

            # if not requires_covariance:
            # ✅ Modèles comme SVM, RandomForest → Nécessitent un aplatissement
            X_test_np = X_test.cpu().numpy().reshape(X_test.shape[0], -1)
            # else:
            # ✅ Modèles basés sur les matrices de covariance (CSP, MDM, TSLR) → Garder en 3D
            X_test_np = X_test.cpu().numpy().astype(np.float64)

            y_test_np = y_test.cpu().numpy().reshape(-1)

            y_pred_test = trained_model.predict(X_test_np).reshape(-1)
            test_accuracy = accuracy_score(y_test_np, y_pred_test)

            save_results_ml(self.results_path, self.model_name, excluded_subject, test_accuracy, model, accuracy_valid)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_test, y_pred_test)

        else:
            print("🚀 Training Deep Learning model...")
            train_datasets = [
                SubjectDataset(subject, self.preprocessed_path, self.model_name)
                for subject in train_subs
            ]
            train_dataset = ConcatDataset(train_datasets)
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                      persistent_workers=False, pin_memory=False)

            valid_datasets = [
                SubjectDataset(subject, self.preprocessed_path, self.model_name)
                for subject in train_subs
            ]
            valid_dataset = ConcatDataset(valid_datasets)
            valid_loader = DataLoader(valid_dataset, batch_size=self.batch_size, shuffle=False,
                                      persistent_workers=False,
                                      pin_memory=False)

            test_datasets = [
                SubjectDataset(excluded_subject, self.preprocessed_path, self.model_name)
            ]
            test_dataset = ConcatDataset(test_datasets)
            test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,
                                     persistent_workers=False, pin_memory=False)

            """checkpoint_callback = ModelCheckpoint(
                monitor=None,
                dirpath=checkpoint_dir,
                filename=f"cross_subject-{excluded_subject}-{{epoch:02d}}-{{val_accuracy:.5f}}",
                save_top_k=1,
                save_last=True
            )"""

            # loss_logger = LossLoggerCallback(self.results_path, self.model_name, excluded_subject)
            early_stopping = EarlyStopping(patience=config.PATIENCE, min_delta=0.0005)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
            scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10,
                                                       verbose=True)

            trainer = EEGModelTrainer(
                model=self.model,
                criterion=torch.nn.CrossEntropyLoss(),
                optimizer=optimizer,
                device=self.device,
                early_stopping=early_stopping,
                scheduler=scheduler,
                model_type=self.model_name,
                checkpoint_dir=checkpoint_dir,
                excluded_subject=excluded_subject
            )
            start_time = time.time()

            trained_model, train_losses, valid_losses = trainer.train(
                train_loader, valid_loader, epochs=self.epochs
            )

            end_time = time.time()
            elapsed_time = end_time - start_time

            print(f"Training time for {excluded_subject}: {elapsed_time:.2f} seconds")

            """trainer = pl.Trainer(
                max_epochs=self.epochs,
                callbacks=[checkpoint_callback, early_stop_callback, loss_logger],
                default_root_dir=self.results_path,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                logger=True
            )"""
            plot_training_loss(self.results_path, self.model_name, excluded_subject, train_losses, valid_losses)

            test_accuracy, y_true_test, y_pred_test = evaluate_test_set(model, test_loader, self.device,
                                                                        model_type=self.model_name)
            save_results(self.results_path, self.model_name, excluded_subject, test_accuracy,
                         model.state_dict(), self.epochs, self.learning_rate, self.batch_size)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_true_test,
                                           y_pred_test)

        all_results[excluded_subject] = {'test_accuracy': test_accuracy}
        accuracies.append(test_accuracy)

        if self.verbose:
            print(f"\n{'_' * 60}")
            print(f"🎯 Précision test pour {excluded_subject}: {test_accuracy:.5f}")
            print(f"{'_' * 60}\n")

        del X_train_all, y_train_all, X_valid_all, y_valid_all
        torch.cuda.empty_cache()
        return accuracies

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

    def _get_latest_checkpoint(self, checkpoint_dir, excluded_subject):
        """Récupère le dernier checkpoint sauvegardé pour un sujet donné."""
        ckpt_files = glob.glob(os.path.join(checkpoint_dir, f"cross_subject-{excluded_subject}-*.ckpt"))
        if ckpt_files:
            latest_ckpt = sorted(ckpt_files, key=os.path.getctime)[-1]
            print(f"✅ Checkpoint trouvé pour {excluded_subject}: {latest_ckpt}")
            return latest_ckpt
        else:
            print(f"⚠️ Aucun checkpoint trouvé pour {excluded_subject}. L'entraînement recommencera de zéro.")
            return None

    def _ensure_preprocessed(self, subject_name):
        x_path = os.path.join(self.preprocessed_path, f"{subject_name}_X.pt")
        y_path = os.path.join(self.preprocessed_path, f"{subject_name}_y.pt")

        if not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f"⚙️ Preprocessing subject: {subject_name}")

    def _initialize_model(self):
        """Initialise un modèle neuf."""
        if self.is_ml_model:
            return self.model
        else:
            self.model.to(self.device)
            return self.model
