import os
import sys
import torch
import glob
import json
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pipeline.train import EEGModelLightning
import config
from torch.utils.data import DataLoader
from utils.plot_utils import plot_and_save_confusion_matrix, plot_training_loss
from utils.save_utils import save_results
from utils.data_utils import load_subject_data, prepare_dataloaders, evaluate_test_set, truncate_collate_fn
from utils.data_utils import EEGDataset
from utils.train_utils import LossLoggerCallback


class CrossSubject:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True):
        """
        CrossSubject evaluation mode using hyperparameters from config.py.

        Args:
            model: The classification model (deep or non-deep).
            model_name: Name of the model for saving results.
            data_path: Path to the EEG data directory.
            results_path: Path to save results.
            verbose: If True, prints detailed logs.
        """
        self.model = model
        self.model_name = model_name
        self.data_path = data_path
        self.results_path = results_path
        self.verbose = verbose

        # Hyperparameters
        self.valid_size = config.CROSS_VALID_SIZE
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.learning_rate = config.LEARNING_RATE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Mapping des labels
        self.label_mapping = {1: 0, 2: 1}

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
            
            print(f"\n{'_'*60}")
            print(f"🚀 [{i}/{total_subject}] Exclusion du sujet : {excluded_subject}")
            print(f"{'_'*60}")
            sys.stdout.flush()
            

            # Charger les données de test du sujet exclu
            X_test, y_test = load_subject_data(excluded_subject, self.data_path, self.label_mapping)

            # Initialiser un modèle neuf
            model = self._initialize_model()

            # Vérifier s'il existe un checkpoint pour ce sujet
            checkpoint_dir = os.path.join(self.results_path, self.model_name, "checkpoints")
            latest_ckpt = self._get_latest_checkpoint(checkpoint_dir, excluded_subject)
            
            if latest_ckpt:
                print(f"\n🔄 Reprise de l'entraînement depuis le checkpoint : {latest_ckpt}")
                sys.stdout.flush()

            # Entraîner le modèle sur les autres sujets
            self._train_on_other_subjects(subject_names, excluded_subject, model, checkpoint_dir, latest_ckpt)

            # Évaluation finale sur le sujet exclu
            accuracy_test, y_true_test, y_pred_test = evaluate_test_set(model, X_test, y_test, self.device)
            all_results[excluded_subject] = {'test_accuracy': accuracy_test}
            accuracies.append(accuracy_test)

            if self.verbose:
                print(f"\n{'_'*60}")
                print(f"🎯 Précision test pour {excluded_subject}: {accuracy_test:.5f}")
                print(f"{'_'*60}\n")
                sys.stdout.flush()

            # Sauvegarde des résultats
            save_results(self.results_path, self.model_name, excluded_subject, accuracy_test, 
                         model.state_dict(), self.epochs, self.learning_rate, self.batch_size)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_true_test, y_pred_test)

            # Libération mémoire GPU
            del model
            torch.cuda.empty_cache()

        # Affichage des résultats globaux
        if accuracies:
            avg_accuracy = sum(accuracies) / len(accuracies)
            print(f"\n{'='*60}")
            print(f"📊 Précision moyenne sur tous les sujets: {avg_accuracy:.5f}")
            print(f"{'='*60}")
            sys.stdout.flush()

        return all_results

    def _train_on_other_subjects(self, subject_names, excluded_subject, model, checkpoint_dir, latest_ckpt):
        """
        Entraîne le modèle sur tous les sujets sauf le sujet exclu.

        Args:
            subject_names: Liste des sujets disponibles.
            excluded_subject: Sujet utilisé comme test (exclu de l'entraînement).
            model: Modèle EEG à entraîner.
            checkpoint_dir: Répertoire des checkpoints.
            latest_ckpt: Chemin du dernier checkpoint disponible (ou None).
        """
        train_losses = []
        val_losses = []
        start_epoch = 0
        
        subject_results_dir = os.path.join(self.results_path, self.model_name, excluded_subject)
        os.makedirs(subject_results_dir, exist_ok=True)
        
        if latest_ckpt:
            try:
                start_epoch = int(latest_ckpt.split("-")[-2]) + 1  # 🔹 Extraire l'époque depuis le checkpoint
                print(f"⏳ Reprise de l'entraînement à l'époque {start_epoch} pour {excluded_subject}")
                sys.stdout.flush()
            except ValueError:
                print("⚠️ Impossible d'extraire l'époque du checkpoint, reprise à 0.")
                sys.stdout.flush()
                
        # 🔹 Exclure le sujet de test
        train_subjects = [subj for subj in subject_names if subj != excluded_subject]
        
        # 🔹 Split des sujets en `train` et `valid`
        train_subs, valid_subs = train_test_split(train_subjects, test_size=self.valid_size, random_state=config.RANDOM_STATE)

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
            
        # 🔄 Concaténation de toutes les données
        X_train_all = torch.cat(X_train_all, dim=0)
        y_train_all = torch.cat(y_train_all, dim=0)
        X_valid_all = torch.cat(X_valid_all, dim=0)
        y_valid_all = torch.cat(y_valid_all, dim=0)

        # 🔹 Création d'un seul DataLoader
        train_loader, valid_loader = prepare_dataloaders(X_train_all, y_train_all, X_valid_all, y_valid_all, self.batch_size)
            
        checkpoint_callback = ModelCheckpoint(
                monitor="val_loss",
                dirpath=checkpoint_dir,
                filename=f"cross_subject-{excluded_subject}-{{epoch:02d}}-{{val_loss:.5f}}",
                save_top_k=1,
                mode="min"
            )

        early_stop_callback = EarlyStopping(
                monitor="val_loss",
                patience=config.PATIENCE,
                mode="min"
            )
        
        loss_logger = LossLoggerCallback(self.results_path, self.model_name, excluded_subject)
    
        trainer = pl.Trainer(
                max_epochs=self.epochs,
                callbacks=[checkpoint_callback, early_stop_callback, loss_logger],
                default_root_dir=self.results_path,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                logger=True,  # ✅ Garde les logs importants
                enable_progress_bar=False
            )

        trainer.fit(model, train_loader, valid_loader, ckpt_path=latest_ckpt if latest_ckpt else None)
        
        print(f"📊 Train Losses enregistrées: {loss_logger.train_losses}")
        print(f"📊 Val Losses enregistrées: {loss_logger.val_losses}")
        sys.stdout.flush()
            
        train_losses = loss_logger.train_losses
        val_losses = loss_logger.val_losses
                
        plot_training_loss(self.results_path, self.model_name, excluded_subject, train_losses, val_losses)

    def _initialize_model(self):
        """Initialise un modèle neuf."""
        model = EEGModelLightning(self.model, learning_rate=config.LEARNING_RATE)
        model.to(self.device)
        return model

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
        return sorted(ckpt_files, key=os.path.getctime)[-1] if ckpt_files else None
