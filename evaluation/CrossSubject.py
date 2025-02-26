import os
import torch
import glob
import json
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pipeline.train import EEGModelLightning
import config
from utils.plot_utils import plot_and_save_confusion_matrix, plot_training_loss
from utils.save_utils import save_results
from utils.data_utils import load_subject_data, prepare_dataloaders, evaluate_test_set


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
        self.train_size = config.TRAIN_SIZE
        self.valid_size = config.VALID_SIZE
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

        for excluded_subject in subject_names:
            
            print(f"\n{'_'*60}")
            print(f"🚀 Exclusion du sujet : {excluded_subject}")
            print(f"{'_'*60}")

            # Charger les données de test du sujet exclu
            X_test, y_test = load_subject_data(excluded_subject, self.data_path, self.label_mapping)

            # Initialiser un modèle neuf
            model = self._initialize_model()

            # Vérifier s'il existe un checkpoint pour ce sujet
            checkpoint_dir = os.path.join(self.results_path, self.model_name, "checkpoints")
            latest_ckpt = self._get_latest_checkpoint(checkpoint_dir, excluded_subject)
            
            if latest_ckpt:
                print(f"\n🔄 Reprise de l'entraînement depuis le checkpoint : {latest_ckpt}")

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
        loss_file = os.path.join(subject_results_dir, "loss_history.json")
        
        if latest_ckpt:
            try:
                start_epoch = int(latest_ckpt.split("-")[-2]) + 1  # 🔹 Extraire l'époque depuis le checkpoint
                print(f"⏳ Reprise de l'entraînement à l'époque {start_epoch} pour {excluded_subject}")
            except ValueError:
                print("⚠️ Impossible d'extraire l'époque du checkpoint, reprise à 0.")

    # 🔹 Charger l'historique des pertes si un checkpoint existe
        if os.path.exists(loss_file):
            with open(loss_file, "r") as f:
                loss_data = json.load(f)
                train_losses = loss_data.get("train_losses", [])
                val_losses = loss_data.get("val_losses", [])
                
             # 🔹 Supprimer les valeurs des pertes après l'époque de reprise
            train_losses = train_losses[:start_epoch]
            val_losses = val_losses[:start_epoch]
            print(f"📂 Chargement et ajustement de l'historique des pertes pour {excluded_subject}.")

        
        for train_subject in subject_names:
            if train_subject == excluded_subject:
                continue

            print(f"\n{'-'*50}")
            print(f"🔄 Entraînement sur le sujet : {train_subject}")
            print(f"{'-'*50}")

            # Charger les données d'entraînement et validation
            X_train, y_train = load_subject_data(train_subject, self.data_path, self.label_mapping)
            X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, test_size=self.valid_size, random_state=config.RANDOM_STATE)
            train_loader, valid_loader = prepare_dataloaders(X_train, y_train, X_valid, y_valid, self.batch_size)

            # Callbacks pour le modèle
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

            # Entraînement
            trainer = pl.Trainer(
                max_epochs=self.epochs,
                callbacks=[checkpoint_callback, early_stop_callback],
                default_root_dir=self.results_path,
                accelerator="gpu" if torch.cuda.is_available() else "cpu"
            )

            trainer.fit(model, train_loader, valid_loader, ckpt_path=latest_ckpt if latest_ckpt else None)
            
            train_loss_history = trainer.logged_metrics.get("train_loss", torch.tensor([]))
            val_loss_history = trainer.logged_metrics.get("val_loss", torch.tensor([]))

            if train_loss_history.numel() > 0:
                train_losses.append(train_loss_history.item())

            if val_loss_history.numel() > 0:
                val_losses.append(val_loss_history.item())

            # 🔹 Sauvegarder les pertes mises à jour
        with open(loss_file, "w") as f:
            json.dump({"train_losses": train_losses, "val_losses": val_losses}, f)
        print(f"💾 Sauvegarde des pertes en cours pour {excluded_subject}.")
                
        plot_training_loss(self.results_path, self.model_name, excluded_subject, train_losses, val_losses)

    def _initialize_model(self):
        """Initialise un modèle neuf."""
        model = EEGModelLightning(self.model, learning_rate=config.LEARNING_RATE)
        model.to(self.device)
        return model

    def _get_available_subjects(self):
        """Récupère la liste des sujets disponibles."""
        return [name for name in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, name))]

    def _get_latest_checkpoint(self, checkpoint_dir, excluded_subject):
        """Récupère le dernier checkpoint sauvegardé pour un sujet donné."""
        ckpt_files = glob.glob(os.path.join(checkpoint_dir, f"cross_subject-{excluded_subject}-*.ckpt"))
        return sorted(ckpt_files, key=os.path.getctime)[-1] if ckpt_files else None
