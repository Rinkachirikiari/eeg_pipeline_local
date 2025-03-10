import os
import json
import pytorch_lightning as pl
import numpy as np
import torch
import sys 


class EarlyStopping:
    """
    Early stopping to stop training when validation loss does not improve after a given patience.
    """
    def __init__(self, patience=10, min_delta=0.001):
        """
        Args:
            patience (int): Number of epochs to wait before stopping if no improvement.
            min_delta (float): Minimum change in validation loss to be considered an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0  # Reset counter if improvement
        else:
            self.counter += 1  # Increment counter if no improvement

        if self.counter >= self.patience:
            self.early_stop = True  # Stop training

        return self.early_stop



class LossLoggerCallback(pl.Callback):
    def __init__(self, results_path, model_name, excluded_subject):
        """
        Callback pour enregistrer l'historique des pertes (train et validation) après chaque époque.
        Il sauvegarde les pertes dans un fichier JSON et les recharge en cas de reprise depuis un checkpoint.

        Args:
            results_path (str): Dossier où stocker les résultats.
            model_name (str): Nom du modèle.
            excluded_subject (str): Sujet exclu lors du cross-subject.
        """
        super().__init__()
        self.results_path = results_path
        self.model_name = model_name
        self.excluded_subject = excluded_subject
        self.train_losses = []
        self.val_losses = []
        self.loss_file = os.path.join(results_path, model_name, excluded_subject, "loss_history.json")

        # Charger les pertes depuis un checkpoint si disponible
        self._load_existing_losses()

    def _load_existing_losses(self):
        """Charge les pertes si un fichier JSON existe (utile lors d'une reprise depuis un checkpoint)."""
        if os.path.exists(self.loss_file):
            with open(self.loss_file, "r") as f:
                loss_data = json.load(f)
                self.train_losses = loss_data.get("train_losses", [])
                self.val_losses = loss_data.get("val_losses", [])
            print(f"📂 Historique des pertes chargé depuis {self.loss_file}.")

    def on_train_epoch_end(self, trainer, pl_module):
        """Récupère la perte d'entraînement après chaque époque et l'enregistre (sans sauvegarde immédiate)."""
        train_loss = trainer.callback_metrics.get("train_loss_epoch")  

        if train_loss is not None:
            train_loss = float(train_loss.item())
            self.train_losses.append(train_loss)
            print(f"✅ Train Loss enregistrée: {train_loss}")  # 🔍 Debug
            sys.stdout.flush()
            
    def on_validation_epoch_end(self, trainer, pl_module):
        """Récupère la perte de validation après chaque époque et l'enregistre."""
        val_loss = trainer.callback_metrics.get("val_loss")  # 🔥 Récupération correcte

        if val_loss is not None:
            val_loss = float(val_loss.item())
            self.val_losses.append(val_loss)
        # Sauvegarde immédiate après chaque époque
        # Si on sauvegarde dans on_train_epoch_end(), on écrit un fichier avant même d’avoir la validation.
        # Si on sauvegarde dans on_validation_epoch_end(), on est sûr d’avoir train & val loss à jour avant d’écrire.
        self._save_losses()
        
        
    def _save_losses(self):
        """Sauvegarde les pertes actuelles dans un fichier JSON."""
        with open(self.loss_file, "w") as f:
            json.dump({"train_losses": self.train_losses, "val_losses": self.val_losses}, f, indent=4)

