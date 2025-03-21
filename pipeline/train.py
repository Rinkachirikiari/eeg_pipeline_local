import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchmetrics
import pytorch_lightning as pl
from utils.train_utils import EarlyStopping


class EEGModelTrainer:
    def __init__(self, model, criterion, optimizer, device='cuda', early_stopping=None, scheduler=None,
                 model_type=None):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.early_stopping = early_stopping
        self.scheduler = scheduler
        self.model_type = model_type  # Add model_type to track if it's GGN

    def train(self, train_loader, valid_loader, epochs):
        """
        Entraîne le modèle avec calcul des losses pour le train et la validation.

        Args:
            train_loader: DataLoader pour l'entraînement.
            valid_loader: DataLoader pour la validation.
            epochs: Nombre d'époques.


        Returns:
            model: Modèle entraîné.
            train_losses: Liste des pertes d'entraînement
            valid_losses: Liste des pertes de validation
        """
        self.model.to(self.device)
        train_losses = []
        valid_losses = []

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            running_train_loss = 0.0

            # Handle different model types during training
            if self.model_type == 'GGN':
                for X_batch, topology, y_batch in train_loader:
                    X_batch, topology, y_batch = X_batch.to(self.device), topology.to(self.device), y_batch.to(
                        self.device)
                    self.optimizer.zero_grad()
                    outputs = self.model(X_batch, topology)
                    train_loss = self.criterion(outputs, y_batch)
                    train_loss.backward()
                    self.optimizer.step()

                    running_train_loss += train_loss.item()
            else:
                for X_batch, y_batch in train_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    self.optimizer.zero_grad()
                    outputs = self.model(X_batch)
                    train_loss = self.criterion(outputs, y_batch)
                    train_loss.backward()
                    self.optimizer.step()

                    running_train_loss += train_loss.item()

            average_train_loss = running_train_loss / len(train_loader)
            train_losses.append(average_train_loss)

            # Validation phase
            self.model.eval()  # Mode evaluation
            running_valid_loss = 0.0

            with torch.no_grad():
                if self.model_type == 'GGN':
                    for X_val, topology, y_val in valid_loader:
                        X_val, topology, y_val = X_val.to(self.device), topology.to(self.device), y_val.to(self.device)
                        outputs = self.model(X_val, topology)
                        valid_loss = self.criterion(outputs, y_val)
                        running_valid_loss += valid_loss.item()
                else:
                    for X_val, y_val in valid_loader:
                        X_val, y_val = X_val.to(self.device), y_val.to(self.device)
                        outputs = self.model(X_val)
                        valid_loss = self.criterion(outputs, y_val)
                        running_valid_loss += valid_loss.item()

            average_valid_loss = running_valid_loss / len(valid_loader)
            valid_losses.append(average_valid_loss)

            if self.scheduler:
                prev_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step(average_valid_loss)
                new_lr = self.optimizer.param_groups[0]['lr']
                if new_lr < prev_lr:
                    print(f"⚡ ReduceLROnPlateau triggered! New LR: {new_lr:.6f}")

            if self.early_stopping and self.early_stopping(average_valid_loss):
                print(f"🛑 Early stopping triggered at epoch {epoch + 1}")
                break

            print(
                f'Epoch [{epoch + 1}/{epochs}], Train Loss: {average_train_loss:.4f}, Valid Loss: {average_valid_loss:.4f}')

        return self.model, train_losses, valid_losses
        

class EEGModelLightning(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3):
        super(EEGModelLightning, self).__init__()
        self.model = model
        self.criterion = nn.CrossEntropyLoss()
        self.learning_rate = learning_rate
        self.accuracy = torchmetrics.Accuracy(task="binary")  


    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        
        X_batch, y_batch = batch
        y_pred = self.model(X_batch)
        loss = self.criterion(y_pred, y_batch)
        
        logits = self.model(X_batch)
        preds = torch.argmax(logits, dim=1)  
        acc = self.accuracy(preds, y_batch)
        
        self.log("train_loss_epoch", loss, prog_bar=True, on_epoch=True, logger=True)
        self.log("train_accuracy", acc, prog_bar=True, on_epoch=True, logger=True)  # ⬅️ Ajout au logger
        
        return loss

    def validation_step(self, batch, batch_idx):
        X_val, y_val = batch
        y_pred = self.model(X_val)
        loss = self.criterion(y_pred, y_val)
        
        logits = self.model(X_val)
        preds = torch.argmax(logits, dim=1)
        acc = self.accuracy(preds, y_val)
        
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, logger=True)
        self.log("val_accuracy", acc, prog_bar=True, on_epoch=True, logger=True)  # ⬅️ Ajout au logger

        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.learning_rate)
