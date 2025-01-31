import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl

class EEGModelTrainer:
    def __init__(self, model, criterion, optimizer, device='cuda'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

    def train(self, train_loader, valid_loader, epochs):
        """
        Entraîne le modèle avec calcul des losses pour le train et la validation.
        
        Args:
            train_loader: DataLoader pour l'entraînement.
            valid_loader: DataLoader pour la validation.
            epochs: Nombre d'époques.
            
        
        Returns:
            model: Modèle entraîné.
            train_losses: Liste des pertes d'entraînement (
            valid_losses: Liste des pertes de validation 
        """
        self.model.to(self.device)
        train_losses = []
        valid_losses = []

        for epoch in range(epochs):
            # Phase d'entraînement
            self.model.train()
            running_train_loss = 0.0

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

            # Phase de validation
            self.model.eval()  # Mode evaluation
            running_valid_loss = 0.0

            with torch.no_grad():
                for X_val, y_val in valid_loader:
                    X_val, y_val = X_val.to(self.device), y_val.to(self.device)
                    outputs = self.model(X_val)
                    valid_loss = self.criterion(outputs, y_val)
                    running_valid_loss += valid_loss.item()

            average_valid_loss = running_valid_loss / len(valid_loader)
            valid_losses.append(average_valid_loss)

            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {average_train_loss:.4f}, Valid Loss: {average_valid_loss:.4f}')

        return self.model, train_losses, valid_losses
        

class EEGModelLightning(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3):
        super(EEGModelLightning, self).__init__()
        self.model = model
        self.criterion = nn.CrossEntropyLoss()
        self.learning_rate = learning_rate

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        X_batch, y_batch = batch
        y_pred = self.model(X_batch)
        loss = self.criterion(y_pred, y_batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        X_val, y_val = batch
        y_pred = self.model(X_val)
        loss = self.criterion(y_pred, y_val)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.learning_rate)
