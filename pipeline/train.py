import gc
import os

import torch
import sys
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchmetrics
import pytorch_lightning as pl
from tqdm import tqdm

from utils.train_utils import EarlyStopping


class EEGModelTrainer:
    def __init__(self, model, criterion, optimizer, device='cuda', early_stopping=None, scheduler=None,
                 model_type=None, checkpoint_dir=None, excluded_subject=None):
        self.best_valid_accuracy = 0.0
        self.excluded_subject = excluded_subject
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.early_stopping = early_stopping
        self.scheduler = scheduler
        self.model_type = model_type
        self.scaler = torch.cuda.amp.GradScaler()
        self.checkpoint_dir = checkpoint_dir

    def train(self, train_loader, valid_loader, epochs):
        self.model.to(self.device)
        train_losses = []
        valid_losses = []
        train_accuracies = []  # 🔥 NEW
        valid_accuracies = []  # 🔥 NEW
        scaler = torch.cuda.amp.GradScaler()

        if self.checkpoint_dir:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        for epoch in tqdm(range(epochs), desc="Training", unit="epoch"):
            gc.collect()
            torch.cuda.empty_cache()

            self.model.train()
            running_train_loss = 0.0
            correct_train_preds = 0  # 🔥 NEW
            total_train_preds = 0     # 🔥 NEW

            if self.model_type == 'GGN':
                train_iter = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]", leave=False)
                for X_batch, topology, y_batch in train_iter:
                    X_batch, topology, y_batch = X_batch.to(self.device), topology.to(self.device), y_batch.to(self.device)
                    self.optimizer.zero_grad()
                    with torch.cuda.amp.autocast():
                        outputs = self.model(X_batch, topology)
                        train_loss = self.criterion(outputs, y_batch)
                    preds = torch.argmax(outputs, dim=1)  # 🔥 NEW
                    correct_train_preds += (preds == y_batch).sum().item()  # 🔥 NEW
                    total_train_preds += y_batch.size(0)  # 🔥 NEW

                    scaler.scale(train_loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                    running_train_loss += train_loss.item()
            else:
                train_iter = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]", leave=False)
                for X_batch, y_batch in train_iter:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    self.optimizer.zero_grad()
                    with torch.cuda.amp.autocast():
                        outputs = self.model(X_batch)
                        train_loss = self.criterion(outputs, y_batch)
                    preds = torch.argmax(outputs, dim=1)  # 🔥 NEW
                    correct_train_preds += (preds == y_batch).sum().item()  # 🔥 NEW
                    total_train_preds += y_batch.size(0)  # 🔥 NEW

                    scaler.scale(train_loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                    running_train_loss += train_loss.item()

            average_train_loss = running_train_loss / len(train_loader)
            average_train_accuracy = correct_train_preds / total_train_preds if total_train_preds > 0 else 0.0  # 🔥 NEW
            train_losses.append(average_train_loss)
            train_accuracies.append(average_train_accuracy)  # 🔥 NEW

            self.model.eval()
            running_valid_loss = 0.0
            correct_preds = 0
            total_preds = 0

            with torch.no_grad():
                if self.model_type == 'GGN':
                    val_iter = tqdm(valid_loader, desc=f"Epoch {epoch + 1} [Valid]", leave=False)
                    for X_val, topology, y_val in val_iter:
                        X_val, topology, y_val = X_val.to(self.device), topology.to(self.device), y_val.to(self.device)
                        with torch.cuda.amp.autocast():
                            outputs = self.model(X_val, topology)
                            valid_loss = self.criterion(outputs, y_val)
                            preds = torch.argmax(outputs, dim=1)
                            correct_preds += (preds == y_val).sum().item()
                            total_preds += y_val.size(0)
                            running_valid_loss += valid_loss.item()
                else:
                    val_iter = tqdm(valid_loader, desc=f"Epoch {epoch + 1} [Valid]", leave=False)
                    for X_val, y_val in val_iter:
                        X_val, y_val = X_val.to(self.device), y_val.to(self.device)
                        with torch.cuda.amp.autocast():
                            outputs = self.model(X_val)
                            valid_loss = self.criterion(outputs, y_val)
                            preds = torch.argmax(outputs, dim=1)
                            correct_preds += (preds == y_val).sum().item()
                            total_preds += y_val.size(0)
                            running_valid_loss += valid_loss.item()

            average_valid_loss = running_valid_loss / len(valid_loader)
            average_valid_accuracy = correct_preds / total_preds if total_preds > 0 else 0.0  # 🔥 NEW
            valid_losses.append(average_valid_loss)
            valid_accuracies.append(average_valid_accuracy)  # 🔥 NEW

            if self.scheduler:
                prev_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step(average_valid_loss)
                new_lr = self.optimizer.param_groups[0]['lr']
                if new_lr < prev_lr:
                    print(f"⚡ ReduceLROnPlateau triggered! New LR: {new_lr:.6f}")

            if self.early_stopping and self.early_stopping(average_valid_loss):
                print(f"🛑 Early stopping triggered at epoch {epoch + 1}")
                break

            print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {average_train_loss:.4f}, Train Acc: {average_train_accuracy:.4f}, "
                  f"Valid Loss: {average_valid_loss:.4f}, Valid Acc: {average_valid_accuracy:.4f}")  # 🔥 UPDATED

            if self.checkpoint_dir and self.excluded_subject:
                last_ckpt_path = os.path.join(
                    self.checkpoint_dir,
                    f"cross_subject-{self.excluded_subject}-last.pt"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'valid_loss': average_valid_loss
                }, last_ckpt_path)

                if average_valid_accuracy > self.best_valid_accuracy:
                    self.best_valid_accuracy = average_valid_accuracy
                    best_ckpt_path = os.path.join(
                        self.checkpoint_dir,
                        f"cross_subject-{self.excluded_subject}-epoch={epoch:02d}-val_accuracy={average_valid_accuracy:.5f}.pt"
                    )
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'valid_accuracy': average_valid_accuracy
                    }, best_ckpt_path)

            gc.collect()
            torch.cuda.empty_cache()

        return self.model, train_losses, valid_losses, train_accuracies, valid_accuracies
        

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
        
        #Pour le Dataloader, eviter de charger tt en RAM
        #X_batch = X_batch.mean(dim=1)
        #y_batch = y_batch.mode(dim=1)[0]  
        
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
        
        #Pour le Dataloader, eviter de charger tt en RAM
        #X_val = X_val.mean(dim=1)
        #y_val = y_val.mode(dim=1)[0]
        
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
