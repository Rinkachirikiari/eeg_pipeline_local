import pytorch_lightning as pl
import torch
import torchmetrics
from torch.optim import lr_scheduler


class EEGLightningModel(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3, model_type=None):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.model_type = model_type
        self.criterion = torch.nn.CrossEntropyLoss()
        self.accuracy = torchmetrics.Accuracy(task="binary")
        self.train_losses = []
        self.valid_losses = []

    def forward(self, x, *args):
        if self.model_type == 'GGN':
            topology = args[0]
            return self.model(x, topology)
        else:
            return self.model(x)

    def training_step(self, batch, batch_idx):
        if self.model_type == 'GGN':
            x, topology, y = batch
            outputs = self.model(x, topology)
        else:
            x, y = batch
            outputs = self.model(x)

        loss = self.criterion(outputs, y)
        preds = torch.argmax(outputs, dim=1)
        acc = self.accuracy(preds, y)

        # Log metrics
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, logger=True)
        self.log("train_accuracy", acc, prog_bar=True, on_epoch=True, logger=True)

        self.train_losses.append(loss.item())

        return loss

    def validation_step(self, batch, batch_idx):
        if self.model_type == 'GGN':
            x, topology, y = batch
            outputs = self.model(x, topology)
        else:
            x, y = batch
            outputs = self.model(x)

        loss = self.criterion(outputs, y)
        preds = torch.argmax(outputs, dim=1)
        acc = self.accuracy(preds, y)

        # Log metrics
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, logger=True)
        self.log("val_accuracy", acc, prog_bar=True, on_epoch=True, logger=True)

        self.valid_losses.append(loss.item())

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 1
            }
        }