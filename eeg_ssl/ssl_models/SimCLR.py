import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import config 

class SimCLR_EEG:
    def __init__(self, model, device, batch_size=32, lr=5e-5, temperature=0.5, epochs=300):
        self.encoder = model
        self.device = device
        self.batch_size = batch_size
        self.lr = lr
        self.temperature = temperature
        self.epochs = epochs

        self.projection_head = nn.Sequential(
            nn.Linear(model.output_dim, model.output_dim),
            nn.ReLU(),
            nn.Linear(model.output_dim, model.output_dim)
        ).to(device)

        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.projection_head.parameters()), lr=self.lr
        )

    def train(self, dataset):
        self.encoder.train()
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)

        for epoch in range(self.epochs):
            total_loss = 0
            for x in loader:
                x = x.to(self.device)
                x1 = self.augment(x)
                x2 = self.augment(x)

                z1 = self.projection_head(self.encoder(x1))
                z2 = self.projection_head(self.encoder(x2))

                loss = self.nt_xent_loss(z1, z2)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            print(f"[SimCLR] Epoch {epoch+1}/{self.epochs} - Loss: {total_loss / len(loader):.4f}")

    def augment(self, x):
        noise = 0.05 * torch.randn_like(x)
        return x + noise

    def nt_xent_loss(self, z1, z2):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        batch_size = z1.size(0)

        representations = torch.cat([z1, z2], dim=0)
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)

        labels = torch.arange(batch_size).to(self.device)
        labels = torch.cat([labels, labels], dim=0)

        mask = torch.eye(2 * batch_size, dtype=torch.bool).to(self.device)
        similarity_matrix = similarity_matrix[~mask].view(2 * batch_size, -1)

        positives = torch.sum(z1 * z2, dim=1) / self.temperature
        positives = torch.cat([positives, positives], dim=0)w

        logits = torch.cat([positives.unsqueeze(1), similarity_matrix], dim=1)
        targets = torch.zeros(2 * batch_size, dtype=torch.long).to(self.device)

        return F.cross_entropy(logits, targets)
