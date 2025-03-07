import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import mne
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from eeg_ssl.ssl_models.autoencoders import EEGAutoEncoder

# Chargement des données EEG (similaire à ton pipeline existant)
class EEGDataset(Dataset):
    def __init__(self, data_paths):
        self.data = []
        for path in data_paths:
            epochs = mne.read_epochs(path, preload=True)  # Shape (N, C, T)
            self.data.append(epochs)
        self.data = np.concatenate(self.data, axis=0)
        self.data = torch.tensor(self.data, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.data[idx]  # Entrée = Sortie pour l'Autoencoder
    
# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_paths = ["./data/laval_2/laval_2_session_0_epo.fif", "./data/laval_2/laval_2_session_1_epo.fif"]

# Chargement des données
dataset = EEGDataset(data_paths)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Initialisation du modèle
model = EEGAutoEncoder(input_channels=config.N_CHANNELS, seq_len=config.INPUT_WINDOW_SAMPLES, latent_dim=128).to(device)
optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
criterion = nn.MSELoss()

# Entraînement
num_epochs = 20
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for x, _ in dataloader:
        x = x.to(device)
        optimizer.zero_grad()
        x_recon = model(x)
        loss = criterion(x_recon, x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(dataloader)}")

# Sauvegarde du modèle
torch.save(model.state_dict(), "eeg_ssl/autoencoder_weights.pth")
print("Modèle sauvegardé !")