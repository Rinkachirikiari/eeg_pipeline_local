import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from eeg_ssl.ssl_models.autoencoders import EEGAutoEncoder
from eeg_ssl.ssl_utils import EEGDataset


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