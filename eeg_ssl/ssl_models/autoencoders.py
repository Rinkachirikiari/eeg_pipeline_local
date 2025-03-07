import sys
import os

# Ajouter la racine du projet au PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import config
import torch.nn as nn

class EEGAutoEncoder(nn.Module):
    def __init__(self, input_channels=config.N_CHANNELS, seq_len=config.INPUT_WINDOW_SAMPLES, latent_dim=128):
        super(EEGAutoEncoder, self).__init__()

        # Encodeur
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, latent_dim, kernel_size=5, stride=2, padding=2),
            nn.ReLU()
        )

        # Détermination automatique de la taille latente après encodage
        self._dummy_input = torch.randn(1, input_channels, seq_len)
        self.latent_seq_len = self.encoder(self._dummy_input).shape[-1]
        print(f"Taille latente après encodage : {self.latent_seq_len}")

        # Couche fully connected pour ajuster la dimension latente
        self.fc = nn.Linear(latent_dim * self.latent_seq_len, latent_dim * self.latent_seq_len)

        # Décodeur ajusté
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=5, stride=2, padding=2, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose1d(32, input_channels, kernel_size=5, stride=2, padding=2, output_padding=0),  
            nn.Tanh()  # Normalisation [-1, 1]
        )

    def forward(self, x):
        encoded = self.encoder(x)  # Shape: (batch, latent_dim, latent_seq_len)
        
        # Flatten pour passer dans la couche fully connected
        batch_size = encoded.shape[0]
        encoded = encoded.view(batch_size, -1)
        encoded = self.fc(encoded)  # Transformation linéaire
        encoded = encoded.view(batch_size, -1, self.latent_seq_len)  # Reshape pour décodeur
        
        decoded = self.decoder(encoded)  # Reconstruction finale
        return decoded

    def extract_features(self, x):
        return self.encoder(x)
    
if __name__ == "__main__":
    model = EEGAutoEncoder(latent_dim=128, seq_len=1001)
    x = torch.randn(8, 64, 1001)  # Batch de 8 échantillons EEG
    y = model(x)
    print("Shape output reconstruction:", y.shape)  # Doit être [8, 64, 1001]
