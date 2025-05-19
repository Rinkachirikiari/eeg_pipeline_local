import sys
import os

# Ajouter la racine du projet au PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import config


class ConvEncoder(nn.Module):
    def __init__(self, in_channels, latent_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, latent_dim, kernel_size=5, stride=2, padding=2),  # Output: (B, latent_dim, T')
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)


class MaskedAutoEncoderTransformer(nn.Module):
    def __init__(self, input_channels=config.N_CHANNELS, seq_len=config.INPUT_WINDOW_SAMPLES, latent_dim=config.LATENT_DIM, num_heads=4, mask_ratio=0.3):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.encoder_conv = ConvEncoder(input_channels, latent_dim)

        # Obtenir taille temporelle réduite dynamiquement
        with torch.no_grad():
            dummy = torch.randn(1, input_channels, seq_len)
            self.latent_T = self.encoder_conv(dummy).shape[-1]

        # Transformer encodeur
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=latent_dim, nhead=num_heads, batch_first=True),
            num_layers=3
        )

        # Decodeur pour reconstruction du signal original
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(64, input_channels, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.Tanh()
        )

    def apply_mask(self, z):
        """Masque aléatoire sur la séquence latente z : shape (B, D, T)"""
        B, D, T = z.shape
        mask = torch.ones((B, T), dtype=torch.bool, device=z.device)

        num_mask = int(T * self.mask_ratio)
        for i in range(B):
            mask_idx = random.sample(range(T), num_mask)
            mask[i, mask_idx] = False  # False = masqué

        # Broadcasting vers (B, 1, T) pour appliquer à chaque canal
        expanded_mask = mask.unsqueeze(1)  # (B, 1, T)

        z_masked = z.clone()
        z_masked = z_masked * expanded_mask  # met à 0 les positions à masquer
        return z_masked, mask

    def forward(self, x):
        """
        x: (B, C, T) → output: reconstructed x̂, and optionally mask
        """
        z = self.encoder_conv(x)  # (B, D, T')
        z_masked, mask = self.apply_mask(z)

        # Transformer attend (B, T, D)
        z_input = z_masked.permute(0, 2, 1)  # (B, T, D)
        z_encoded = self.transformer(z_input)  # (B, T, D)
        z_encoded = z_encoded.permute(0, 2, 1)  # (B, D, T)

        x_recon = self.decoder(z_encoded)  # (B, C, T)
        return x_recon, x

    def extract_features(self, x):
        z = self.encoder_conv(x)  # (B, D, T)
        return z.mean(dim=-1)  # Global feature vector

