import torch
from torch.utils.data import Dataset
import mne
import numpy as np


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
    

def adjust_sequence_length(data, target_len=1001):
    """Ajoute du padding ou tronque les séquences pour qu'elles aient la bonne taille"""
    fixed_data = []
    for epoch in data:
        if epoch.shape[-1] > target_len:
            fixed_data.append(epoch[:, :target_len])  # Tronquer
        elif epoch.shape[-1] < target_len:
            pad = np.zeros((epoch.shape[0], target_len - epoch.shape[-1]))  # Padding
            fixed_data.append(np.concatenate([epoch, pad], axis=-1))
        else:
            fixed_data.append(epoch)
    return np.array(fixed_data)