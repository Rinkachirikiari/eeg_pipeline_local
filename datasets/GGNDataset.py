import os

import mne
import numpy as np
import torch
from mne import read_epochs
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

class GGNDataset(torch.utils.data.Dataset):
    def __init__(self, data, topology, labels):
        self.data = data
        self.topology = topology
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.topology, self.labels[idx]