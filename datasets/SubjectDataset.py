import os

import mne
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SubjectDataset(Dataset):
    def __init__(self, subject_name, data_path='./cross_subject_data', model_type=None):
        self.subject_name = subject_name
        self.data_path = data_path
        self.model_type = model_type

        self.x_path = os.path.join(data_path, f"{subject_name}_X.pt")
        self.y_path = os.path.join(data_path, f"{subject_name}_y.pt")
        self.topology_path = os.path.join(data_path, f"{subject_name}_topology.pt") if model_type == "GGN" else None

        self._loaded = False
        self.length = torch.load(self.y_path).shape[0]

    def _load_once(self):
        if not self._loaded:
            self.x = torch.load(self.x_path).to("cuda", non_blocking=True)
            self.y = torch.load(self.y_path).to("cuda", non_blocking=True)
            if self.model_type == "GGN":
                self.topology = torch.load(self.topology_path).to("cuda", non_blocking=True)
            self._loaded = True

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        self._load_once()
        if self.model_type == "GGN":
            return self.x[idx], self.topology, self.y[idx]
        return self.x[idx], self.y[idx]

