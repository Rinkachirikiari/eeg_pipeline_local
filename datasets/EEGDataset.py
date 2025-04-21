import os
import torch
from torch.utils.data import Dataset, TensorDataset

class EEGDataset(Dataset):
    """
    Dataset capable of handling both GGN and standard EEG classification.

    For GGN models, loads a fixed graph topology and returns (data, topology, label).
    For other models, returns (data, label).

    Args:
        data (Tensor): EEG signals, shape [N, C, T].
        labels (Tensor): Target labels, shape [N].
        model_type (str, optional): 'GGN' to use graph dataset logic; anything else for standard.
        topology_path (str, optional): Path to the saved topology for GGN. If None, uses default relative location.
        transform (callable, optional): Augmentation transform that takes (x, y) and returns (x_aug, y).
        device (str or torch.device): Device on which to load tensors and topology.
    """
    def __init__(
        self,
        data,
        labels,
        model_type,
        transform=None,
        device='cpu'
    ):
        self.data = data.to(device)
        self.labels = labels.to(device)
        self.model_type = (model_type or '').upper()
        self.transform = transform
        self.device = device

        if self.model_type == 'GGN':
            base_path = os.path.dirname(os.path.abspath(__file__))
            topo_path = os.path.join(base_path, '..', 'data', 'combined_topology.pt')
            self.topology = torch.load(topo_path, map_location=device)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]    # Tensor [C, T]
        y = self.labels[idx]

        # Apply augmentation if provided
        if self.transform is not None:
            x, y = self.transform(x, y)

        # Return with or without topology
        if self.model_type == 'GGN':
            return x, self.topology, y
        else:
            return x, y
