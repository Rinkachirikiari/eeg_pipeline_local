import torch

class GGNDataset(torch.utils.data.Dataset):
    def __init__(self, data, topology, labels):
        self.data = data
        self.topology = topology
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.topology, self.labels[idx]