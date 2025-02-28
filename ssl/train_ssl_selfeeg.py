import torch
from torch.utils.data import DataLoader
import selfeeg as seeg
import yaml

# Charger la configuration
with open("./ssl/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Charger les données EEG (sans labels)
dataset = seeg.dataloading.EEGDataset(config["dataset_path"], supervised=False)