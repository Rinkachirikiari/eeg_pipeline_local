import torch
import torch.nn as nn

class SimpleEEG_MLP(nn.Module):
    def __init__(self, input_size=64 * 2001, num_classes=2):
        super(SimpleEEG_MLP, self).__init__()
        # Couche fully connected simple
        self.fc1 = nn.Linear(input_size, 128)  # Première couche cachée
        self.relu = nn.ReLU()  # Fonction d'activation
        self.fc2 = nn.Linear(128, num_classes)  # Couche de sortie

    def forward(self, x):
        #print("La dimension de l'entrée est :", x.shape)
        x = x.view(x.size(0), -1)  # Aplatir : (batch_size, input_size)
        x = self.fc1(x)  # Couche fully connected
        x = self.relu(x)  # Activation ReLU
        x = self.fc2(x)  # Couche de sortie
        return x