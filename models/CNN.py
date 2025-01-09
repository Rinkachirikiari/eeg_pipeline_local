from models.base import BaseModel
import torch.nn as nn

class EEG_CNN(nn.Module):
    def __init__(self, input_channels=64, num_classes=2):
        super(EEG_CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=(3, 3))
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64, 128)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        print(f"Shape après conv: {x.shape}")
        x = x.view(x.size(0), -1)  # Aplatir
        x = self.fc1(x)
        return x
