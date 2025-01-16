import torch
import mne
from torch.utils.data import DataLoader, TensorDataset
from models.CNN import EEG_CNN
from models.MLP import SimpleEEG_MLP
from pipeline.train import train_model
from pipeline.evaluate import evaluate_model
from datasets.datasets import CombinedDataset
import config  # Importer le fichier de configuration

import torch
from torch.utils.data import DataLoader
from models.CNN import EEG_CNN  # Ton modèle CNN
from pipeline.train import train_model  # Fonction d'entraînement
from pipeline.evaluate import evaluate_model  # Fonction d'évaluation
import mne

# Configuration
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Chemins vers les fichiers .fif
session_0_path = "data\laval_2\laval_2_session_0_epo.fif"
session_1_path = "data\laval_2\laval_2_session_1_epo.fif"

# Charger les fichiers .fif
session_0 = mne.read_epochs(session_0_path, preload=True)
session_1 = mne.read_epochs(session_1_path, preload=True)

# Conversion des données en tenseurs PyTorch
def eeg_to_tensor(epochs):
    X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_timepoints)
    y = epochs.events[:, -1]  # Les labels sont dans la dernière colonne des events
    X = torch.tensor(X, dtype=torch.float32)  # Convertir en tenseurs
    y = torch.tensor(y, dtype=torch.long)
    return X, y

# Préparer les tenseurs d'entraînement et de test
X_train, y_train = eeg_to_tensor(session_0)
X_test, y_test = eeg_to_tensor(session_1)


mapping = {1: 0, 2: 1}  # 0 pour audio, 1 pour pain

# Application du mapping sur y_train et y_test
y_train = [mapping[y.item()] for y in y_train]  # Convertir les tenseurs en entiers
y_test = [mapping[y.item()] for y in y_test]


# Créer les DataLoaders
train_loader = DataLoader(list(zip(X_train, y_train)), batch_size=config.BATCH_SIZE, shuffle=True)
test_loader = DataLoader(list(zip(X_test, y_test)), batch_size=config.BATCH_SIZE, shuffle=False)

# Initialiser le modèle CNN
model = SimpleEEG_MLP()
model.to(DEVICE)

# Entraîner sur la session 0
print("\n=== Entraînement sur la session 0 ===")
train_model(model, train_loader, test_loader, epochs=config.EPOCHS, lr=config.LEARNING_RATE)

# Tester sur la session 1
print("\n=== Évaluation sur la session de test (Session 1) ===")
evaluate_model(model, test_loader)


