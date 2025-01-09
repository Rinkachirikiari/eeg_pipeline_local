import torch
import mne
from torch.utils.data import DataLoader, TensorDataset
from models.CNN import EEG_CNN
from models.MLP import SimpleEEG_MLP
from pipeline.train import train_model
from pipeline.evaluate import evaluate_model
from datasets.datasets import CombinedDataset
import config  # Importer le fichier de configuration

# Créer une instance du jeu de données combiné
combined_dataset = CombinedDataset(
    path_mcgill=config.PATH_MCGILL,
    path_laval=config.PATH_LAVAL,
    task_dict_mcgill=config.TASK_DICT_MCGILL,
    task_dict_laval=config.TASK_DICT_LAVAL,
    events = config.EVENTS,
    epochs_length=config.EPOCHS_LENGTH,
    average_reref=config.AVERAGE_REREF,
    keep_eeg_only=config.KEEP_EEG_ONLY,
    notch_filter=config.NOTCH_FILTER
)

# Charger les données d'un sujet
subject_data = combined_dataset._get_single_subject_data(0)  # Exemple pour le sujet index 0
train_data = subject_data["0"]["0mcgillsub003"]
test_data = subject_data["1"]["0mcgillsub003"]

# Fonction pour convertir en tenseurs
def eeg_to_tensor(raw_data, epoch_length=4):
    # Découpe le signal en epochs (fenêtres de 4 secondes)
    epochs = mne.make_fixed_length_epochs(raw_data, duration=epoch_length, preload=True)
    X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)

    # Convertir en tenseur PyTorch
    X_tensor = torch.tensor(X, dtype=torch.float32)

    # Création des labels à partir des descriptions d'annotations
    y_labels = []
    for annot in epochs.events:
        label = 0 if "audio" in raw_data.annotations.description else 1  # Exemple : 0 pour audio, 1 pour pain
        y_labels.append(label)

    y_tensor = torch.tensor(y_labels, dtype=torch.long)
    return X_tensor, y_tensor

X_train, y_train = eeg_to_tensor(train_data)
X_test, y_test = eeg_to_tensor(test_data)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=config.BATCH_SIZE, shuffle=False)

# Initialiser le modèle CNN
model = SimpleEEG_MLP()
model = model.to("cuda" if torch.cuda.is_available() else "cpu")

# Entraîner le modèle
train_model(model, train_loader, test_loader, epochs=config.EPOCHS, lr=config.LEARNING_RATE)

# Évaluer le modèle
evaluate_model(model, test_loader)

#TODO Activer CUDA sur le pipeline local 