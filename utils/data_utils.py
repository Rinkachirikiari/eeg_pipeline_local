import os
import torch
from torch.utils.data import Dataset
import mne
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score

def map_labels(labels, label_mapping):
    """
    Maps original labels to corresponding values.

    Args:
        labels: Original labels tensor.
        label_mapping: Dictionary mapping original labels to new values.

    Returns:
        Tensor of mapped labels.
    """
    return torch.tensor([label_mapping[label.item()] for label in labels], dtype=torch.long)

def eeg_to_tensor(epochs, label_mapping):
    """
    Converts MNE Epochs data into PyTorch tensors.

    Args:
        epochs: MNE Epochs object containing EEG data.

    Returns:
        Tuple of tensors (X, y) representing data and labels.
    """
    X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_timepoints)
    y = epochs.events[:, -1]  # Labels are in the last column of events
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor([label_mapping[label] for label in y], dtype=torch.long)
    return X, y


def load_session_files_cross_session(session_folder, label_mapping):
    """
    Loads session files (session 0 for training, session 1 for testing).

    Args:
        session_folder: Path to the session folder.
        label_mapping: Dictionary mapping original labels to new values.

    Returns:
        Tensors for training and testing data (X_train, y_train, X_test, y_test).
    """

    participant_name = os.path.basename(session_folder)
    session_0_path = os.path.join(session_folder, f'{participant_name}_session_0_epo.fif')
    session_1_path = os.path.join(session_folder, f'{participant_name}_session_1_epo.fif')

    if not os.path.exists(session_0_path) or not os.path.exists(session_1_path):
        raise FileNotFoundError(f"Session 0 or 1 files are missing for {participant_name} in {session_folder}")

    session_0 = mne.read_epochs(session_0_path, preload=True)
    session_1 = mne.read_epochs(session_1_path, preload=True)

    X_train, y_train = eeg_to_tensor(session_0, label_mapping)
    X_test, y_test = eeg_to_tensor(session_1, label_mapping)

    return X_train, y_train, X_test, y_test



def load_subject_data(subject_name, data_path, label_mapping):
    """
    Loads EEG data for both sessions of a single subject.

    Args:
        subject_name: Name of the subject to load.
        data_path: Path to the directory containing EEG data.
        label_mapping: Dictionary mapping original labels to target labels.

    Returns:
        X_combined, y_combined: Concatenated EEG data and labels from both sessions.
    """
    subject_folder = os.path.join(data_path, subject_name)
    session_files = [
        os.path.join(subject_folder, f"{subject_name}_session_0_epo.fif"),
        os.path.join(subject_folder, f"{subject_name}_session_1_epo.fif")
    ]

    all_X, all_y = [], []

    for session_file in session_files:
        if not os.path.exists(session_file):
            print(f"⚠️ Warning: Session file not found: {session_file}")
            continue

        session = mne.read_epochs(session_file, preload=True)
        X, y = eeg_to_tensor(session, label_mapping)

        all_X.append(X)
        all_y.append(y)

    if not all_X:  
        raise FileNotFoundError(f"🚨 No session files found for {subject_name} in {subject_folder}")

    X_combined = torch.cat(all_X, dim=0)
    y_combined = torch.cat(all_y, dim=0)

    return X_combined, y_combined

def prepare_dataloaders(X_train, y_train, X_valid, y_valid, batch_size):
    """
    Prepares DataLoaders for training and validation.

    Args:
        X_train, y_train: Training data and labels.
        X_valid, y_valid: Validation data and labels.
        batch_size: Size of each batch during training.

    Returns:
        train_loader and valid_loader for batch processing.
    """
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    valid_dataset = torch.utils.data.TensorDataset(X_valid, y_valid)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    return train_loader, valid_loader

def evaluate_test_set(model, X_test, y_test, device='cuda'):
    """
    Evaluates the model on the test set.

    Args:
        model: The trained model.
        X_test, y_test: Test data and labels.
        device: Device to run the model (CPU or GPU).
        label_mapping: Dictionary mapping original labels to new values.

    Returns:
        Test accuracy and predicted labels.
    """
    model.to(device)
    X_test_tensor = X_test.to(device)

    with torch.no_grad():
        y_pred_test = model(X_test_tensor).argmax(axis=1).cpu().numpy()

    accuracy_test = accuracy_score(y_test.cpu().numpy(), y_pred_test)
    return accuracy_test, y_test.cpu().numpy(), y_pred_test


def count_classes(y):
    
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()  
    y = [int(label) for label in y]  
    return dict(Counter(y))

def truncate_collate_fn(batch):
    """
    Tronque toutes les séquences EEG et les labels à la taille minimale du batch.
    """
    X_batch, y_batch = zip(*batch)
    
    # Trouver la longueur minimale parmi toutes les séquences EEG
    min_trials = min([x.shape[0] for x in X_batch])
    
    # Tronquer toutes les séquences EEG et les labels à cette longueur
    X_truncated = [x[:min_trials] for x in X_batch]
    y_truncated = [y[:min_trials] for y in y_batch]  

    # Empiler les tensors correctement
    X_tensor = torch.stack(X_truncated)
    y_tensor = torch.stack(y_truncated)

    return X_tensor, y_tensor

class EEGDataset(Dataset):
    """Dataset EEG qui charge chaque sujet individuellement pour éviter de surcharger la mémoire."""
    def __init__(self, subjects, data_path, label_mapping):
        self.subjects = subjects
        self.data_path = data_path
        self.label_mapping = label_mapping

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        subject = self.subjects[idx]
        X_sub, y_sub = load_subject_data(subject, self.data_path, self.label_mapping)
        return X_sub, y_sub