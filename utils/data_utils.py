import os
import torch
from torch.utils.data import Dataset
import mne
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score
import pytorch_lightning as pl
import datasets.GGNDataset
from sklearn.preprocessing import StandardScaler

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



from sklearn.preprocessing import StandardScaler
import torch
import numpy as np

from sklearn.preprocessing import StandardScaler
import numpy as np
import torch

def fit_scaler_and_transform_train(X_train, is_ml_model):
    """
    Fit a StandardScaler on X_train and return the normalized version + the scaler.
    
    Args:
        X_train: Tensor or ndarray (N, C, T)
        is_ml_model: bool — whether to flatten to (N, C*T)

    Returns:
        X_train_scaled: torch.Tensor (flattened or shaped)
        scaler: fitted StandardScaler
        shape_info: (C, T) for reshaping non-ML models
    """
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.cpu().numpy()

    if is_ml_model:
        X_flat = X_train.reshape(X_train.shape[0], -1)
        scaler = StandardScaler().fit(X_flat)
        X_scaled = scaler.transform(X_flat)
        return torch.tensor(X_scaled, dtype=torch.float32), scaler, None

    else:
        N, C, T = X_train.shape
        X_flat = X_train.reshape(N, -1)
        scaler = StandardScaler().fit(X_flat)
        X_scaled = scaler.transform(X_flat).reshape(N, C, T)
        return torch.tensor(X_scaled, dtype=torch.float32), scaler, (C, T)

def transform_set(X, scaler, is_ml_model, shape_info=None):
    """
    Apply fitted scaler to X_valid or X_test.
    
    Args:
        X: Tensor or ndarray (N, C, T)
        scaler: fitted StandardScaler
        is_ml_model: bool
        shape_info: (C, T) if is_ml_model=False

    Returns:
        torch.Tensor normalized
    """
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()

    if is_ml_model:
        X_flat = X.reshape(X.shape[0], -1)
        X_scaled = scaler.transform(X_flat)
        return torch.tensor(X_scaled, dtype=torch.float32)

    else:
        N = X.shape[0]
        C, T = shape_info
        X_flat = X.reshape(N, -1)
        X_scaled = scaler.transform(X_flat).reshape(N, C, T)
        return torch.tensor(X_scaled, dtype=torch.float32)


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


def prepare_dataloader(features, labels, batch_size=32, shuffle=False, model_type=None, device='cpu'):
    """
    Creates a single DataLoader for a given set of features and labels.

    Args:
        features: Input features (X)
        labels: Target labels (y)
        batch_size: Batch size for the dataloader
        shuffle: Whether to shuffle the data
        model_type: Type of model (e.g., 'GGN' or None)

    Returns:
        A DataLoader for the provided data
    """
    if features is None or labels is None:
        return None
    features.to(device)
    labels.to(device)
    # Create appropriate dataset based on model type
    if model_type == 'GGN':
        base_path = os.path.dirname(os.path.abspath(__file__))
        epoch_topology_path = os.path.join(base_path, '..', 'data', 'combined_topology.pt')
        epoch_topology = torch.load(epoch_topology_path)
        epoch_topology = epoch_topology.to(device)
        dataset = datasets.GGNDataset.GGNDataset(features, epoch_topology, labels)
    else:
        dataset = torch.utils.data.TensorDataset(features, labels)

    # Create and return dataloader
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )


def load_topology():
    epoch_topology_path = os.path.join('./data', 'combined_topology.pt')
    return torch.load(epoch_topology_path)


def evaluate_test_set(model, loader, device='cuda', model_type=None):
    """
       Evaluates the model using a data loader.

       Args:
           model: The trained model.
           loader: DataLoader for the evaluation data.
           device: Device to run the model (CPU or GPU).
           model_type: Type of the model.

       Returns:
           Accuracy score and predicted labels.
       """
    all_preds = []
    all_labels = []
    model.to(device)
    with torch.no_grad():
        if model_type == 'GGN':
            for X_batch, topology, y_batch in loader:
                X_batch = X_batch.to(device)
                topology = topology.to(device)
                y_batch = y_batch.to(device)

                outputs = model(X_batch, topology)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
        else:
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    return accuracy, np.array(all_labels), np.array(all_preds)


def count_classes(y):
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()
    y = [int(label) for label in y]
    return dict(Counter(y))
