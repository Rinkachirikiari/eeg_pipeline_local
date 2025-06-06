import torch
from torch.utils.data import Dataset
import mne
import numpy as np
import os
import json
import config
import torch.nn as nn
import torch.nn.functional as F

from eeg_ssl.ssl_models.autoencoders import EEGAutoEncoder
from eeg_ssl.ssl_models.masked_autoencoders import MaskedAutoEncoderTransformer

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier



class EEGDataset(Dataset):
    def __init__(self, data_paths):
        self.data = []
        for path in data_paths:
            epochs = mne.read_epochs(path, preload=True)  # Shape (N, C, T)
            self.data.append(epochs)
        self.data = np.concatenate(self.data, axis=0)
        self.data = torch.tensor(self.data, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.data[idx]  # Entrée = Sortie pour l'Autoencoder
    

def adjust_sequence_length(data, target_len=1001):
    """Ajoute du padding ou tronque les séquences pour qu'elles aient la bonne taille"""
    fixed_data = []
    for epoch in data:
        if epoch.shape[-1] > target_len:
            fixed_data.append(epoch[:, :target_len])  # Tronquer
        elif epoch.shape[-1] < target_len:
            pad = np.zeros((epoch.shape[0], target_len - epoch.shape[-1]))  # Padding
            fixed_data.append(np.concatenate([epoch, pad], axis=-1))
        else:
            fixed_data.append(epoch)
    return np.array(fixed_data)



def save_results(results_path, model_name, subject_name, reconstruction_loss, test_accuracy_classifier, model_state_dict, epochs, learning_rate, batch_size):
    """
    Saves training results and the model for a subject.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the SSL model used.
        subject_name: Name of the subject.
        reconstruction_loss: Average loss on validation set to assess reconstruction capability.
        test_accuracy_classifier: Test accuracy of the classifier.
        model_state_dict: Model's state dictionary to be saved.
        epochs: Number of training epochs.
        learning_rate: Learning rate used during training.
        batch_size: Batch size used during training.
    """
    # 🔹 Créer un dossier pour stocker les résultats
    subject_folder = os.path.join(results_path, model_name, subject_name)
    os.makedirs(subject_folder, exist_ok=True)

    # 🔹 Sauvegarde des poids du modèle
    torch.save(model_state_dict, os.path.join(subject_folder, f"{subject_name}_model.pth"))

    # 🔹 Sauvegarde des résultats sous format JSON
    results = {
        "model_name": model_name,
        "subject_name": subject_name,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "reconstruction_loss": reconstruction_loss,
        "test_accuracy_classifier": test_accuracy_classifier
    }
    
    with open(os.path.join(subject_folder, f"{subject_name}_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"✅ Results saved for {subject_name} in {subject_folder}")
    

import matplotlib.pyplot as plt

def plot_and_save_loss_curves(train_losses, val_losses, subject_name, fold, save_dir):
    """
    Plots and saves the training and validation loss curves for a given subject and fold.

    Args:
        train_losses (list of float): Training loss values per epoch.
        val_losses (list of float): Validation loss values per epoch.
        subject_name (str): Name of the subject.
        fold (int): Fold number (1-based index).
        save_dir (str): Directory where the plot will be saved.
    """
    os.makedirs(save_dir, exist_ok=True)

    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Reconstruction Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curves - {subject_name} Fold {fold}")
    plt.legend()
    plt.grid(True)

    save_path = os.path.join(save_dir, f"{subject_name}_fold{fold}_loss_curves.png")
    plt.savefig(save_path)
    plt.close()


def masked_ae_cosine_loss(x_pred, x_true):
    """
        Cosine similarity loss entre x_pred et x_true. 
        Tronque x_pred si nécessaire pour correspondre à x_true.
    """
    if x_pred.shape[-1] > x_true.shape[-1]:
            x_pred = x_pred[..., :x_true.shape[-1]]
    elif x_pred.shape[-1] < x_true.shape[-1]:
            x_true = x_true[..., :x_pred.shape[-1]]
            
    return 1 - F.cosine_similarity(x_pred, x_true, dim=-1).mean()

def select_loss_from_model_name(model_name):
    """
    Retourne la fonction de perte appropriée selon le nom du modèle.
    """
    model_name = model_name.lower()
    print(model_name)
    if "autoencoder" in model_name:
        return nn.L1Loss()
    elif "masked" in model_name:
        return masked_ae_cosine_loss
        
    else:
        raise ValueError(f"Aucune fonction de perte définie pour le modèle : {model_name}")
    
def get_ssl_classifier(name):
    if name.lower() == 'svm':
        return SVC
    elif name.lower() in ['logreg', 'logistic', 'logisticregression']:
        return LogisticRegression
    elif name.lower() in ['RFC', 'RandomForestClassifier']:
        return RandomForestClassifier
    elif name == 'mlp':
        def build_mlp():
            return MLPClassifier(
                hidden_layer_sizes=(30, 30),
                activation='relu',
                solver='adam',
                learning_rate_init=0.0005,
                max_iter=200,
                random_state=config.RANDOM_STATE
            )
        return build_mlp
    else:
        raise ValueError(f"Unsupported classifier type: {name}")

def get_ssl_model(name):
    if name.lower() == 'autoencoder':
        return EEGAutoEncoder
    elif name.lower() == 'masked':
        return MaskedAutoEncoderTransformer
    else:
        raise ValueError(f"Unsupported SSL model name: {name}")