import torch
from torch.utils.data import Dataset
import mne
import numpy as np
import os
import json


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



def save_results(results_path, model_name, subject_name, validation_accuracy_AE, test_accuracy_classifier, model_state_dict, epochs, learning_rate, batch_size):
    """
    Saves training results and the model for a subject.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the SSL model used.
        subject_name: Name of the subject.
        validation_accuracy_AE: Validation accuracy of the AutoEncoder.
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
        "validation_accuracy_AE": validation_accuracy_AE,
        "test_accuracy_classifier": test_accuracy_classifier
    }
    
    with open(os.path.join(subject_folder, f"{subject_name}_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"✅ Results saved for {subject_name} in {subject_folder}")
