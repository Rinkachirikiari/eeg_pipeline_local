import torch
import numpy as np
import mne
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from eeg_ssl.ssl_models.autoencoders import EEGAutoEncoder
from eeg_ssl.ssl_utils import adjust_sequence_length

# Charger le modèle entraîné
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EEGAutoEncoder(input_channels=64, seq_len=1001, latent_dim=128).to(device)
model.load_state_dict(torch.load("eeg_ssl/results/autoencoder_weights.pth"))
model.eval()

# Chargement des données
data_paths = ["./data/laval_2/laval_2_session_0_epo.fif", "./data/laval_2/laval_2_session_1_epo.fif"]
features, labels = [], []

for path in data_paths:
    try:
        epochs = mne.read_epochs(path, preload=True)  # Charger en tant qu'epochs
        data = epochs.get_data()  # Shape (N, 64, T)

        # Vérifier la taille et ajuster si nécessaire
        if data.shape[-1] != 1001:
            print(f"⚠️ WARNING: Taille incorrecte ({data.shape[-1]} échantillons), padding/troncature appliqué.")
            data = adjust_sequence_length(data, target_len=1001)

        X = torch.tensor(data, dtype=torch.float32).to(device)

        with torch.no_grad():
            embeddings = model.extract_features(X).cpu().numpy()
        
        features.append(embeddings)
        labels.append(epochs.events[:, -1])  # Utiliser les vrais labels des epochs

    except Exception as e:
        print(f"❌ Erreur lors du chargement de {path}: {e}")

# Sauvegarde des embeddings
np.save("eeg_ssl/results/embeddings.npy", np.concatenate(features, axis=0))
np.save("eeg_ssl/results/labels.npy", np.concatenate(labels, axis=0))

print("Features extraites et sauvegardées !")