import torch
import numpy as np
import mne
from eeg_ssl.ssl_models.autoencoders import EEGAutoEncoder

# Charger le modèle entraîné
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EEGAutoEncoder(input_channels=64, seq_len=1000, latent_dim=128).to(device)
model.load_state_dict(torch.load("ssl/autoencoder_weights.pth"))
model.eval()

# Chargement des données
data_paths = ["./data/laval_2/laval_2_session_0_epo.fif", "./data/laval_2/laval_2_session_1_epo.fif"]
features, labels = [], []

for path in data_paths:
    raw = mne.io.read_raw_fif(path, preload=True)
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=1.0).get_data()  # (N, C, T)
    X = torch.tensor(epochs, dtype=torch.float32).to(device)

    with torch.no_grad():
        embeddings = model.extract_features(X).cpu().numpy()
    
    features.append(embeddings)
    # Suppose que tes labels sont accessibles d'une certaine manière
    labels.append(np.ones(embeddings.shape[0]))  # Remplace par les vrais labels

# Sauvegarde des embeddings
np.save("ssl/embeddings.npy", np.concatenate(features, axis=0))
np.save("ssl/labels.npy", np.concatenate(labels, axis=0))

print("Features extraites et sauvegardées !")