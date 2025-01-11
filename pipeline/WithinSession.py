import os
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from pipeline.train import EEGModelTrainer
import mne
import config  # Import des hyperparamètres

class WithinSession:
    def __init__(self, model, data_path='./data', verbose=True):
        """
        Mode d'évaluation WithinSession utilisant les hyperparamètres depuis config.py.
        
        Args:
            model: Modèle de classification (deep ou non-deep).
            data_path: Chemin vers le répertoire contenant les données EEG.
            verbose: Si True, affiche les résultats pour chaque participant.
        """
        self.model = model
        self.data_path = data_path
        self.verbose = verbose

        # Hyperparamètres depuis config.py
        self.train_size = config.TRAIN_SIZE
        self.valid_size = config.VALID_SIZE
        self.random_state = config.RANDOM_STATE
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Mapping des labels : 1 -> 0 (audio), 2 -> 1 (douleur)
        self.label_mapping = {1: 0, 2: 1}

    def _map_labels(self, labels):
        """
        Applique le mapping des labels.
        """
        return torch.tensor([self.label_mapping[label.item()] for label in labels], dtype=torch.long)

    def _eeg_to_tensor(self, epochs):
        """
        Convertit les données MNE Epochs en tenseurs PyTorch.
        """
        X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_timepoints)
        y = epochs.events[:, -1]  # Les labels sont dans la dernière colonne des events
        X = torch.tensor(X, dtype=torch.float32)  # Convertir en tenseurs
        y = torch.tensor(y, dtype=torch.long)
        return X, y

    def _load_session_files(self, session_folder):
        """
        Charge les fichiers `.fif` pour une session donnée en fonction du nom du participant.
        
        Args:
            session_folder: Chemin vers le dossier de session (ex. './data/laval_2').
        
        Returns:
            Tenseurs X_train, y_train, X_test, y_test pour la session.
        """
        # Nom du participant basé sur le nom du dossier (par ex. 'laval_2', 'mcgill_12', etc.)
        participant_name = os.path.basename(session_folder)

        # Construction des chemins des fichiers .fif
        session_0_path = os.path.join(session_folder, f'{participant_name}_session_0_epo.fif')
        session_1_path = os.path.join(session_folder, f'{participant_name}_session_1_epo.fif')

        if not os.path.exists(session_0_path) or not os.path.exists(session_1_path):
            raise FileNotFoundError(f"Les fichiers de session 0 ou 1 sont manquants pour {participant_name} dans {session_folder}")

        # Charger les epochs MNE
        session_0 = mne.read_epochs(session_0_path, preload=True)
        session_1 = mne.read_epochs(session_1_path, preload=True)

        # Convertir en tenseurs
        X_train, y_train = self._eeg_to_tensor(session_0)
        X_test, y_test = self._eeg_to_tensor(session_1)

        return X_train, y_train, X_test, y_test

    def _prepare_dataloaders(self, X_train, y_train, X_valid, y_valid):
        """
        Prépare les DataLoaders PyTorch pour l'entraînement et la validation.
        """
        y_train = self._map_labels(y_train)
        y_valid = self._map_labels(y_valid)

        train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
        valid_dataset = torch.utils.data.TensorDataset(X_valid, y_valid)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, pin_memory=True)
        valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=True)
        return train_loader, valid_loader

    def _evaluate_test_set(self, model, X_test, y_test):
        """
        Évalue le modèle sur le jeu de test.
        """
        y_test = self._map_labels(y_test)
        X_test_tensor = X_test.to(self.device)
        

        with torch.no_grad():
            y_pred_test = model(X_test_tensor).argmax(axis=1).cpu().numpy()

        accuracy_test = accuracy_score(y_test.cpu().numpy(), y_pred_test)

        if self.verbose:
            print("Classification Report:")
            print(classification_report(y_test.cpu().numpy(), y_pred_test))

        return accuracy_test, y_test.cpu().numpy(), y_pred_test

    def _get_available_subjects(self):
        """
        Récupère tous les sous-dossiers disponibles pour l'évaluation.
        """
        return [d for d in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, d))]

    def run(self, session_names=None):
        """
        Exécute l'entraînement et l'évaluation pour un ou plusieurs sous-dossiers.
        
        Args:
            session_names: Nom(s) du ou des sous-dossiers contenant les fichiers de session.
        
        Returns:
            Dictionnaire avec les résultats de l'évaluation.
        """
        if session_names is None:
            # Prend tous les sujets s'ils ne sont pas spécifiés
            session_names = self._get_available_subjects()
        elif isinstance(session_names, str):
            session_names = [session_names]

        all_results = {}

        for session_name in session_names:
            session_folder = os.path.join(self.data_path, session_name)

            if not os.path.exists(session_folder):
                print(f"Le dossier {session_folder} n'existe pas. Ignoré.")
                continue

            # Charger les données EEG des fichiers .fif
            X_train, y_train, X_test, y_test = self._load_session_files(session_folder)

            # Split train + valid
            X_train, X_valid, y_train, y_valid = train_test_split(
                X_train, y_train, test_size=self.valid_size, random_state=self.random_state
            )

            # Préparer les DataLoaders
            train_loader, valid_loader = self._prepare_dataloaders(X_train, y_train, X_valid, y_valid)

            # Entraînement du modèle
            trainer = EEGModelTrainer(
                model=self.model,
                criterion=torch.nn.CrossEntropyLoss(),
                optimizer=torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE),
                device=self.device
            )
            trained_model = trainer.train(train_loader, valid_loader, epochs=self.epochs)

            # Évaluation sur le jeu de test
            accuracy_test, y_true_test, y_pred_test = self._evaluate_test_set(trained_model, X_test, y_test)

            all_results[session_name] = {
                'accuracy_test': accuracy_test,
                'y_true_test': y_true_test,
                'y_pred_test': y_pred_test,
            }

            print(f"Test Accuracy for session '{session_name}': {accuracy_test:.2f}")

        return all_results
