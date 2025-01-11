import os
import torch
import json
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from pipeline.train import EEGModelTrainer
import mne
import config  # Import hyperparameters from config.py
import matplotlib.pyplot as plt

class WithinSession:
    def __init__(self, model, data_path='./data', results_path='./results', verbose=True):
        """
        WithinSession evaluation mode using hyperparameters from config.py.

        Args:
            model: The classification model (deep or non-deep).
            data_path: Path to the directory containing EEG data.
            results_path: Path to the directory where results will be saved.
            verbose: If True, print results for each participant.
        """
        self.model = model
        self.data_path = data_path
        self.results_path = results_path
        self.verbose = verbose

        # Hyperparameters from config.py
        self.train_size = config.TRAIN_SIZE
        self.valid_size = config.VALID_SIZE
        self.random_state = config.RANDOM_STATE
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Label mapping: 1 -> 0 (audio), 2 -> 1 (pain)
        self.label_mapping = {1: 0, 2: 1}
        self.results = {}  # Stores training results

        # Create results folder if it does not exist
        os.makedirs(self.results_path, exist_ok=True)

    def _map_labels(self, labels):
        """
        Maps original labels to corresponding values.
        """
        return torch.tensor([self.label_mapping[label.item()] for label in labels], dtype=torch.long)

    def _eeg_to_tensor(self, epochs):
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
        y = torch.tensor(y, dtype=torch.long)
        return X, y

    def _load_session_files(self, session_folder):
        """
        Loads session files (session 0 for training, session 1 for testing).

        Args:
            session_folder: Path to the session folder.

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

        X_train, y_train = self._eeg_to_tensor(session_0)
        X_test, y_test = self._eeg_to_tensor(session_1)

        return X_train, y_train, X_test, y_test

    def _prepare_dataloaders(self, X_train, y_train, X_valid, y_valid):
        """
        Prepares DataLoaders for training and validation.

        Args:
            X_train, y_train: Training data and labels.
            X_valid, y_valid: Validation data and labels.

        Returns:
            train_loader and valid_loader for batch processing.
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
        Evaluates the model on the test set.

        Args:
            model: The trained model.
            X_test, y_test: Test data and labels.

        Returns:
            Test accuracy and predicted labels.
        """
        y_test = self._map_labels(y_test)
        X_test_tensor = X_test.to(self.device)

        with torch.no_grad():
            y_pred_test = model(X_test_tensor).argmax(axis=1).cpu().numpy()

        accuracy_test = accuracy_score(y_test.cpu().numpy(), y_pred_test)
        return accuracy_test, y_test.cpu().numpy(), y_pred_test

    def save_results(self, session_name, accuracy_test, model_state_dict):
        """
        Saves training results and the model for a session.

        Args:
            session_name: Name of the session.
            accuracy_test: Test accuracy.
            model_state_dict: Model's state dictionary to be saved.
        """
        # Create a folder for the session results
        session_folder = os.path.join(self.results_path, session_name)
        os.makedirs(session_folder, exist_ok=True)

        # Save model weights
        torch.save(model_state_dict, os.path.join(session_folder, f"{session_name}_model.pth"))

        # Save results as a JSON file
        results = {
            "model_name": "SimpleEEGNet",
            "epochs": self.epochs,
            "learning_rate": config.LEARNING_RATE,
            "batch_size": self.batch_size,
            "accuracy_test": accuracy_test
        }
        with open(os.path.join(session_folder, f"{session_name}_results.json"), "w") as f:
            json.dump(results, f, indent=4)

        print(f"Results saved for {session_name} in {session_folder}")

    def plot_training_curves(self, session_name, train_losses, valid_losses):
        """
        Saves loss curves for training and validation.

        Args:
            session_name: Name of the session.
            train_losses: List of training losses per epoch.
            valid_losses: List of validation losses per epoch.
        """
        plt.figure()
        plt.plot(train_losses, label='Train Loss')
        plt.plot(valid_losses, label='Validation Loss')
        plt.title(f'Loss Curves for {session_name}')
        plt.legend()
        plt.savefig(os.path.join(self.results_path, session_name, f"{session_name}_loss_curves.png"))
        plt.close()

    def run(self, session_names=None):
        """
        Runs training and evaluation for one or more sessions.

        Args:
            session_names: List of session folder names or a single session name.
        
        Returns:
            Dictionary with test accuracies for each session.
        """
        if session_names is None:
            session_names = self._get_available_subjects()
        elif isinstance(session_names, str):
            session_names = [session_names]

        all_results = {}
        accuracies = []

        for session_name in session_names:
            session_folder = os.path.join(self.data_path, session_name)
            if not os.path.exists(session_folder):
                print(f"The folder {session_folder} does not exist. Skipped.")
                continue

            X_train, y_train, X_test, y_test = self._load_session_files(session_folder)
            X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, test_size=self.valid_size, random_state=self.random_state)
            train_loader, valid_loader = self._prepare_dataloaders(X_train, y_train, X_valid, y_valid)

            trainer = EEGModelTrainer(
                model=self.model,
                criterion=torch.nn.CrossEntropyLoss(),
                optimizer=torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE),
                device=self.device
            )
            trained_model, train_losses, valid_losses = trainer.train(train_loader, valid_loader, epochs=self.epochs)

            accuracy_test, y_true_test, y_pred_test = self._evaluate_test_set(trained_model, X_test, y_test)
            all_results[session_name] = {'accuracy_test': accuracy_test}

            accuracies.append(accuracy_test)
            print(f"Test Accuracy for session '{session_name}': {accuracy_test:.2f}")

            # Save results and loss curves
            self.save_results(session_name, accuracy_test, trained_model.state_dict())
            self.plot_training_curves(session_name, train_losses, valid_losses)

        # Display average accuracy across sessions
        if accuracies:
            average_accuracy = sum(accuracies) / len(accuracies)
            print(f"\nAverage accuracy across all evaluated sessions: {average_accuracy:.2f}")

        return all_results
