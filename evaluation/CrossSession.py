import os
import torch
import json
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from pipeline.train import EEGModelTrainer
import mne
import config
import utils
from utils.plot_utils import plot_training_curves
from utils.save_utils import save_results
from utils.data_utils import map_labels, eeg_to_tensor, prepare_dataloaders, evaluate_test_set
import matplotlib.pyplot as plt

class CrossSession:
    def __init__(self, model, data_path='./data', results_path='./results', verbose=True):
        """
        CrossSession evaluation mode using hyperparameters from config.py.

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
        self.test_size = config.TEST_SIZE
        self.random_state = config.RANDOM_STATE
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        # Label mapping: 1 -> 0 (audio), 2 -> 1 (pain)
        self.label_mapping = {1: 0, 2: 1}
        self.results = {}  # Stores training results

        # Create results folder if it does not exist
        os.makedirs(self.results_path, exist_ok=True)

    def load_session_files_cross_session(self, session_folder, session_number):
        """
        Loads EEG data from a specified session file for CrossSession evaluation.

        Args:
            session_folder: Path to the session folder.
            session_number: 0 for first session, 1 for second session.

        Returns:
            Tensors for full session data (X, y).
        """
        participant_name = os.path.basename(session_folder)
        session_file_path = os.path.join(session_folder, f'{participant_name}_session_{session_number}_epo.fif')

        if not os.path.exists(session_file_path):
            raise FileNotFoundError(f"The session file {session_number} is missing for {participant_name} in {session_folder}")

        session = mne.read_epochs(session_file_path, preload=True)

        # Convert EEG data to tensors
        X, y = eeg_to_tensor(session, self.label_mapping)

        return X, y

    def run(self, session_names=None):
        """
        Runs the cross-session evaluation: training on session 0 and testing on session 1.

        Args:
            session_names: List of participant folders to evaluate.

        Returns:
            Dictionary of results.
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

            # Load session 0 for training and session 1 for testing
            X_train, y_train = self.load_session_files_cross_session(session_folder, 0)
            X_test, y_test = self.load_session_files_cross_session(session_folder, 1)

            # Split training set into training and validation
            X_train, X_valid, y_train, y_valid = train_test_split(
                X_train, y_train, test_size=self.valid_size, random_state=self.random_state
            )

            # Prepare DataLoaders
            train_loader, valid_loader = prepare_dataloaders(X_train, y_train, X_valid, y_valid, self.batch_size)

            # Train the model
            trainer = EEGModelTrainer(
                model=self.model,
                criterion=torch.nn.CrossEntropyLoss(),
                optimizer=torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE),
                device=self.device
            )
            trained_model, train_losses, valid_losses = trainer.train(train_loader, valid_loader, epochs=self.epochs)

            # Evaluate the model on the test set
            accuracy_test, y_true_test, y_pred_test = evaluate_test_set(trained_model, X_test, y_test, self.device)
            all_results[session_name] = {'accuracy_test': accuracy_test}

            accuracies.append(accuracy_test)
            if self.verbose:
                print(f"Test Accuracy for cross-session '{session_name}': {accuracy_test:.2f}")

            # Save results and plot loss curves
            save_results(self.results_path, session_name, accuracy_test, trained_model.state_dict(), self.epochs, config.LEARNING_RATE, self.batch_size)
            plot_training_curves(self.results_path, session_name, train_losses, valid_losses)

        if accuracies:
            average_accuracy = sum(accuracies) / len(accuracies)
            print(f"\nAverage accuracy across all cross-session evaluations: {average_accuracy:.2f}")

        return all_results

    def _get_available_subjects(self):
        """
        Helper function to retrieve available subject folders.

        Returns:
            List of subject folder names.
        """
        return [name for name in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, name))]
