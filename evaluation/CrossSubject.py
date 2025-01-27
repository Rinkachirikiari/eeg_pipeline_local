import os
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from pipeline.train import EEGModelTrainer
import mne
import config
from utils.plot_utils import plot_and_save_confusion_matrix
from utils.save_utils import save_results
from utils.data_utils import eeg_to_tensor, prepare_dataloaders, evaluate_test_set


class CrossSubject:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True):
        """
        CrossSubject evaluation mode using hyperparameters from config.py.

        Args:
            model: The classification model (deep or non-deep).
            data_path: Path to the directory containing EEG data.
            results_path: Path to the directory where results will be saved.
            verbose: If True, print results for each participant.
        """
        self.model = model
        self.model_name = model_name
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

    def load_subject_data(self, subject_name):
        """
        Loads EEG data for both sessions of a single subject.

        Args:
            subject_name: Name of the subject to load.

        Returns:
            X, y: Combined EEG data and labels from both sessions.
        """
        subject_folder = os.path.join(self.data_path, subject_name)
        session_0_file = os.path.join(subject_folder, f'{subject_name}_session_0_epo.fif')
        session_1_file = os.path.join(subject_folder, f'{subject_name}_session_1_epo.fif')

        X_combined, y_combined = [], []

        for session_file in [session_0_file, session_1_file]:
            if not os.path.exists(session_file):
                print(f"Warning: Session file not found: {session_file}")
                continue

            session = mne.read_epochs(session_file, preload=True)
            X, y = eeg_to_tensor(session, self.label_mapping)
            X_combined.extend(X)
            y_combined.extend(y)

        X_combined = torch.stack(X_combined)
        y_combined = torch.tensor(y_combined)

        return X_combined, y_combined

    def run(self, subject_names=None):
        """
        Runs the cross-subject evaluation: training on all subjects except one and testing on the excluded subject.

        Args:
            subject_names: List of subject names to evaluate.

        Returns:
            Dictionary of results.
        """
        
        self.model.to(self.device)
        
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []

        for excluded_subject in subject_names:
            print(f"Evaluating on excluded subject: {excluded_subject}")

            # Prepare test data
            X_test, y_test = self.load_subject_data(excluded_subject)
            
            # Train on other subjects
            for train_subject in subject_names:
                if train_subject == excluded_subject:
                    continue

                print(f"Training on subject: {train_subject}")
                X_train, y_train = self.load_subject_data(train_subject)

                # Split training data for validation
                X_train, X_valid, y_train, y_valid = train_test_split(
                    X_train, y_train, test_size=self.valid_size, random_state=self.random_state
                )

                train_loader, valid_loader = prepare_dataloaders(
                    X_train, y_train, X_valid, y_valid, self.batch_size
                )

                # Train the model
                trainer = EEGModelTrainer(
                    model=self.model,
                    criterion=torch.nn.CrossEntropyLoss(),
                    optimizer=torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE),
                    device=self.device
                )
                trainer.train(train_loader, valid_loader, epochs=self.epochs)

            torch.cuda.empty_cache()
            
            # Evaluate the model on the test set
            accuracy_test, y_true_test, y_pred_test = evaluate_test_set(self.model, X_test, y_test, self.device)
            all_results[excluded_subject] = {'accuracy_test': accuracy_test}

            accuracies.append(accuracy_test)
            if self.verbose:
                print(f"Test Accuracy for subject '{excluded_subject}': {accuracy_test:.2f}")

            # Plot and save confusion matrix
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_true_test, y_pred_test)
            
            # Save results
            save_results(self.results_path, self.model_name, excluded_subject, accuracy_test, self.model.state_dict(), self.epochs, config.LEARNING_RATE, self.batch_size)

        if accuracies:
            average_accuracy = sum(accuracies) / len(accuracies)
            print(f"\nAverage accuracy across all cross-subject evaluations: {average_accuracy:.2f}")

        return all_results

    def _get_available_subjects(self):
        """
        Helper function to retrieve available subject folders.

        Returns:
            List of subject folder names.
        """
        return [name for name in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, name))]
