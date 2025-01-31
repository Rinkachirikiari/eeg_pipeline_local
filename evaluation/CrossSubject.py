import os
import torch
from sklearn.model_selection import train_test_split
from pipeline.train import EEGModelTrainer
from pipeline.train import EEGModelLightning
import mne
import config
import glob
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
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
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []
        
        checkpoint_path = os.path.join(self.results_path, self.model_name, "cross_subject_checkpoint.pth")

        # Check if a checkpoint exists
        last_completed_subject = None
        if os.path.exists(checkpoint_path):
            print(f"Resuming training from checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            last_completed_subject = checkpoint["last_completed_subject"]

        for excluded_subject in subject_names:
            # Skip subjects already completed
            if last_completed_subject and subject_names.index(excluded_subject) <= subject_names.index(last_completed_subject):
                print(f"Skipping {excluded_subject}, already completed.")
                continue

            print(f"Evaluating on excluded subject: {excluded_subject}")

            # Prepare test data
            X_test, y_test = self.load_subject_data(excluded_subject)

            # Initialize a fresh instance of the model
            model = EEGModelLightning(self.model, learning_rate=config.LEARNING_RATE)
            model.to(self.device)
            
            # Define a checkpoint directory for this subject
            checkpoint_dir = os.path.join(self.results_path, self.model_name, "checkpoints")
            os.makedirs(checkpoint_dir, exist_ok=True)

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

                # Define Callbacks
                checkpoint_callback = ModelCheckpoint(
                    monitor="val_loss",
                    dirpath=checkpoint_dir,
                    filename=f"cross_subject-{excluded_subject}",
                    save_top_k=1,
                    mode="min",
                    save_last=True
                )

                early_stop_callback = pl.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=config.PATIENCE,
                    mode="min",
                    strict=False
                )

                # Find the last checkpoint for this excluded subject
                latest_ckpt = None
                ckpt_files = glob.glob(os.path.join(checkpoint_dir, f"cross_subject-{excluded_subject}.ckpt"))
                if ckpt_files:
                    latest_ckpt = sorted(ckpt_files, key=os.path.getctime)[-1]  # Get most recent checkpoint
                    print(f"Resuming training from checkpoint: {latest_ckpt}")

                # Train the model
                trainer = pl.Trainer(
                    max_epochs=self.epochs,
                    callbacks=[checkpoint_callback, early_stop_callback],
                    default_root_dir=self.results_path,
                    accelerator="gpu" if torch.cuda.is_available() else "cpu"
                )

                trainer.fit(model, train_loader, valid_loader, ckpt_path=latest_ckpt if latest_ckpt else None)

            torch.cuda.empty_cache()


            # Evaluate the model on the test set
            model.to(self.device)

            accuracy_test, y_true_test, y_pred_test = evaluate_test_set(model, X_test, y_test, self.device)
            all_results[excluded_subject] = {'accuracy_test': accuracy_test}

            accuracies.append(accuracy_test)
            if self.verbose:
                print(f"Test Accuracy for subject '{excluded_subject}': {accuracy_test:.2f}")

            # Save results
            save_results(self.results_path, self.model_name, excluded_subject, accuracy_test, model.state_dict(), self.epochs, config.LEARNING_RATE, self.batch_size)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_true_test, y_pred_test)

            # Save checkpoint after completing training for the subject
            torch.save({
                'last_completed_subject': excluded_subject,
                'model_state_dict': self.model.state_dict()
            }, checkpoint_path)
            print(f"Checkpoint saved at: {checkpoint_path}")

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
