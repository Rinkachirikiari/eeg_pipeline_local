import os
import torch
from sklearn.model_selection import train_test_split
from pipeline.train import EEGModelTrainer
import config
from utils.plot_utils import plot_training_curves, plot_and_save_confusion_matrix
from utils.save_utils import save_results
from utils.data_utils import load_subject_data, prepare_dataloaders, evaluate_test_set
from utils.train_utils import EarlyStopping
import torch.optim.lr_scheduler as lr_scheduler

class WithinSession:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True):
        """
        WithinSession evaluation mode using hyperparameters from config.py.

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
   

    def run(self, subject_names=None):
                
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []

        for subject_name in subject_names:
            session_folder = os.path.join(self.data_path, subject_name)
            if not os.path.exists(session_folder):
                print(f"The folder {session_folder} does not exist. Skipped.")
                continue

            # Load session files
            X, y = load_subject_data(subject_name, self.data_path, self.label_mapping)

            # Split training and validation sets
            X_train_valid, X_test, y_train_valid, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state  # 15% for test
            )
            X_train, X_valid, y_train, y_valid = train_test_split(
                X_train_valid, y_train_valid, test_size=self.valid_size, random_state=self.random_state  # 15% for validation (out of 80%)
            )

            # Prepare DataLoaders
            train_loader, valid_loader = prepare_dataloaders(X_train, y_train, X_valid, y_valid, self.batch_size)
            
            early_stopping = EarlyStopping(patience=config.PATIENCE, min_delta=0.0005)
            
            optimizer = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)

            scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

            # Train the model
            trainer = EEGModelTrainer(
                model=self.model,
                criterion=torch.nn.CrossEntropyLoss(),
                optimizer=optimizer,
                device=self.device,
                early_stopping=early_stopping,
                scheduler=scheduler
            )
            trained_model, train_losses, valid_losses = trainer.train(train_loader, valid_loader, epochs=self.epochs)

            # Evaluate the model on the test set
            accuracy_test, y_true_test, y_pred_test = evaluate_test_set(trained_model, X_test, y_test, self.device)
            all_results[subject_name] = {'accuracy_test': accuracy_test}

            accuracies.append(accuracy_test)
            print(f"Test Accuracy for session '{subject_name}': {accuracy_test:.2f}")

            # Save results and plot loss curves
            save_results(self.results_path, self.model_name, subject_name, accuracy_test, trained_model.state_dict(), self.epochs, config.LEARNING_RATE, self.batch_size)
            plot_training_curves(self.results_path, self.model_name, subject_name, train_losses, valid_losses)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, subject_name, y_true_test, y_pred_test)


        if accuracies:
            average_accuracy = sum(accuracies) / len(accuracies)
            print(f"\nAverage accuracy across all evaluated sessions: {average_accuracy:.2f}")

        return all_results
    
    def _get_available_subjects(self):
        """
        Helper function to retrieve available subject folders.

        Returns:
            List of subject folder names.
        """
        return [name for name in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, name))]


