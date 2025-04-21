import os
import torch
import copy
from tqdm import tqdm
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score
from pipeline.train import EEGModelTrainer
from pipeline.train_ml import train_ml_model
import config
from utils.plot_utils import plot_training_curves_by_fold, plot_and_save_confusion_matrix
from utils.save_utils import save_results, save_results_ml
from utils.data_utils import load_subject_data, prepare_dataloader, evaluate_test_set, \
    transform_set, fit_scaler
from utils.train_utils import EarlyStopping
from braindecode.augmentation import Compose
from braindecode.augmentation import FTSurrogate, FrequencyShift, SmoothTimeMask, ChannelsDropout
import torch.optim.lr_scheduler as lr_scheduler


class WithinSession:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True,
                 is_ml_model=False):
        """
        WithinSession evaluation mode using hyperparameters from config.py.

        Args:
            model: The classification model (deep or non-deep).
            data_path: Path to the directory containing EEG data.
            results_path: Path to the directory where results will be saved.
            verbose: If True, print results for each participant.
            is_ml_model: If True, indicates the use of a scikit-learn model instead of Pytorch
        """
        self.model = model
        self.model_name = model_name
        self.data_path = data_path
        self.results_path = results_path
        self.verbose = verbose
        self.is_ml_model = is_ml_model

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

        # ✅ Save initial state of model
        if not self.is_ml_model:
            self.initial_state = copy.deepcopy(self.model.state_dict())

        # Create results folder if it does not exist
        os.makedirs(self.results_path, exist_ok=True)

    def run(self, subject_names=None, n_splits=3, test_size=0.15):
        """
        Runs within-session evaluation for each subject using cross-validation (if applicable).

        Args:
            subject_names: List of subject names to evaluate. If None, all subjects are used.
            n_splits: Number of folds for cross-validation (for ML models).
            test_size: Percentage of data reserved for testing.

        Returns:
            all_results: Dictionary of validation and test accuracy for each subject.
        """
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        all_results = {}
        accuracies = []
        test_accuracies = []
        with tqdm(total=len(subject_names), desc="Processing Subjects", unit="subject") as pbar:
            for subject_name in subject_names:
                session_folder = os.path.join(self.data_path, subject_name)
                if not os.path.exists(session_folder):
                    print(f"The folder {session_folder} does not exist. Skipped.")
                    continue

                # Load session files
                X, y = load_subject_data(subject_name, self.data_path, self.label_mapping)

                # Split into training/validation and test set
                X_train_valid, X_test, y_train_valid, y_test = train_test_split(
                    X, y, test_size=test_size, stratify=y, random_state=self.random_state
                )

                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                fold_accuracies = []
                best_accuracy = -float("inf")
                best_model_state = None

                for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train_valid, y_train_valid)):

                    if self.is_ml_model:

                        model_fold = copy.deepcopy(self.model)
                        print(f"\n🔍 Running fold {fold + 1}/{n_splits} for subject {subject_name}")

                        X_train, X_valid = X_train_valid[train_idx], X_train_valid[valid_idx]
                        y_train, y_valid = y_train_valid[train_idx], y_train_valid[valid_idx]

                        requires_covariance = hasattr(model_fold, 'transform') or any(
                            key in str(model_fold).lower() for key in ["mdm", "tslr", "csp"]
                        )
                        flatten = not requires_covariance

                        X_train, scaler, shape_info = fit_scaler(X_train, is_ml_model=flatten)
                        X_valid = transform_set(X_valid, scaler, is_ml_model=flatten, shape_info=shape_info)

                        result = train_ml_model(model_fold, X_train, y_train, X_valid, y_valid)
                        fold_accuracies.append(result["valid_accuracy"])

                        print(f"✅ Fold {fold + 1}/{n_splits} Validation Accuracy: {result['valid_accuracy']:.5f}")

                        if result["valid_accuracy"] > best_accuracy:
                            best_accuracy = result["valid_accuracy"]
                            best_model = result["trained_model"]

                    else:
                        self.model.load_state_dict(self.initial_state)
                        self.model.to(self.device)

                        print(f"\n🔍 Running fold {fold + 1}/{n_splits} for subject {subject_name}")

                        X_train, X_valid = X_train_valid[train_idx], X_train_valid[valid_idx]
                        scaler, shape_info = fit_scaler(X_train, is_ml_model=self.is_ml_model)
                        X_train = transform_set(X_train, scaler, is_ml_model=self.is_ml_model, shape_info=shape_info)
                        X_valid = transform_set(X_valid, scaler, is_ml_model=self.is_ml_model, shape_info=shape_info)

                        y_train, y_valid = y_train_valid[train_idx], y_train_valid[valid_idx]

                        sfreq = 256
                        mask_duration_s = 0.5

                        data_augmentation = Compose([
                            FTSurrogate(probability=0.5, phase_noise_magnitude=0.5, random_state=0),
                            FrequencyShift(probability=0.5, sfreq=sfreq, max_delta_freq=1.0, random_state=1),
                            SmoothTimeMask(probability=0.5, mask_len_samples=int(sfreq * mask_duration_s),
                                           random_state=2),
                            ChannelsDropout(probability=0.5, p_drop=0.2, random_state=3),
                        ])

                        train_loader = prepare_dataloader(X_train, y_train, self.batch_size, shuffle=True,
                                                          model_type=self.model_name,
                                                          data_augmentation=data_augmentation)

                        valid_loader = prepare_dataloader(X_valid, y_valid, self.batch_size, shuffle=False,
                                                          model_type=self.model_name)

                        early_stopping = EarlyStopping(patience=config.PATIENCE, min_delta=0.0005)
                        optimizer = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
                        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10,
                                                                   verbose=True)

                        trainer = EEGModelTrainer(
                            model=self.model,
                            criterion=torch.nn.CrossEntropyLoss(),
                            optimizer=optimizer,
                            device=self.device,
                            early_stopping=early_stopping,
                            scheduler=scheduler,
                            model_type=self.model_name
                        )

                        trained_model, train_losses, valid_losses = trainer.train(train_loader, valid_loader,
                                                                                  epochs=self.epochs)
                        # Pass valid loader instead of X_valid, y_valid
                        accuracy_valid, _, _ = evaluate_test_set(trained_model, valid_loader, self.device,
                                                                 model_type=self.model_name)
                        fold_accuracies.append(accuracy_valid)

                        if accuracy_valid > best_accuracy:
                            best_accuracy = accuracy_valid
                            best_model = trained_model
                            best_model_state = trained_model.state_dict()

                        print(f"✅ Fold {fold + 1}/{n_splits} Validation Accuracy: {accuracy_valid:.5f}")
                        plot_training_curves_by_fold(self.results_path, self.model_name, 'within_session',
                                                     subject_name, fold,
                                                     train_losses, valid_losses)

                avg_accuracy = sum(fold_accuracies) / len(fold_accuracies)
                accuracies.append(avg_accuracy)
                print(f"\n🎯 Average validation accuracy for {subject_name}: {avg_accuracy:.5f}")

                if self.is_ml_model:

                    requires_covariance = hasattr(best_model, 'transform') or any(
                        key in str(best_model).lower() for key in ["mdm", "tslr", "csp"]
                    )
                    flatten = not requires_covariance

                    # Transformation test
                    X_test = transform_set(X_test, scaler, is_ml_model=flatten, shape_info=shape_info)

                    if flatten:
                        X_test = X_test.cpu().numpy().reshape(X_test.shape[0], -1)
                    else:
                        X_test = X_test.cpu().numpy()

                    y_true_test = y_test.cpu().numpy().reshape(-1) if isinstance(y_test,
                                                                                 torch.Tensor) else y_test.reshape(-1)
                    y_pred_test = best_model.predict(X_test).reshape(-1)
                    test_accuracy = accuracy_score(y_true_test, y_pred_test)

                    save_results_ml(self.results_path, self.model_name, subject_name, test_accuracy, best_model,
                                    avg_accuracy)
                else:
                    X_test = transform_set(X_test, scaler, is_ml_model=self.is_ml_model, shape_info=shape_info)

                    test_loader = prepare_dataloader(X_test, y_test, self.batch_size, shuffle=False,
                                                     model_type=self.model_name)
                    test_accuracy, y_true_test, y_pred_test = evaluate_test_set(best_model, test_loader, self.device,
                                                                                model_type=self.model_name)
                    save_results(self.results_path, self.model_name, 'within_session', subject_name,
                                 test_accuracy,
                                 best_model_state,
                                 self.epochs, config.LEARNING_RATE, self.batch_size, avg_accuracy)

                test_accuracies.append(test_accuracy)

                all_results[subject_name] = {
                    'average_validation_accuracy': avg_accuracy,
                    'test_accuracy': test_accuracy
                }

                print(f"🚀 Test Accuracy for {subject_name}: {test_accuracy:.5f}")

                plot_and_save_confusion_matrix(self.results_path, self.model_name, 'within_session', subject_name,
                                               y_true_test,
                                               y_pred_test)

                pbar.update(1)

        if accuracies:
            overall_avg_accuracy = sum(accuracies) / len(accuracies)
            overall_test_accuracy = sum(test_accuracies) / len(test_accuracies)
            print(f"\n🔥 Overall average validation accuracy: {overall_avg_accuracy:.5f}")
            print(f"🎯 Final test set accuracy across all subjects: {overall_test_accuracy:.5f}")

        return all_results

    def _get_available_subjects(self):

        return [
            name for name in os.listdir(self.data_path)
            if os.path.isdir(os.path.join(self.data_path, name)) and not name.startswith('__')
        ]
