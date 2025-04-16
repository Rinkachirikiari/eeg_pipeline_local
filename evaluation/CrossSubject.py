import os
import sys
import torch
import numpy as np
import glob
import re

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pipeline.EEGLightningModel import EEGLightningModel
from pipeline.train_ml import train_ml_model
import config
from utils.plot_utils import plot_and_save_confusion_matrix, plot_training_loss
from utils.save_utils import save_results, save_results_ml
from utils.data_utils import load_subject_data, prepare_dataloader, evaluate_test_set, transform_set, fit_scaler_and_transform_train
from utils.train_utils import LossLoggerCallback


class CrossSubject:
    def __init__(self, model, model_name, data_path='./data', results_path='./results', verbose=True,
                 is_ml_model=False):
        self.model = model
        self.model_name = model_name
        self.data_path = data_path
        self.results_path = results_path
        self.verbose = verbose
        self.is_ml_model = is_ml_model

        self.valid_size = config.CROSS_VALID_SIZE
        self.epochs = config.EPOCHS if not is_ml_model else None
        self.batch_size = config.BATCH_SIZE if not is_ml_model else None
        self.learning_rate = config.LEARNING_RATE if not is_ml_model else None
        self.device = 'cuda' if torch.cuda.is_available() and config.DEVICE == 'cuda' else 'cpu'

        self.label_mapping = {1: 0, 2: 1}

        os.makedirs(self.results_path, exist_ok=True)

    def run(self, subject_names=None, eval_fraction=(1/3)):
        """
        Exécute l'évaluation cross-subject où chaque sujet est exclu tour à tour pour être utilisé en test.

        Args:
            eval_fraction: float Fraction of the test data to use for evaluation. If `eval_fraction` is less than 1.0,
            the test data will be subsampled accordingly.
            subject_names: Liste des sujets à inclure dans l'expérience. Si None, tous les sujets disponibles sont utilisés.

        Returns:
            Dictionnaire contenant les résultats d'évaluation pour chaque sujet.
        """
        if subject_names is None:
            subject_names = self._get_available_subjects()
        elif isinstance(subject_names, str):
            subject_names = [subject_names]

        # Fractional selection of subjects
        if eval_fraction < 1.0:
            np.random.seed(config.RANDOM_STATE)
            np.random.shuffle(subject_names)
            n_eval = max(1, int(len(subject_names) * eval_fraction))
            print(f"Using only {n_eval}/{len(subject_names)} subjects for evaluation (eval_fraction: {eval_fraction})")
            subject_names = subject_names[:n_eval]

        all_results = {}
        accuracies = []

        total_subject = len(subject_names)

        for i, excluded_subject in enumerate(subject_names, start=1):

            result_file = os.path.join(self.results_path, self.model_name, excluded_subject,
                                       f"{excluded_subject}_results.json")
            if os.path.exists(result_file):
                print(f"✅ Résultats déjà existants pour {excluded_subject}, passage au suivant.")
                continue

            print(f"\n{'_' * 60}")
            print(f"🚀 [{i}/{total_subject}] Exclusion du sujet : {excluded_subject}")
            print(f"{'_' * 60}")
            sys.stdout.flush()

            X_test, y_test = load_subject_data(excluded_subject, self.data_path, self.label_mapping)

            model = self._initialize_model()

            checkpoint_dir = os.path.join(self.results_path, self.model_name, "checkpoints")
            latest_ckpt = self._get_latest_checkpoint(checkpoint_dir,
                                                      excluded_subject) if not self.is_ml_model else None

            if latest_ckpt and not self.is_ml_model:
                print(f"\n🔄 Reprise de l'entraînement depuis le checkpoint : {latest_ckpt}")
                sys.stdout.flush()

            train_subjects = [subject for subject in self._get_available_subjects() if subject != excluded_subject]
            self._train_on_other_subjects(train_subjects, excluded_subject, model, checkpoint_dir,
                                                     latest_ckpt, X_test, y_test, all_results, accuracies)

            del model, X_test, y_test
            torch.cuda.empty_cache()

        if accuracies:
            avg_accuracy = sum(accuracies) / len(accuracies)
            print(f"\n{'=' * 60}")
            print(f"📊 Précision moyenne sur tous les sujets: {avg_accuracy:.5f}")
            print(f"{'=' * 60}")
            sys.stdout.flush()

        return all_results

    def _train_on_other_subjects(self, subject_names, excluded_subject, model, checkpoint_dir, latest_ckpt, X_test,
                                 y_test, all_results, accuracies):
        train_losses = []
        val_losses = []
        start_epoch = 0
        subject_results_dir = os.path.join(self.results_path, self.model_name, excluded_subject)
        os.makedirs(subject_results_dir, exist_ok=True)

        if latest_ckpt:
            try:
                # 🔍 Extraction propre du numéro d'époque avec regex
                match = re.search(r"epoch=(\d+)", latest_ckpt)
                if match:
                    start_epoch = int(match.group(1)) + 1
                else:
                    raise ValueError  # Forcer l'erreur si le format ne correspond pas
                print(f"⏳ Reprise de l'entraînement à l'époque {start_epoch} pour {excluded_subject}")

            except ValueError:
                print("⚠️ Impossible d'extraire l'époque du checkpoint, reprise à 0.")

        train_subs, valid_subs = train_test_split(subject_names, test_size=self.valid_size,
                                                  random_state=config.RANDOM_STATE)

        print(f"👥 Sujets entraînement: {train_subs}")
        print(f"🧐 Sujets validation: {valid_subs}")
        sys.stdout.flush()

        X_train_all, y_train_all, X_valid_all, y_valid_all = [], [], [], []

        for train_subject in train_subs:
            X_sub, y_sub = load_subject_data(train_subject, self.data_path, self.label_mapping)
            X_train_all.append(X_sub)
            y_train_all.append(y_sub)

        for valid_subject in valid_subs:
            X_sub, y_sub = load_subject_data(valid_subject, self.data_path, self.label_mapping)
            X_valid_all.append(X_sub)
            y_valid_all.append(y_sub)

        X_train_all = torch.cat(X_train_all, dim=0)
        y_train_all = torch.cat(y_train_all, dim=0)
        X_valid_all = torch.cat(X_valid_all, dim=0)
        y_valid_all = torch.cat(y_valid_all, dim=0)

        if self.is_ml_model:
            print("🚀 Training ML model...")
            sys.stdout.flush()
            
            requires_covariance = hasattr(model, 'transform') or any(
            key in str(model).lower() for key in ["mdm", "tslr", "csp"]
            )
            flatten = not requires_covariance

            # Normalisation
            X_train_all, scaler, shape_info = fit_scaler_and_transform_train(X_train_all, is_ml_model=flatten)
            X_valid_all = transform_set(X_valid_all, scaler, is_ml_model=flatten, shape_info=shape_info)
            X_test = transform_set(X_test, scaler, is_ml_model=flatten, shape_info=shape_info)


            result = train_ml_model(model, X_train_all, y_train_all, X_valid_all, y_valid_all)

            accuracy_valid = result["valid_accuracy"]
            trained_model = result["trained_model"]


            if flatten:
                X_test_np = X_test.cpu().numpy().reshape(X_test.shape[0], -1)
            else:
                X_test_np = X_test.cpu().numpy().astype(np.float64)

            y_test_np = y_test.cpu().numpy().reshape(-1)
            y_pred_test = trained_model.predict(X_test_np).reshape(-1)
            test_accuracy = accuracy_score(y_test_np, y_pred_test)

            save_results_ml(self.results_path, self.model_name, excluded_subject, test_accuracy, model, accuracy_valid)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_test, y_pred_test)


        else:
            print("🚀 Training Deep Learning model...")
            
            X_train_all, scaler, shape_info = fit_scaler_and_transform_train(X_train_all, is_ml_model=False)

            X_valid_all = transform_set(X_valid_all, scaler, is_ml_model=False, shape_info=shape_info)
            X_test = transform_set(X_test, scaler, is_ml_model=False, shape_info=shape_info)
            
            train_loader = prepare_dataloader(X_train_all, y_train_all, self.batch_size, shuffle=True,
                                              model_type=self.model_name, device=self.device)
            valid_loader = prepare_dataloader(X_valid_all, y_valid_all, self.batch_size, shuffle=False,
                                              model_type=self.model_name, device=self.device)

            checkpoint_callback = ModelCheckpoint(
                monitor=None,
                dirpath=checkpoint_dir,
                filename=f"cross_subject-{excluded_subject}-{{epoch:02d}}-{{val_accuracy:.5f}}",
                save_top_k=1,
                save_last=True
            )

            early_stop_callback = EarlyStopping(
                monitor="val_loss",
                patience=config.PATIENCE,
                mode="min"
            )

            loss_logger = LossLoggerCallback(self.results_path, self.model_name, excluded_subject)
            trainer = pl.Trainer(
                max_epochs=self.epochs,
                callbacks=[checkpoint_callback, early_stop_callback, loss_logger],
                default_root_dir=self.results_path,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                logger=True,
                enable_progress_bar=False
            )

            trainer.fit(model, train_loader, valid_loader, ckpt_path=latest_ckpt if latest_ckpt else None)

            train_losses = loss_logger.train_losses
            val_losses = loss_logger.val_losses

            plot_training_loss(self.results_path, self.model_name, excluded_subject, train_losses, val_losses)

            test_loader = prepare_dataloader(X_test, y_test, self.batch_size, shuffle=True,
                                             model_type=self.model_name, device=self.device)

            test_accuracy, y_true_test, y_pred_test = evaluate_test_set(model, test_loader, self.device,
                                                                        model_type=self.model_name)
            save_results(self.results_path, self.model_name, excluded_subject, test_accuracy,
                         model.state_dict(), self.epochs, self.learning_rate, self.batch_size)
            plot_and_save_confusion_matrix(self.results_path, self.model_name, excluded_subject, y_true_test,
                                           y_pred_test)

        all_results[excluded_subject] = {'test_accuracy': test_accuracy}
        accuracies.append(test_accuracy)

        if self.verbose:
            print(f"\n{'_' * 60}")
            print(f"🎯 Précision test pour {excluded_subject}: {test_accuracy:.5f}")
            print(f"{'_' * 60}\n")

        del X_train_all, y_train_all, X_valid_all, y_valid_all
        torch.cuda.empty_cache()

    def _get_available_subjects(self):
        return [
            name for name in os.listdir(self.data_path)
            if os.path.isdir(os.path.join(self.data_path, name)) and not name.startswith('__')
        ]

    def _get_latest_checkpoint(self, checkpoint_dir, excluded_subject):
        """Récupère le dernier checkpoint sauvegardé pour un sujet donné."""
        ckpt_files = glob.glob(os.path.join(checkpoint_dir, f"cross_subject-{excluded_subject}-*.ckpt"))
        if ckpt_files:
            latest_ckpt = sorted(ckpt_files, key=os.path.getctime)[-1]
            print(f"✅ Checkpoint trouvé pour {excluded_subject}: {latest_ckpt}")
            return latest_ckpt
        else:
            print(f"⚠️ Aucun checkpoint trouvé pour {excluded_subject}. L'entraînement recommencera de zéro.")
            return None

    def _initialize_model(self):
        """Initialise un modèle neuf."""
        if self.is_ml_model:
            return self.model
        else:
            model = EEGLightningModel(
                self.model,
                learning_rate=config.LEARNING_RATE,
                model_type=self.model_name
            )
            return model
