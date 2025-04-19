import argparse
import warnings
import numpy as np
import mne
import torch

from evaluation.CrossSubject import CrossSubject
from evaluation.WithinSession import WithinSession
from models.BrainDecodeModels import create_braindecode_model
from models.EEGDeformer import Deformer
from models.MLModels import create_ml_model
from utils.stats_utils import set_global_seed, scan_all_models, plot_model_comparison_boxplot, boxplot_laval_mcgill_per_model
import config

import mne
import warnings
mne.set_log_level('WARNING')
# Suppress specific warnings from MNE, Braindecode, and MOABB
warnings.simplefilter(action='ignore', category=FutureWarning)  # Ignore FutureWarnings
warnings.simplefilter(action='ignore', category=UserWarning)  # Ignore UserWarnings
warnings.simplefilter(action='ignore', category=DeprecationWarning)  # Ignore DeprecationWarnings


def main():

    set_global_seed(config.RANDOM_STATE)

    # Argument parser to handle input arguments from the bash script
    parser = argparse.ArgumentParser(description="Run EEG evaluations.")
    parser.add_argument('--evaluation', type=str, required=True, choices=['cross_subject', 'within_session'],
                        help="Type of evaluation to run: 'cross_subject' or 'within_session'.")
    parser.add_argument('--model', type=str, required=True, choices=['shallow', 'deep', 'eegnet', 'conformer', 'deformer', 'GGN'] + config.ML_MODELS,
                        help="Model type: 'shallow', 'deep', 'eegnet', 'conformer', 'deformer', or a machine learning model.")
    parser.add_argument('--subjects', nargs='+', required=False, default=None,
                        help="List of subject names to include in the evaluation (optional).")
    parser.add_argument('--data_path', type=str, default='./data',
                        help="Path to the EEG data directory.")
    parser.add_argument('--results_path', type=str, default='./results',
                        help="Path to save evaluation results.")
    parser.add_argument('--verbose', action='store_true', help="Enable verbose output.")

    args = parser.parse_args()

    # Suppress unnecessary warnings
    mne.set_log_level('WARNING')
    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=UserWarning)
    warnings.simplefilter(action='ignore', category=DeprecationWarning)

    # Vérifier si le modèle est un modèle ML
    args = parser.parse_args()
    is_ml_model = args.model in config.ML_MODELS  

    # Initialisation du modèle
    if is_ml_model:
        model = create_ml_model(args.model)
    elif args.model == 'deformer':
        model = Deformer(num_chan=config.N_CHANNELS, 
                         num_classes=config.N_CLASSES, 
                         num_time=config.INPUT_WINDOW_SAMPLES, 
                         temporal_kernel=int(np.round(0.1 * config.RESAMPLING))
        )
    else:
        model = create_braindecode_model(
            model_type=args.model,
            n_classes=config.N_CLASSES,
            n_channels=config.N_CHANNELS,
            input_window_samples=config.INPUT_WINDOW_SAMPLES,
            device=config.DEVICE
        )
    print(args.model)

    # Sélection de l'évaluation
    if args.evaluation == 'cross_subject':
        evaluator = CrossSubject(
            model=model,
            model_name=args.model,
            data_path=args.data_path,
            results_path=args.results_path,
            verbose=args.verbose,
            is_ml_model=is_ml_model
        )
    elif args.evaluation == 'within_session':
        evaluator = WithinSession(
            model=model,
            model_name=args.model,
            data_path=args.data_path,
            results_path=args.results_path,
            verbose=args.verbose,
            is_ml_model=is_ml_model
        )
    else:
        raise ValueError("Invalid evaluation type provided.")

    # Exécution de l'évaluation
    print(f"Running {args.evaluation} evaluation using the {args.model} model...")
    results = evaluator.run(args.subjects)

    # Affichage des résultats
    print("\nEvaluation Results:")
    for subject, result in results.items():
        print(f"Subject: {subject}, Test Accuracy: {result['test_accuracy']:.2f}")



def run_from_ide(evaluation='cross_subject', model_type='shallow', subjects=None,
                 data_path='./data', results_path='./results', verbose=False):
    """
    Run the main functionality directly from the IDE with specified arguments.

    Args:
        evaluation (str): Type of evaluation ('cross_subject' or 'within_session')
        model_type (str): Model type ('shallow', 'deep', 'eegnet', 'conformer', 'GGN')
        subjects (list, optional): List of subject names to include
        data_path (str): Path to the EEG data directory
        results_path (str): Path to save evaluation results
        verbose (bool): Enable verbose output
    """
    is_ml_model = model_type in config.ML_MODELS

    # Initialisation du modèle
    if is_ml_model:
        model = create_ml_model(model_type)
    else:
        model = create_braindecode_model(
            model_type=model_type,
            n_classes=config.N_CLASSES,
            n_channels=config.N_CHANNELS,
            input_window_samples=config.INPUT_WINDOW_SAMPLES,
            device=config.DEVICE
        )

    # Sélection de l'évaluation
    if evaluation == 'cross_subject':
        evaluator = CrossSubject(
            model=model,
            model_name=model_type,
            data_path=data_path,
            results_path=results_path,
            verbose=verbose,
            is_ml_model=is_ml_model
        )
    elif evaluation == 'within_session':
        evaluator = WithinSession(
            model=model,
            model_name=model_type,
            data_path=data_path,
            results_path=results_path,
            verbose=verbose,
            is_ml_model=is_ml_model
        )
    else:
        raise ValueError("Invalid evaluation type provided.")

    # Exécution de l'évaluation
    print(f"Running {evaluation} evaluation using the {model} model...")
    results = evaluator.run(subjects)

    # Affichage des résultats
    print("\nEvaluation Results:")
    for subject, result in results.items():
        print(f"Subject: {subject}, Test Accuracy: {result['test_accuracy']:.2f}")


if __name__ == '__main__':
    # main()
    print('cuda' if torch.cuda.is_available() else 'cpu')
    run_from_ide(
        evaluation='cross_subject',
        model_type='GGN',
        verbose=True
    )



