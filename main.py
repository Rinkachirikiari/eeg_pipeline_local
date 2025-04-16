import argparse
from evaluation.CrossSubject import CrossSubject
from evaluation.WithinSession import WithinSession
from models.BrainDecodeModels import create_braindecode_model
from models.EEGDeformer import Deformer
from models.MLModels import create_ml_model
import numpy as np
import config

import mne
import warnings
mne.set_log_level('WARNING')
# Suppress specific warnings from MNE, Braindecode, and MOABB
warnings.simplefilter(action='ignore', category=FutureWarning)  # Ignore FutureWarnings
warnings.simplefilter(action='ignore', category=UserWarning)  # Ignore UserWarnings
warnings.simplefilter(action='ignore', category=DeprecationWarning)  # Ignore DeprecationWarnings


def run_from_ide(evaluation='cross_subject', model='shallow', subjects=None,
                 data_path='./data', results_path='./results', verbose=False):
    """
    Run the main functionality directly from IDE with specified arguments.

    Args:
        evaluation (str): Type of evaluation ('cross_subject' or 'within_session')
        model (str): Model type ('shallow', 'deep', 'eegnet', 'conformer', 'GGN')
        subjects (list, optional): List of subject names to include
        data_path (str): Path to the EEG data directory
        results_path (str): Path to save evaluation results
        verbose (bool): Enable verbose output
    """
    # Create the selected BrainDecode model
    if model.args == 'deformer' :
        model = Deformer(num_chan=config.N_CHANNELS, num_classes=config.N_CLASSES, num_time=config.INPUT_WINDOW_SAMPLES, temporal_kernel=int(np.round(0.1 * config.RESAMPLING)))
    else :
        model_instance = create_braindecode_model(
            model_type=model.args,
            n_classes=config.N_CLASSES,
            n_channels=config.N_CHANNELS,
            input_window_samples=config.INPUT_WINDOW_SAMPLES,
            device=config.DEVICE
        )

    # Instantiate the appropriate evaluation class
    if evaluation == 'cross_subject':
        evaluator = CrossSubject(
            model=model_instance,
            model_name=model,
            data_path=data_path,
            results_path=results_path,
            verbose=verbose
        )
    elif evaluation == 'within_session':
        evaluator = WithinSession(
            model=model_instance,
            model_name=model,
            data_path=data_path,
            results_path=results_path,
            verbose=verbose
        )
    else:
        raise ValueError("Invalid evaluation type provided.")

    # Run the evaluation
    print(f"Running {evaluation} evaluation using the {model} model...")
    results = evaluator.run(subjects)

    # Print the results
    print("\nEvaluation Results:")
    for subject, result in results.items():
        print(f"Subject: {subject}, Test Accuracy: {result['test_accuracy']:.2f}")

    return results

def main():
    # Argument parser to handle input arguments from the bash script
    parser = argparse.ArgumentParser(description="Run EEG evaluations.")
    parser.add_argument('--evaluation', type=str, required=True, choices=['cross_subject', 'within_session'],
                        help="Type of evaluation to run: 'cross_subject' or 'within_session'.")
    parser.add_argument('--model', type=str, required=True, choices=['shallow', 'deep', 'eegnet', 'conformer', 'deformer', 'GGN']+ config.ML_MODELS,
                        help="Model type: 'shallow', 'deep', 'eegnet' or 'conformer'.")
    parser.add_argument('--subjects', nargs='+', required=False, default=None,
                        help="List of subject names to include in the evaluation (optional).")
    parser.add_argument('--data_path', type=str, default='./data',
                        help="Path to the EEG data directory.")
    parser.add_argument('--results_path', type=str, default='./results',
                        help="Path to save evaluation results.")
    parser.add_argument('--verbose', action='store_true', help="Enable verbose output.")

    args = parser.parse_args()
    is_ml_model = args.model in config.ML_MODELS 
    print(f"🧠 ML model? {is_ml_model}")
    print(f"📦 args.model = {args.model}")
    print(f"📦 config.ML_MODELS = {config.ML_MODELS}")

    # Create the selected BrainDecode model
    if is_ml_model:
        model = create_ml_model(args.model)
    elif args.model == 'deformer' :
        model = Deformer(num_chan=config.N_CHANNELS, num_classes=config.N_CLASSES, num_time=config.INPUT_WINDOW_SAMPLES, temporal_kernel=int(np.round(0.1 * config.RESAMPLING)))
    else :
        model = create_braindecode_model(
            model_type=args.model,
            n_classes=config.N_CLASSES,
            n_channels=config.N_CHANNELS,
            input_window_samples=config.INPUT_WINDOW_SAMPLES,
            device=config.DEVICE
        )
    print(args.model)

    # Instantiate the appropriate evaluation class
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

    # Run the evaluation
    print(f"Running {args.evaluation} evaluation using the {args.model} model...")
    results = evaluator.run(args.subjects)

    # Print the results
    print("\nEvaluation Results:")
    for subject, result in results.items():
        print(f"Subject: {subject}, Test Accuracy: {result['test_accuracy']:.2f}")


if __name__ == '__main__':
    main()
    #run_from_ide(evaluation='cross_subject',model='GGN',verbose=True)