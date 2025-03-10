import argparse
from evaluation.CrossSubject import CrossSubject
from evaluation.WithinSession import WithinSession
from models.BrainDecodeModels import create_braindecode_model
from models.EEGDeformer import Deformer
import config
import mne
import warnings
import numpy as np 

def main():
    # Argument parser to handle input arguments from the bash script
    parser = argparse.ArgumentParser(description="Run EEG evaluations.")
    parser.add_argument('--evaluation', type=str, required=True, choices=['cross_subject', 'within_session'],
                        help="Type of evaluation to run: 'cross_subject' or 'within_session'.")
    parser.add_argument('--model', type=str, required=True, choices=['shallow', 'deep', 'eegnet', 'conformer','deformer'],
                        help="Model type: 'shallow', 'deep', 'eegnet' or 'conformer'.")
    parser.add_argument('--subjects', nargs='+', required=False, default=None,
                        help="List of subject names to include in the evaluation (optional).")
    parser.add_argument('--data_path', type=str, default='./data',
                        help="Path to the EEG data directory.")
    parser.add_argument('--results_path', type=str, default='./results',
                        help="Path to save evaluation results.")
    parser.add_argument('--verbose', action='store_true', help="Enable verbose output.")

    args = parser.parse_args()
    
    mne.set_log_level('WARNING')
    # Suppress specific warnings from MNE, Braindecode, and MOABB
    warnings.simplefilter(action='ignore', category=FutureWarning)  # Ignore FutureWarnings
    warnings.simplefilter(action='ignore', category=UserWarning)  # Ignore UserWarnings
    warnings.simplefilter(action='ignore', category=DeprecationWarning)  # Ignore DeprecationWarnings
    

    # Create the selected BrainDecode model or NOT
    
    if args.model == 'deformer':
        model = Deformer(num_chan=config.N_CHANNELS, 
                         num_classes=config.N_CLASSES, 
                         num_time=config.INPUT_WINDOW_SAMPLES, 
                         temporal_kernel=int(np.round(0.1 * config.RESAMPLING))
        )
    else :   
        model = create_braindecode_model(
            model_type=args.model,
            n_classes=config.N_CLASSES,
            n_channels=config.N_CHANNELS,
            input_window_samples=config.INPUT_WINDOW_SAMPLES,
            device=config.DEVICE
        )

    # Instantiate the appropriate evaluation class
    if args.evaluation == 'cross_subject':
        evaluator = CrossSubject(
            model=model,
            model_name=args.model,
            data_path=args.data_path,
            results_path=args.results_path,
            verbose=args.verbose
        )
    elif args.evaluation == 'within_session':
        evaluator = WithinSession(
            model=model,
            model_name=args.model,
            data_path=args.data_path,
            results_path=args.results_path,
            verbose=args.verbose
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
