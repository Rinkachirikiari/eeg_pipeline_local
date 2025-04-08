# EEG Model Training and Benchmarking

This repository is a customized implementation inspired by MOABB (Mother of All BCI Benchmarks). It is designed to train and benchmark machine learning models on EEG datasets. The primary goal is to evaluate model performance and generalizability across multiple EEG datasets and sessions.


## Key Features

- **Custom Dataset Integration**: Easily incorporate and process EEG datasets with a structured folder setup.
- **Flexible Pipeline**: Modular design for training and testing machine learning models.
- **Benchmarking**: Compare model performance using standardized metrics.
- **Multi-Session Support**: Handle EEG data from multiple sessions seamlessly.

## EEG Signal Acquisition

The 10–20 International Positioning System is a widely used method for placing electrodes on the scalp for EEG signal recording. This system ensures standardized electrode placement, maintaining proportionality with the scalp's size and shape and preserving the relationship between each location and the underlying brain areas. High-quality EEG signals require the use of high-performance electrodes that provide consistent electrical contact with the skin, characterized by low impedance [1].

## Repository Overview

- **`data/`**: Contains EEG datasets.
  - Example structure:
    ```
    ./data/
    ├── laval_XX/
    │   ├── session_0_epo.fif
    │   └── session_1_epo.fif
    └── mcgill_XX/
        ├── session_0_epo.fif
    │   └── session_1_epo.fif
    ```

## Usage

### Installation

1. Clone the repository:
   ```bash
   https://github.com/Rinkachirikiari/eeg_pipeline_local.git
   cd eeg_pipeline_local
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Pipeline
Model training and evaluation are executed via the main.py script, which supports both within-session and cross-subject evaluation schemes.
#🔧 Basic Usage
```bash
python main.py --evaluation EVAL_TYPE --model MODEL_NAME [--subjects subj1 subj2 ...] [--data_path ./data] [--results_path ./results] [--verbose]
```
Examples :
Run cross-subject evavualtion over all participants with Deep4Net
```bash
python main.py --evaluation cross_subject --model deep
```
Run within-session evaluation with TSLR, selecting specific participants
```bash
python main.py --evaluation within_session --model tslr --subjects laval_5 mcgill_3
```
#⚙️ Arguments

#📤 Output Structure

- After running an experiment, results are saved in the specified --results_path, with subdirectories for each model and participant. Outputs typically include:

- Accuracy and evaluation metrics per participant (JSON)

- Confusion matrix plots (PNG)

- Training curves (for deep learning models)

- Console summaries
```bash
results/
├── deep/
  ├── laval_XX
│   ├── laval_5_results.json
│   ├── confusion_matrix_laval_5.png
│   └── training_curve_laval_5.png
  ├── mcgill_XX
    └── ...

```

## References
 1. Apicella A, & al., "Machine Learning Strategies to Improve Generalization in EEG-based Emotion Assessment: a Systematic Review",  Apicella
