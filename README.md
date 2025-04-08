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

## ▶️ Running the Pipeline

Model training and evaluation are executed via the `main.py` script, which supports both **within-session** and **cross-subject** evaluation schemes.

### 🔧 Basic Usage

```bash
python main.py --evaluation EVAL_TYPE --model MODEL_NAME --subjects laval_XX + mcgill_XX +.. --data_path "./data" --results_path "./results" --verbose
```
ℹ️ NB: To include all participants, simply omit the --subjects argument.
The script will automatically load and evaluate on all available participants in the dataset folder.

### 🧠 Examples

**Run cross-subject evaluation with Deep4Net on all participants:**

```bash
python main.py --evaluation cross_subject --model deep
```

**Run within-session evaluation with TSLR on specific participants:**

```bash
python main.py --evaluation within_session --model tslr --subjects laval_5 mcgill_3
```

### ⚙️ Arguments

| Argument         | Description                                                                 |
|------------------|-----------------------------------------------------------------------------|
| `--evaluation`   | Evaluation type: `cross_subject` or `within_session`                        |
| `--model`        | Model name: `csp`, `mdm`, `tslr`, `shallow`, `deep`, `eegnet`, `conformer`, `deformer`, `GGN` |
| `--subjects`     | *(Optional)* List of participants to include (e.g., `laval_5 mcgill_3`)     |
| `--data_path`    | Path to EEG dataset directory (default: `./data`)                           |
| `--results_path` | Path to store output files (default: `./results`)                           |
| `--verbose`      | Add this flag to enable detailed logs during execution                      |

### 📤 Output Structure

After running an experiment, results are saved in the `--results_path`, structured by model and participant. Files typically include:

- JSON logs with accuracy and metrics per participant
- Confusion matrix images (PNG)
- Training curves (for deep models)
- Trained model (.pth/.joblib)

Example:

```bash
results/
├── deep/
  └── laval_5/
│   ├── laval_5_results.json
│   ├── confusion_matrix_laval_5.png
│   ├── training_curve_laval_5.png
    └── laval_5_model.pth
├── mcgill_3/
│   └── ...
```

## References
 1. Apicella A, & al., "Machine Learning Strategies to Improve Generalization in EEG-based Emotion Assessment: a Systematic Review",  Apicella
