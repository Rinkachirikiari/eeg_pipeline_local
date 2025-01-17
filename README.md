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
    ├── dataset_1/
    │   ├── session_0_epo.fif
    │   └── session_1_epo.fif
    └── dataset_2/
    ```

## Usage

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Pipeline

TODO


## References
 1. Apicella A, & al., "Machine Learning Strategies to Improve Generalization in EEG-based Emotion Assessment: a Systematic Review",  Apicella
