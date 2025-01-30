#!/bin/bash

#SBATCH --time=1:00:0
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --account=rrg-csubakan
#SBATCH --gres=gpu:4
#SBATCH --nodes=4


# Bash script to run EEG evaluations using main.py

# Define variables (you can customize these)
EVALUATION_TYPE="cross_subject"  # Options: cross_subject or within_session
MODEL_TYPE="shallow"             # Options: shallow, deep4, eegnet
SUBJECTS="laval_11 mcgill_3 laval_12"  # List of subjects (space-separated)
DATA_PATH="./data"
RESULTS_PATH="./results"
VERBOSE="--verbose"              # Add "--verbose" if you want detailed output

# Execute the main.py script
python main.py \
    --evaluation $EVALUATION_TYPE \
    --model $MODEL_TYPE \
    --subjects $SUBJECTS \
    --data_path $DATA_PATH \
    --results_path $RESULTS_PATH \
    $VERBOSE
