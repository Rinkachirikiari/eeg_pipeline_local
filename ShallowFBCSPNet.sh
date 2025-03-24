#!/bin/bash

#SBATCH --time=3-00:00:00
#SBATCH --mem=128G
#SBATCH --account=rrg-csubakan
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --job-name=shallow      
#SBATCH --output=%x_.out       
#SBATCH --error=%x_.err        

module load StdEnv/2020 gcc/9.3.0 hdf5/1.12.1 python/3.10

source moabb-1.0.0/ENV_2020/bin/activate

START_TIME=$(date +%s)

#1-00:00:00

# Define variables (you can customize these)
EVALUATION_TYPE="cross_subject"  # Options: cross_subject or within_session
MODEL_TYPE="shallow"             # Options: shallow, deep4, eegnet, conformer
SUBJECTS=""  # List of subjects (#--subjects $SUBJECTS \)
DATA_PATH="./eeg_pipeline_local/data"
RESULTS_PATH="./eeg_pipeline_local/results"
VERBOSE="--verbose"              # Add "--verbose" if you want detailed output

# Execute the main.py script
python eeg_pipeline_local/main.py \
    --evaluation $EVALUATION_TYPE \
    --model $MODEL_TYPE \
    --data_path $DATA_PATH \
    --results_path $RESULTS_PATH \
    $VERBOSE

END_TIME=$(date +%s)

DURATION=$((END_TIME - START_TIME))
echo "Temps d'exécution : $(($DURATION / 60)) minutes et $(($DURATION % 60)) secondes"
