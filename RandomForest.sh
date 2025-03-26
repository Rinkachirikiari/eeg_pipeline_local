#!/bin/bash

#SBATCH --time=3-00:00:00           
#SBATCH --mem=128G                   
#SBATCH --account=def-mpcoll       
#SBATCH --gpus-per-node=1            
#SBATCH --cpus-per-task=4            
#SBATCH --nodes=1                    
#SBATCH --ntasks-per-node=1           
#SBATCH --job-name=random_forest          
#SBATCH --output=%x.out               
#SBATCH --error=%x.err                

module load StdEnv/2020 gcc/9.3.0 hdf5/1.12.1 python/3.10  # Chargement des modules nécessaires

source moabb-1.0.0/ENV_2020/bin/activate # Active ton environnement Python (vérifie le chemin)

START_TIME=$(date +%s)

# Paramètres d'exécution
EVALUATION_TYPE="cross_subject"  
MODEL_TYPE="random_forest"                 # Spécifier un modèle ML ici
DATA_PATH="./eeg_pipeline_local/data"
RESULTS_PATH="./eeg_pipeline_local/results"
VERBOSE="--verbose"              # Ajouter "--verbose" si nécessaire

# Lancement du script Python
python eeg_pipeline_local/main.py \
    --evaluation $EVALUATION_TYPE \
    --model $MODEL_TYPE \
    --data_path $DATA_PATH \
    --results_path $RESULTS_PATH \
    $VERBOSE

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo "Temps d'exécution : $(($DURATION / 60)) minutes et $(($DURATION % 60)) secondes"
