
# Chemins des datasets
PATH_MCGILL = r"C:/Users/MAREZ10/OneDrive - Université Laval/Bureau/2021_embcp_mcgill"
PATH_LAVAL = r"C:/Users/MAREZ10/OneDrive - Université Laval/Bureau/2024_eegpainmarkers_laval_v2"

# Dictionnaires de tâches (définissent les événements)
TASK_DICT_MCGILL = {"auditoryrate": [1, "audio"],
         "auditory": [1, "audio"],
         "thermalrate": [2, "pain"],
         "thermal": [2, "pain"],}

TASK_DICT_LAVAL = {
         "audioactive": [1, "audio"],
         "audiopassive": [1, "audio"],
         "thermalactive": [2, "pain"],
         "thermalpassive": [2, "pain"],
     }

EVENTS = {"audio": 1, "pain": 2}

# Hyperparamètres d'entraînement
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 32
DEVICE = 'cuda'
TRAIN_SIZE = 0.7
VALID_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_STATE = 42


# Options de prétraitement
EPOCHS_LENGTH = 4  # Longueur des fenêtres d'époques en secondes
AVERAGE_REREF = True  # Appliquer la référence moyenne
KEEP_EEG_ONLY = True  # Garder uniquement les canaux EEG
NOTCH_FILTER = False  # Ne pas appliquer le filtre notch
