import matplotlib.pyplot as plt
import os 
from sklearn.metrics import confusion_matrix
import numpy as np



def plot_training_curves(results_path, session_name, train_losses, valid_losses):
        """
        Saves loss curves for training and validation.

        Args:
            session_name: Name of the session.
            train_losses: List of training losses per epoch.
            valid_losses: List of validation losses per epoch.
        """
        plt.figure()
        plt.plot(train_losses, label='Train Loss')
        plt.plot(valid_losses, label='Validation Loss')
        plt.title(f'Loss Curves for {session_name}')
        plt.legend()
        plt.savefig(os.path.join(results_path, session_name, f"{session_name}_loss_curves.png"))
        plt.close()
        


def plot_and_save_confusion_matrix(results_path, subject_name, y_true, y_pred):
    """
    Plots and saves the confusion matrix using only Matplotlib.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        subject_name: Name of the subject for saving the plot.
        results_path: Path to save the confusion matrix plot.
    """
    
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)

    # Créer la figure
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='coolwarm')  

    # Ajouter une barre de couleurs
    plt.colorbar()

    # Ajouter des labels
    classes = ['Audio', 'Thermal']  
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=12)
    plt.yticks(tick_marks, classes, fontsize=12)

    # Ajouter des annotations (valeurs dans les cellules)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="black", fontsize=14)

    # Ajouter des titres et des axes
    plt.title(f'Confusion Matrix for {subject_name}', fontsize=16)
    plt.xlabel('Predicted Labels', fontsize=14)
    plt.ylabel('True Labels', fontsize=14)

    # Ajuster les espacements
    plt.tight_layout()

    # Sauvegarder la figure
    
    plt.savefig(os.path.join(results_path, subject_name, f"{subject_name}_confusion_matrix.png"))
    plt.close()
