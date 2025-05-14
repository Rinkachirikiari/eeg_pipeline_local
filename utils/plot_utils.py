import matplotlib.pyplot as plt
import os 
from sklearn.metrics import confusion_matrix
import numpy as np


def plot_training_curves_by_fold(results_path, model_name, session_name, k_fold, 
                                 train_losses, valid_losses, 
                                 train_accuracies=None, valid_accuracies=None):  # 🔥 NEW

    """
    Saves loss and accuracy curves for training and validation.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the model used.
        session_name: Name of the session.
        k_fold: Fold number.
        train_losses: List of training losses per epoch.
        valid_losses: List of validation losses per epoch.
        train_accuracies: List of training accuracies per epoch. (optional) 🔥 NEW
        valid_accuracies: List of validation accuracies per epoch. (optional) 🔥 NEW
    """
    # Create a folder for the model and session results
    session_folder = os.path.join(results_path, model_name, session_name)
    os.makedirs(session_folder, exist_ok=True)

    # 📈 Plot Loss curves
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(valid_losses, label='Validation Loss')
    plt.title(f'Loss Curves for {session_name} - Fold {k_fold}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(session_folder, f"{session_name}_{k_fold}_loss_curves.png"))
    plt.close()

    # 📈 Plot Accuracy curves if available 🔥 NEW
    if train_accuracies is not None and valid_accuracies is not None:
        plt.figure()
        plt.plot(train_accuracies, label='Train Accuracy')
        plt.plot(valid_accuracies, label='Validation Accuracy')
        plt.title(f'Accuracy Curves for {session_name} - Fold {k_fold}')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(session_folder, f"{session_name}_{k_fold}_accuracy_curves.png"))
        plt.close()




def plot_and_save_confusion_matrix(results_path, model_name, subject_name, y_true, y_pred):
    """
    Plots and saves the confusion matrix using only Matplotlib.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the model used.
        subject_name: Name of the subject for saving the plot.
        y_true: True labels.
        y_pred: Predicted labels.
    """
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)

    # Create a folder for the model and session results
    session_folder = os.path.join(results_path, model_name, subject_name)
    os.makedirs(session_folder, exist_ok=True)

    # Create the figure
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='coolwarm')  

    # Add a color bar
    plt.colorbar()

    # Add labels
    classes = ['Audio', 'Thermal']  
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=12)
    plt.yticks(tick_marks, classes, fontsize=12)

    # Add annotations (values in cells)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="black", fontsize=14)

    # Add titles and axes
    plt.title(f'Confusion Matrix for {subject_name}', fontsize=16)
    plt.xlabel('Predicted Labels', fontsize=14)
    plt.ylabel('True Labels', fontsize=14)

    # Adjust layout
    plt.tight_layout()

    # Save the figure
    plt.savefig(os.path.join(session_folder, f"{subject_name}_confusion_matrix.png"))
    plt.close()


import os
import numpy as np
import matplotlib.pyplot as plt

def plot_training_loss(results_path, model_name, subject_name, train_losses, val_losses):
    """
    Trace et sauvegarde l'évolution de la perte d'entraînement et de validation à travers les époques.

    Args:
        results_path (str): Dossier où stocker les résultats.
        model_name (str): Nom du modèle.
        subject_name (str): Sujet exclu en validation (cross-subject).
        train_losses (list): Liste des pertes d'entraînement par époque.
        val_losses (list): Liste des pertes de validation par époque.
    """

    if not train_losses or not val_losses:
        print("❌ Erreur: Impossible de tracer la courbe de loss car les listes de pertes sont vides.")
        return

    min_length = min(len(train_losses), len(val_losses))
    train_losses = train_losses[:min_length]
    val_losses = val_losses[:min_length]

    epochs = np.arange(1, min_length + 1)  

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label="Train Loss", linestyle="-", marker="o", markersize=5)
    plt.plot(epochs, val_losses, label="Validation Loss", linestyle="-.", marker="s", markersize=5)

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title(f"Training and Validation Loss for {subject_name}")
    plt.legend()
    plt.grid(True)

    save_dir = os.path.join(results_path, model_name, subject_name)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "cross_subject_loss_curve.png")
    plt.savefig(save_path, dpi=300)  

    plt.close()  

