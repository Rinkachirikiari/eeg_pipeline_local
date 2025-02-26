import matplotlib.pyplot as plt
import os 
from sklearn.metrics import confusion_matrix
import numpy as np


def plot_training_curves_by_fold(results_path, model_name, session_name, k_fold, train_losses, valid_losses):
    """
    Saves loss curves for training and validation.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the model used.
        session_name: Name of the session.
        train_losses: List of training losses per epoch.
        valid_losses: List of validation losses per epoch.
    """
    # Create a folder for the model and session results
    session_folder = os.path.join(results_path, model_name, session_name)
    os.makedirs(session_folder, exist_ok=True)

    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(valid_losses, label='Validation Loss')
    plt.title(f'Loss Curves for {session_name}')
    plt.legend()
    plt.savefig(os.path.join(session_folder, f"{session_name}_{k_fold}_loss_curves.png"))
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


def plot_training_loss(results_path, model_name, subject_name, train_losses, val_losses):
        """
        Affiche la courbe de la loss d'entraînement et de validation moyenne sur tous les sujets.
        """
        train_losses = np.array(train_losses)  
        val_losses = np.array(val_losses)

        # Calcul de la moyenne

        plt.figure(figsize=(8, 6))
        plt.plot(train_losses, label="Train Loss", linestyle="-", marker="o")
        plt.plot(val_losses, label="Validation Loss", linestyle="-.", marker="s")
        plt.xlabel("Subjects")
        plt.ylabel("Loss")
        plt.title("Average Loss on Cross-Subject Evaluation")
        plt.legend()
        plt.grid(True)
        
        save_dir = os.path.join(results_path, model_name, subject_name)
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, "cross_subject_loss_curve.png")
        plt.savefig(save_path)
        plt.close()
