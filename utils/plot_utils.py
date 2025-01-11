import matplotlib.pyplot as plt
import os 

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