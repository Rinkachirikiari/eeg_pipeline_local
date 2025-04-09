import os
import torch
import json
import joblib

def save_results(results_path, model_name, session_name, accuracy_test, model_state_dict, epochs, learning_rate, batch_size, avg_validation_accuracy="None"):
    """
    Saves training results and the model for a session.

    Args:
        results_path: Path to the directory where results will be saved.
        model_name: Name of the model used.
        session_name: Name of the session.
        accuracy_test: Test accuracy.
        model_state_dict: Model's state dictionary to be saved.
        epochs: Number of training epochs.
        learning_rate: Learning rate used during training.
        batch_size: Batch size used during training.
    """
    # Create a folder for the model and session results
    session_folder = os.path.join(results_path, model_name, session_name)
    os.makedirs(session_folder, exist_ok=True)

    # Save model weights
    torch.save(model_state_dict, os.path.join(session_folder, f"{session_name}_model.pth"))

    # Save results as a JSON file
    results = {
        "model_name": model_name,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "avg_validation_accuracy": avg_validation_accuracy,
        "test_accuracy": accuracy_test
    }
    with open(os.path.join(session_folder, f"{session_name}_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results saved for {session_name} in {session_folder}")

def save_results_ml(results_path, model_name, session_name, accuracy_test, model, validation_accuracy):
    """
    Saves the test accuracy and the trained ML model.

    Args:
        results_path: Path where the results should be saved.
        model_name: Name of the model.
        session_name: Name of the session.
        accuracy_test: Test accuracy.
        model: Trained machine learning model.
        validation_accuracy: Best validation accuracy.
    """
    session_folder = os.path.join(results_path, model_name, session_name)
    os.makedirs(session_folder, exist_ok=True)

    # Save model using joblib
    model_filename = os.path.join(session_folder, f"{model_name}_best_model.joblib")
    joblib.dump(model, model_filename)
    
    # Save results as JSON
    results = {
        "model_name": model_name,
        "validation_accuracy": validation_accuracy,
        "test_accuracy": accuracy_test
    }
    results_filename = os.path.join(session_folder, f"{session_name}_results.json")
    
    with open(results_filename, "w") as f:
        json.dump(results, f, indent=4)

    print(f"✅ ML Results saved for {session_name} in {results_filename}")