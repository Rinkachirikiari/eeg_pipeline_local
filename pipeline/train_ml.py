
from sklearn.metrics import accuracy_score

def train_ml_model(model, X_train, y_train, X_valid, y_valid):
    """
    Train and evaluate a machine learning model for a single fold.

    Args:
        model: A scikit-learn model (SVM, Random Forest, etc.).
        X_train, y_train: Training data.
        X_valid, y_valid: Validation data.

    Returns:
        dict: A dictionary containing the validation accuracy and trained model.
    """

    # Transformation EEG recordings (3D → 2D)
    X_train = X_train.cpu().numpy().reshape(X_train.shape[0], -1)  # (n_samples, n_channels, n_timepoints) → (n_samples, n_features)
    X_valid = X_valid.cpu().numpy().reshape(X_valid.shape[0], -1)  
    y_train = y_train.cpu().numpy()
    y_valid = y_valid.cpu().numpy()
    
    # Entraînement du modèle
    model.fit(X_train, y_train)

    # Évaluation sur validation
    y_valid_pred = model.predict(X_valid)
    valid_accuracy = accuracy_score(y_valid, y_valid_pred)

    return {
        "valid_accuracy": valid_accuracy,
        "trained_model": model
    }
