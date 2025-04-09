from sklearn.metrics import accuracy_score
import numpy as np

def train_ml_model(model, X_train, y_train, X_valid, y_valid):
    """
    Train and evaluate a machine learning model for a single fold.

    Args:
        model: A scikit-learn model (SVM, Random Forest, MDM, CSP+SVM, etc.).
        X_train, y_train: Training data.
        X_valid, y_valid: Validation data.

    Returns:
        dict: A dictionary containing the validation accuracy and trained model.
    """
    
    # Déterminer si le modèle nécessite des matrices de covariance ou des features aplatis
    requires_covariance = hasattr(model, 'transform') or any(key in str(model).lower() for key in ["mdm", "tslr", "csp"])
    
    if not requires_covariance:
        # ✅ Modèles comme SVM, RandomForest → Nécessitent un aplatissement
        X_train = X_train.cpu().numpy().reshape(X_train.shape[0], -1)  
        X_valid = X_valid.cpu().numpy().reshape(X_valid.shape[0], -1)  
    else:
        # ✅ Modèles basés sur les matrices de covariance (CSP, MDM, TSLR) → Garder en 3D
        X_train = X_train.cpu().numpy().astype(np.float64)
        X_valid = X_valid.cpu().numpy().astype(np.float64)

    y_train = y_train.cpu().numpy()
    y_valid = y_valid.cpu().numpy()

    # ✅ Entraînement du modèle
    model.fit(X_train, y_train)

    # 🎯 Évaluation sur validation
    y_valid_pred = model.predict(X_valid)
    valid_accuracy = accuracy_score(y_valid, y_valid_pred)

    return {
        "valid_accuracy": valid_accuracy,
        "trained_model": model
    }
