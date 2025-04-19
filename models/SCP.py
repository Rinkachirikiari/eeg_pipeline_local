import torch
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


class SpatialCovariancePatterns(BaseEstimator, TransformerMixin, ClassifierMixin):
    """
    Spatial Covariance Patterns (SCP) classifier for EEG/MEG data.

    This implementation supports GPU acceleration through PyTorch.

    Parameters:
    -----------
    n_components : int, optional (default=4)
        Number of components to extract.
    reg : float, optional (default=1e-7)
        Regularization parameter for covariance matrices.
    device : str, optional (default=None)
        The device to use ('cuda' or 'cpu'). If None, will use CUDA if available.
    """

    def __init__(self, n_components=4, reg=1e-7, device=None):
        self.n_components = n_components
        self.reg = reg
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.patterns_ = None
        self.mean_ = None
        self.classes_ = None

    def _compute_covariance_matrices(self, X):
        """Compute covariance matrices from the data."""
        n_trials, n_channels, n_times = X.shape
        covs = torch.zeros((n_trials, n_channels, n_channels), device=self.device)

        for i in range(n_trials):
            data = X[i] - torch.mean(X[i], dim=1, keepdim=True)
            covs[i] = torch.matmul(data, data.t()) / (n_times - 1)
            covs[i] += self.reg * torch.eye(n_channels, device=self.device)

        return covs

    def fit(self, X, y):
        """
        Fit the SCP model to the data.

        Parameters:
        -----------
        X : array, shape (n_trials, n_channels, n_times)
            Training data.
        y : array, shape (n_trials,)
            Target values.

        Returns:
        --------
        self : SpatialCovariancePatterns
            The fitted model.
        """
        # Convert inputs to torch tensors on the specified device
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y, device=self.device)

        # Store classes
        self.classes_ = torch.unique(y).cpu().numpy()
        n_classes = len(self.classes_)

        # Compute covariance matrices for each trial
        covs = self._compute_covariance_matrices(X)

        # Compute mean covariance matrix per class
        n_channels = X.shape[1]
        class_covs = torch.zeros((n_classes, n_channels, n_channels), device=self.device)

        for i, c in enumerate(self.classes_):
            class_idx = (y == c)
            class_covs[i] = torch.mean(covs[class_idx], dim=0)

        # Compute the average covariance matrix across all classes
        mean_cov = torch.mean(class_covs, dim=0)

        # Compute the eigendecomposition of the mean covariance matrix
        mean_cov_np = mean_cov.cpu().numpy()
        eigvals, eigvecs = np.linalg.eigh(mean_cov_np)

        # Sort eigenvectors by eigenvalues in descending order
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Select the top n_components eigenvectors
        self.patterns_ = torch.tensor(eigvecs[:, :self.n_components], dtype=torch.float32, device=self.device)

        # Compute the mean feature vector for each class
        self.mean_ = torch.zeros((n_classes, self.n_components), device=self.device)

        for i, c in enumerate(self.classes_):
            class_idx = (y == c)
            class_features = self.transform(X[class_idx])
            self.mean_[i] = torch.mean(class_features, dim=0)

        return self

    def transform(self, X):
        """
        Transform the data using the learned spatial patterns.

        Parameters:
        -----------
        X : array, shape (n_trials, n_channels, n_times)
            Data to transform.

        Returns:
        --------
        features : array, shape (n_trials, n_components)
            Transformed features.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)

        # Compute covariance matrices
        covs = self._compute_covariance_matrices(X)

        # Project covariance matrices onto the spatial patterns
        n_trials = X.shape[0]
        features = torch.zeros((n_trials, self.n_components), device=self.device)

        for i in range(n_trials):
            # For each pattern, compute pattern^T * cov * pattern
            for j in range(self.n_components):
                pattern = self.patterns_[:, j].reshape(-1, 1)
                features[i, j] = torch.matmul(torch.matmul(pattern.t(), covs[i]), pattern).item()

        return features

    def predict(self, X):
        """
        Predict classes for the given data.

        Parameters:
        -----------
        X : array, shape (n_trials, n_channels, n_times)
            Data to predict.

        Returns:
        --------
        y_pred : array, shape (n_trials,)
            Predicted classes.
        """
        features = self.transform(X)

        # Compute the distance to each class mean
        n_trials = features.shape[0]
        n_classes = len(self.classes_)
        distances = torch.zeros((n_trials, n_classes), device=self.device)

        for i in range(n_classes):
            distances[:, i] = torch.sum((features - self.mean_[i]) ** 2, dim=1)

        # Predict the class with the minimum distance
        pred_idx = torch.argmin(distances, dim=1)
        y_pred = torch.tensor([self.classes_[i] for i in pred_idx], device=self.device)

        return y_pred.cpu().numpy()