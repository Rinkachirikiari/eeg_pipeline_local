from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from mne.decoding import CSP
from sklearn.pipeline import Pipeline 
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression

from models.SCP import SpatialCovariancePatterns


def create_ml_model(model_name):
    if model_name == 'svm':
        model_ml = SVC(kernel='linear', C=1.0, gamma='scale')
        return model_ml

    elif model_name == 'random_forest':
        model_ml = RandomForestClassifier(n_estimators=100, random_state=42)
        return model_ml

    elif model_name == 'csp':
        scp = SpatialCovariancePatterns()
        return scp

    elif model_name == 'mdm':
        cov = Covariances(estimator='oas')
        model_ml = Pipeline([('cov', cov), ('mdm', MDM(metric='riemann'))])
        return model_ml

    elif model_name == 'tslr':
        cov = Covariances(estimator='oas')
        model_ml = Pipeline([('cov', cov), ('tslr', TangentSpace()), ('logreg', LogisticRegression(max_iter=1000))])
        return model_ml
    else:
        raise ValueError(f"Unknown ML model: {model_name}")