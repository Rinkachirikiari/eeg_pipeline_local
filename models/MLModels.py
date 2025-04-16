from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from mne.decoding import CSP
from sklearn.pipeline import Pipeline 
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

def create_ml_model(model_name):
    if model_name == 'svm':
        model_ml = SVC(kernel='linear', C=1.0, gamma='scale')
        return model_ml

    elif model_name == 'random_forest':
        model_ml = RandomForestClassifier(n_estimators=100, random_state=42)
        return model_ml

    elif model_name == 'csp':
        csp = CSP(reg=0.1)
        model_ml = Pipeline([('csp', csp), ('svm', SVC(kernel='linear', C=1.0))])
        return model_ml

    elif model_name == 'mdm':
        cov = Covariances(estimator='oas')
        model_ml = Pipeline([('cov', cov), ('mdm', MDM(metric='riemann'))])
        return model_ml

    elif model_name == 'tslr':
        cov = Covariances(estimator='oas')
        model_ml = Pipeline([('cov', cov), ('tslr', TangentSpace()), ('logreg', LogisticRegression(max_iter=1000))])
        return model_ml

    elif model_name == 'xgboost':  
        model_ml = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, use_label_encoder=False, eval_metric='logloss')
        return model_ml
    else:
        raise ValueError(f"Unknown ML model: {model_name}")