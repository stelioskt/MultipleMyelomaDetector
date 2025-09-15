from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection import VarianceThreshold
import numpy as np
import joblib

#TODO: Choose hyperparameters for all steps
def fit_feature_selector(all_features, all_labels, save_path_prefix):
    # Remove low-variance features
    vt = VarianceThreshold(threshold=0.01)
    x_vt = vt.fit_transform(all_features)
    joblib.dump(vt, f"{save_path_prefix}/var_thresh.pkl")

    # Standardize
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_vt)
    joblib.dump(scaler, f"{save_path_prefix}/scaler.pkl")

    # LASSO with CV
    clf = LogisticRegressionCV(penalty='l1', solver='liblinear', cv=5, scoring='f1', max_iter=10000)
    clf.fit(x_scaled, all_labels)
    joblib.dump(clf, f"{save_path_prefix}/lasso.pkl")

    # Select features
    selector = SelectFromModel(clf, prefit=True)
    joblib.dump(selector, f"{save_path_prefix}/selector.pkl")
    return vt, scaler, selector


def apply_feature_selector(features, var_thresh_path, scaler_path, selector_path):
    vt = joblib.load(var_thresh_path)
    scaler = joblib.load(scaler_path)
    selector = joblib.load(selector_path)
    x_vt = vt.transform(features)
    x_scaled = scaler.transform(x_vt)
    x_selected = selector.transform(x_scaled)
    return x_selected