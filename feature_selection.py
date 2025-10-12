import os
import numpy as np
import joblib
import logging
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.model_selection import StratifiedKFold


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler("selection.log"),
        logging.StreamHandler()
    ]
)

def fit_feature_selector(all_features, all_labels, save_path_prefix):
    os.makedirs(save_path_prefix, exist_ok=True)

    # Dataset overview
    logging.info("[DATA] Overview...")
    logging.info(f" - Dataset: {all_features.shape[0]} samples, {all_features.shape[1]} features")
    unique, counts = np.unique(all_labels, return_counts=True)
    logging.info(f" - Label distribution: {dict(zip(unique.tolist(), counts.tolist()))}")

    logging.info("[STEP 1] Variance thresholding...")
    vt = VarianceThreshold(threshold=1e-8)
    x_vt = vt.fit_transform(all_features)
    logging.info(f" - Features before: {len(vt.variances_)}")
    logging.info(f" - Features removed: {np.sum(~vt.get_support())}")
    logging.info(f" - Features kept: {x_vt.shape[1]}")
    logging.info(f" - Variance stats: min={vt.variances_.min():.4e}, "
                 f"max={vt.variances_.max():.4e}, mean={vt.variances_.mean():.4e}")
    joblib.dump(vt, os.path.join(save_path_prefix, "var_thresh.pkl"))

    logging.info("[STEP 2] Scaling...")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_vt)
    if scaler.mean_ is not None and scaler.scale_ is not None:
        logging.info(f" - Mean shape: {scaler.mean_.shape}, Std shape: {scaler.scale_.shape}")
        if np.any(scaler.scale_ == 0):
            logging.warning(" - Some features had zero variance after thresholding!")
    else:
        logging.warning(" - Mean or scale is not computed properly.")
    joblib.dump(scaler, os.path.join(save_path_prefix, "scaler.pkl"))

    logging.info("[STEP 3] LASSO with CV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegressionCV(
        penalty="elasticnet",
        solver="saga",
        l1_ratios=[0.15, 0.5, 0.85],
        Cs=list(np.logspace(-6, 2, 20)),
        cv=cv,
        scoring="average_precision",
        class_weight="balanced",
        max_iter=8000,
        n_jobs=-1,
        refit=True
    )
    clf.fit(x_scaled, all_labels)
    logging.info(f" - Best C: {clf.C_[0]}")
    # l1_ratio_ is a numpy array when multiple classes; index with 0 is fine
    try:
        logging.info(f" - Best l1_ratio: {clf.l1_ratio_[0]}")
    except Exception:
        logging.info(" - Best l1_ratio not available on this sklearn version.")
    logging.info(f" - Non-zero coefficients: {np.sum(clf.coef_ != 0)} / {clf.coef_.shape[1]}")

    logging.info("[STEP 4] Feature selection...")
    selector = SelectFromModel(clf, prefit=True, max_features=200, threshold=-np.inf)
    mask = selector.get_support()
    logging.info(f" - Features selected: {mask.sum()} / {x_scaled.shape[1]}")
    joblib.dump(selector, os.path.join(save_path_prefix, "selector.pkl"))

    # Save selected indices
    selected_idx = np.where(mask)[0]
    coef = clf.coef_.ravel()
    selected_coefs = coef[selected_idx]

    if selected_coefs.size > 0:
        logging.info(f" - Selected coef min (by absolute value): {abs(selected_coefs).min():.4e}")
        logging.info(f" - Selected coef max (by absolute value): {abs(selected_coefs).max():.4e}")
    else:
        logging.warning(" - No features selected, skipping min/max logging.")
    np.save(os.path.join(save_path_prefix, "selected_indices.npy"), selected_idx)
    logging.info(" - Saved selected feature indices to selected_indices.npy")

    # Plot coefficients of selected features (sorted by absolute magnitude) and save the figure
    coef = clf.coef_.ravel()
    selected_coefs = coef[selected_idx]
    order = np.argsort(np.abs(selected_coefs))[::-1]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(order)), selected_coefs[order])
    plt.title("Selected Coefficients (standardized features)")
    plt.xlabel("Selected feature index (sorted by |coef|)")
    plt.ylabel("Coefficient")
    plt.tight_layout()
    fig_path = os.path.join(save_path_prefix, "selected_coefficients.png")
    plt.savefig(fig_path, dpi=150)
    logging.info(f" - Saved coefficient plot to {fig_path}")
    plt.show()

    return vt, scaler, selector


def apply_feature_selector(features, var_thresh_path, scaler_path, selector_path):
    vt = joblib.load(var_thresh_path)
    scaler = joblib.load(scaler_path)
    selector = joblib.load(selector_path)

    x_vt = vt.transform(features)
    x_scaled = scaler.transform(x_vt)
    x_selected = selector.transform(x_scaled)
    return x_selected