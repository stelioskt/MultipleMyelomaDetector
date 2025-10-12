"""
Sweep top-K feature selection → build graphs → train GCN/GAT/SAGE and log metrics.

This script performs the following steps:
- Loops over TOP_K_LIST, makes per-K model dirs:  MODEL_DIR_BASE/k{K}/
- For each K, saves selector.pkl (and also duplicates var_thresh.pkl & scaler.pkl into that K folder)
- Builds per-K graphs into:       GRAPH_DIR_BASE/k{K}/
- Trains all 3 models on each per-K graph set and appends a unified CSV row per run.
"""

import os
import glob
import csv
import logging
import numpy as np
import joblib
import torch
from sklearn.feature_selection import SelectFromModel

from train_cases import run_experiment, ensure_dir, GCN, GAT, SAGE
from feature_selection import apply_feature_selector

# ========= PATHS =========
FEATURE_DIR     = "Results/Features"
MODEL_DIR_BASE  = "Results/Models"
GRAPH_DIR_BASE  = "Results/Graphs_byK"
RESULTS_CSV     = "Results/search_results_byK.csv"

# ========= SWEEP CONFIG =========
TOP_K_LIST      = [16, 32, 64, 88, 128, 176]
MODELS          = {"GCN": GCN, "GAT": GAT, "SAGE": SAGE}
HIDDEN_LIST     = [64, 128]
LAYERS_LIST     = [4, 5]

# ========= LOGGING =========
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler()]
)

# ========= UTILITIES =========
def load_global_fs_artifacts(model_dir_base: str):
    """Load the already-fitted global FS artifacts you trained earlier."""
    vt_path      = os.path.join(model_dir_base, "var_thresh.pkl")
    scaler_path  = os.path.join(model_dir_base, "scaler.pkl")
    lasso_path   = os.path.join(model_dir_base, "lasso.pkl")

    if not (os.path.isfile(vt_path) and os.path.isfile(scaler_path) and os.path.isfile(lasso_path)):
        raise FileNotFoundError(
            f"Missing base FS artifacts in {model_dir_base}. "
            f"Expected var_thresh.pkl, scaler.pkl, lasso.pkl"
        )
    vt     = joblib.load(vt_path)
    scaler = joblib.load(scaler_path)
    clf    = joblib.load(lasso_path)
    return vt, scaler, clf

def make_selector_for_topk(vt, scaler, clf, all_features: np.ndarray, all_labels: np.ndarray, top_k: int):
    """
    Build a SelectFromModel limited to top_k (by absolute coef magnitude) AFTER vt+scaler.
    """
    # Transform full stack with base vt+scaler to respect training preprocessing
    x_vt     = vt.transform(all_features)
    x_scaled = scaler.transform(x_vt)

    # Ensure classifier is already fitted on scaled features (as in your pipeline)
    # We only need it to provide coef_ for SelectFromModel.
    selector = SelectFromModel(clf, prefit=True, max_features=int(top_k), threshold=-np.inf)
    selector.transform(x_scaled)  # realize support
    return selector

def stack_all_features_and_labels(feature_dir: str):
    all_feats, all_labels = [], []
    for fname in os.listdir(feature_dir):
        if fname.endswith("_feats.npy"):
            pid = "_".join(fname.split('_')[:2])
            feats = np.load(os.path.join(feature_dir, f"{pid}_feats.npy"))
            labels = np.load(os.path.join(feature_dir, f"{pid}_labels.npy"))
            all_feats.append(feats)
            all_labels.extend(labels)
    if not all_feats:
        raise RuntimeError(f"No *_feats.npy files found in {feature_dir}")
    return np.vstack(all_feats), np.array(all_labels)

def save_per_k_fs_artifacts(k_dir: str, vt, scaler, selector):
    ensure_dir(k_dir)
    joblib.dump(vt,      os.path.join(k_dir, "var_thresh.pkl"))
    joblib.dump(scaler,  os.path.join(k_dir, "scaler.pkl"))
    joblib.dump(selector,os.path.join(k_dir, "selector.pkl"))

# ========= STEP A: feature selection per-K =========
def run_feature_selection_topk_sweep():
    logging.info("[STEP A] Loading base FS artifacts and stacking dataset...")
    vt, scaler, clf = load_global_fs_artifacts(MODEL_DIR_BASE)
    all_feats, all_labels = stack_all_features_and_labels(FEATURE_DIR)
    logging.info(f"    Stacked features: {all_feats.shape}  labels: {all_labels.shape}")

    per_k_model_dirs = []
    for k in TOP_K_LIST:
        logging.info(f"[STEP A] Building selector for top-K={k} ...")
        selector = make_selector_for_topk(vt, scaler, clf, all_feats, all_labels, top_k=k)
        k_dir = os.path.join(MODEL_DIR_BASE, f"k{k}")
        save_per_k_fs_artifacts(k_dir, vt, scaler, selector)
        logging.info(f"    Saved FS artifacts for K={k} -> {k_dir}")
        per_k_model_dirs.append(k_dir)
    return per_k_model_dirs

# ========= STEP B: build graphs per-K for all patients =========
def build_graphs_for_k(k_dir: str, graph_dir_base: str):
    from graph import build_graph

    k_tag = os.path.basename(k_dir)  # like "k100"
    out_graph_dir = os.path.join(graph_dir_base, k_tag)
    ensure_dir(out_graph_dir)

    vt_p   = os.path.join(k_dir, "var_thresh.pkl")
    sc_p   = os.path.join(k_dir, "scaler.pkl")
    sel_p  = os.path.join(k_dir, "selector.pkl")

    logging.info(f"[STEP B] Building graphs for {k_tag} -> {out_graph_dir}")
    count = 0
    for fname in os.listdir(FEATURE_DIR):
        if not fname.endswith("_feats.npy"):
            continue
        pid = "_".join(fname.split('_')[:2])
        feats     = np.load(os.path.join(FEATURE_DIR, f"{pid}_feats.npy"))
        labels    = np.load(os.path.join(FEATURE_DIR, f"{pid}_labels.npy"))
        comps     = np.load(os.path.join(FEATURE_DIR, f"{pid}_comps.npy"))
        centroids = np.load(os.path.join(FEATURE_DIR, f"{pid}_centroids.npy"))
        supervox  = np.load(os.path.join(FEATURE_DIR, f"{pid}_supervox.npy"))

        feats_clean = apply_feature_selector(feats, vt_p, sc_p, sel_p)
        data = build_graph(supervox, feats_clean, labels, comps, centroids, pid)
        torch.save(data, os.path.join(out_graph_dir, f"{pid}.pt"))
        count += 1
    logging.info(f"[STEP B] [{k_tag}] Saved {count} graph(s).")
    return out_graph_dir

# ========= STEP C: train models on each per-K graph set =========
def train_all_models_on_graph_dir(graph_dir: str):
    """
    Reuses your run_experiment(model_name, model_cls, graph_dir, hidden, layers)
    and collects metrics into RESULTS_CSV.
    """
    ensure_dir(os.path.dirname(RESULTS_CSV))
    write_header = not os.path.exists(RESULTS_CSV)
    if write_header:
        with open(RESULTS_CSV, "w", newline="") as f:
            csv.writer(f).writerow([
                "k_tag", "model", "graph_dir", "hidden", "layers",
                # node-level (classification)
                "thr", "prec", "rec", "spec", "f1", "auroc", "auprc",
                # segmentation (test-set)
                "dice", "iou", "vol_sim", "surface_dice_2mm", "hd95", "assd",
                "lesion_precision", "lesion_recall", "lesion_f1",
                "PQ", "DQ", "SQ", "CTS", "evaluated_patients"
            ])

    k_tag = os.path.basename(graph_dir)  # like "k100"
    for model_name, model_cls in MODELS.items():
        for hidden in HIDDEN_LIST:
            for layers in LAYERS_LIST:
                logging.info(f"\n>>> Training {model_name} | {k_tag} | {graph_dir} | H{hidden} L{layers}")
                metrics = run_experiment(model_name, model_cls, graph_dir, hidden, layers)
                if metrics:
                    with open(RESULTS_CSV, "a", newline="") as f:
                        csv.writer(f).writerow([
                            k_tag, model_name, graph_dir, hidden, layers,
                            # node-level
                            metrics["thr"], metrics["prec"], metrics["rec"], metrics["spec"],
                            metrics["f1"], metrics["auroc"], metrics["auprc"],
                            # segmentation
                            metrics["dice"], metrics["iou"], metrics["vol_sim"], metrics["surface_dice_2mm"],
                            metrics["hd95"], metrics["assd"],
                            metrics["lesion_precision"], metrics["lesion_recall"], metrics["lesion_f1"],
                            metrics["PQ"], metrics["DQ"], metrics["SQ"], metrics["CTS"], metrics["evaluated_patients"]
                        ])

def main():
    # A) build per-K selectors
    per_k_model_dirs = run_feature_selection_topk_sweep()

    # B) build per-K graphs
    per_k_graph_dirs = []
    for k_dir in per_k_model_dirs:
        gdir = build_graphs_for_k(k_dir, GRAPH_DIR_BASE)
        per_k_graph_dirs.append(gdir)

    # C) train on each per-K graph set
    for gdir in per_k_graph_dirs:
        # skip empty dir
        if not glob.glob(os.path.join(gdir, "*.pt")):
            logging.warning(f"[SKIP] No graphs in {gdir}")
            continue
        train_all_models_on_graph_dir(gdir)

if __name__ == "__main__":
    main()