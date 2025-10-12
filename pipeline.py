import os
import numpy as np
from sklearn import base
import torch
import time
from clustering import clustering
from feature_extraction import extract_radiomics_features, configure_radiomics
from feature_selection import fit_feature_selector, apply_feature_selector
from graph import build_graph
from utils.check import check_data_integrity
from utils.utils import load_quintiles

# === CONFIG ===
FEATURE_DIR = "Results/Features"
GRAPH_DIR = "Results/Graphs"
MODEL_DIR = "Results/Models"
LABEL_DIR = "Dataset/Labels"

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# === STEP 1: Extract and save features per patient ===
def save_patient_features():
    # Check for missing files
    missing_files = check_data_integrity()
    
    print("[STEP 1] Saving patient features...")
    extractor = configure_radiomics()
    count = 0
    for fname in os.listdir(LABEL_DIR):
        if fname.endswith(".nii.gz"):
            pid = fname.split('.')[0]
            if pid in missing_files:
                print(f" - Skipping {pid} due to missing files.")
                continue
            print(f" - Processing {pid}")
            start_time = time.time()
            
            sv, t1, t2, labels, comps, centroids = clustering(pid)
            if sv is None:
                print(f" - Skipping {pid} due to alignment/cropping failure.")
                continue
            
            feats = extract_radiomics_features(t1, t2, sv, extractor)
            print(f" - Feature extraction took {time.time() - start_time:.2f} seconds")
            np.save(os.path.join(FEATURE_DIR, f"{pid}_feats.npy"), feats)
            np.save(os.path.join(FEATURE_DIR, f"{pid}_labels.npy"), labels)
            np.save(os.path.join(FEATURE_DIR, f"{pid}_comps.npy"), comps)
            np.save(os.path.join(FEATURE_DIR, f"{pid}_centroids.npy"), centroids)
            np.save(os.path.join(FEATURE_DIR, f"{pid}_supervox.npy"), sv)
            count += 1
    print(f"[✓] Saved features for {count} patient(s).\n")

# === STEP 2: Run feature selection on stacked features ===
def run_feature_selection():
    print("[STEP 2] Performing global feature selection...")
    all_feats, all_labels = [], []
    for fname in os.listdir(FEATURE_DIR):
        if fname.endswith("_feats.npy"):
            pid = "_".join(fname.split('_')[:2])
            feats = np.load(os.path.join(FEATURE_DIR, f"{pid}_feats.npy"))
            labels = np.load(os.path.join(FEATURE_DIR, f"{pid}_labels.npy"))
            all_feats.append(feats)
            all_labels.extend(labels)
            
    all_feats = np.vstack(all_feats)
    all_labels = np.array(all_labels)
    print(f" - Total features: {all_feats.shape}, Labels: {all_labels.shape}")
    fit_feature_selector(all_feats, all_labels, MODEL_DIR)
    print("[✓] Feature selection model saved.\n")

# === STEP 3: Construct graphs using cleaned features ===
def build_graphs(radiomics=False, quintile=False):
    print("[STEP 3] Building graphs...")
    count = 0
    for fname in os.listdir(FEATURE_DIR):
        if fname.endswith("_feats.npy"):
            pid = "_".join(fname.split('_')[:2])
            print(f" - Building graph for {pid}")
            if radiomics or quintile:
                radiomic_feats = np.load(os.path.join(FEATURE_DIR, f"{pid}_feats.npy")) if radiomics else None
                quintile_feats = load_quintiles(pid) if quintile else None
                feats = np.hstack([f for f in [radiomic_feats, quintile_feats] if f is not None])
            else:
                raise ValueError("At least one feature type (radiomics or quintile) must be chosen.")
            labels = np.load(os.path.join(FEATURE_DIR, f"{pid}_labels.npy"))
            comps = np.load(os.path.join(FEATURE_DIR, f"{pid}_comps.npy"))
            centroids = np.load(os.path.join(FEATURE_DIR, f"{pid}_centroids.npy"))
            supervox = np.load(os.path.join(FEATURE_DIR, f"{pid}_supervox.npy"))
            
            feats_clean = apply_feature_selector(
                feats,
                f"{MODEL_DIR}/var_thresh.pkl",
                f"{MODEL_DIR}/scaler.pkl",
                f"{MODEL_DIR}/selector.pkl"
            )
            
            data = build_graph(supervox, feats_clean, labels, comps, centroids, pid)
            torch.save(data, os.path.join(GRAPH_DIR, f"{pid}.pt"))
            count += 1
    print(f"[✓] Saved {count} graph(s).\n")


# === Pipeline Execution ===
if __name__ == "__main__":
    save_patient_features()
    run_feature_selection()
    build_graphs(radiomics=True, quintile=False)