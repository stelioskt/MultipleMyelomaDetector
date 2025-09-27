import os
import glob
import csv
import logging
import random
from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

from gcn import GCN
from utils.reconstruct import (
    compute_supervoxel_path, load_label_volume, save_like, paint_volume_from_nodes
)

# ------------- Configuration -------------
GRAPH_DIR = "Results/Graphs"
LOG_DIR = "Results/GCN_logs"
RESULT_MASKS_DIR = "Results/GCN_masks"
# Training
EPOCHS = 500
FINAL_EPOCHS = 100
BATCH_SIZE = 4
# Optimizer/Scheduler
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLIP_NORM = 5.0
# CV scheduler (on validation metric)
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 8
MIN_LR = 1e-6
# Early stopping
PATIENCE = 20
# Splits
TEST_RATIO = 0.20
NUM_FOLDS = 5
THRESHOLD_MODE = "f1"    # "f1" | "youden" | "target_sens"
TARGET_SENS = 0.90
# Reproducibility
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# TODO: Loss function to be defined, optimizer to be defined, scheduler to be defined
# ----------------- Helpers -----------------
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------- Data splits -----------------
def by_pids(dataset: List[torch.Tensor], keep_pids: List[str]) -> Dataset:
    keep = set(keep_pids)
    return [d for d in dataset if d.pid in keep]  # type: ignore


def patient_holdout_and_cv(dataset: List[torch.Tensor], test_ratio: float, folds: int, log_dir: str) -> Tuple[List[str], List[Tuple[List[str], List[str]]]]:
    """
    Splits dataset into hold-out test set and K-fold CV on remaining patients.
    """
    os.makedirs(log_dir, exist_ok=True)
    pids = np.array([d.pid for d in dataset])  # type: ignore
    uniq = np.unique(pids)

    gss = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=SEED)
    tr_idx, te_idx = next(gss.split(uniq, groups=uniq))
    trainval_pids = uniq[tr_idx]
    test_pids = uniq[te_idx]

    gkf = GroupKFold(n_splits=folds)
    cv_folds = []
    for tr_ids, va_ids in gkf.split(trainval_pids, groups=trainval_pids):
        tr_p = list(trainval_pids[tr_ids])
        va_p = list(trainval_pids[va_ids])
        cv_folds.append((tr_p, va_p))

    return list(test_pids), cv_folds


# ------------------ Inference & Metrics -------------------
@torch.no_grad()
def infer_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probs, ys = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        p = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        y = batch.y.detach().cpu().numpy()
        probs.append(p)
        ys.append(y)
    return np.concatenate(probs), np.concatenate(ys)


def pick_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                   mode: str = "youden", target_sens: float = 0.90, num: int = 200) -> float:
    thrs = np.linspace(0, 1, num)
    best_t, best_val = 0.5, -1.0
    for t in thrs:
        y_pred = (y_prob >= t).astype(np.uint8)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        if mode == "f1":
            score = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
        elif mode == "youden":
            score = sens + spec - 1.0
        elif mode == "target_sens":
            score = -abs(sens - target_sens)
        else:
            raise ValueError(mode)
        if score > best_val:
            best_val, best_t = score, float(t)
    return best_t


def bin_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(tn + fp + fn + tp, 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0     # recall
    spec = tn / (tn + fp) if (tn + fp) else 0.0     # specificity
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    auprc = average_precision_score(y_true, y_prob)
    return dict(acc=acc, prec=prec, rec=sens, spec=spec, f1=f1, auroc=auroc, auprc=auprc)


# ------------------ Training -------------------
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_nodes = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index)
        loss = criterion(logits, batch.y)
        loss.backward()
        # Gradient clipping helps when graphs vary a lot in size/degree
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * batch.num_nodes
        total_nodes += batch.num_nodes
    return total_loss / max(total_nodes, 1)


# ------------------ Mask Writter --------------------
@torch.no_grad()
def write_masks_for_loader(model, loader, device, out_dir, threshold=0.5):
    """
    For each graph in the loader, compute logits -> probs (softmax) -> hard labels,
    then write:
      - <patient_id>_mask.nii.gz  (uint8 0/1)
      - <patient_id>_prob.nii.gz  (uint8 0..255)
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)          # [sum_nodes, 2]
        probs = F.softmax(logits, dim=1)[:, 1]             # [sum_nodes] in [0,1]

        # Split collated batch back to individual graphs
        ptr = batch.ptr
        G = ptr.numel() - 1
        patient_ids = list(batch.pid) if hasattr(batch, "pid") else [f"graph_{i}" for i in range(G)]

        for g in range(G):
            s, e = ptr[g].item(), ptr[g+1].item()
            sv_ids_g = batch.sv_ids[s:e]
            p_g = probs[s:e].detach().cpu().numpy()            # [n_g], float [0,1]
            y_g = (p_g >= threshold).astype(np.uint8)          # [n_g], 0/1
            p_byte = np.clip(np.rint(p_g * 255.0), 0, 255).astype(np.uint8)

            patient_id = patient_ids[g]
            label_path = compute_supervoxel_path(patient_id)
            print(f"Processing {patient_id}: {label_path}")
            if label_path is None or not os.path.exists(label_path):
                logging.warning(f"[FINAL WRITE] Missing label volume for {patient_id}. Skipping.")
                continue

            lbl_arr, lbl_img = load_label_volume(label_path)

            # Hard mask (0/1)
            hard_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, y_g, out_dtype=np.uint8)
            save_like(lbl_img, hard_vol, os.path.join(out_dir, f"{patient_id}_mask.nii.gz"), dtype=np.uint8)

            # Probability mask (0..255)
            prob_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, p_byte, out_dtype=np.uint8)
            save_like(lbl_img, prob_vol, os.path.join(out_dir, f"{patient_id}_prob.nii.gz"), dtype=np.uint8)


# -------------------- Main ----------------------
def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.FileHandler(os.path.join(LOG_DIR, "train.log")), logging.StreamHandler()]
    )
    set_seeds(SEED)

    # Load graphs
    logging.info("Loading graphs...")
    graph_files = sorted(glob.glob(os.path.join(GRAPH_DIR, "*.pt")))
    dataset = [torch.load(f, weights_only=False) for f in graph_files]
    logging.info(f"Loaded {len(dataset)} graphs")

    # Splits
    test_pids, cv_folds = patient_holdout_and_cv(dataset, test_ratio=TEST_RATIO, folds=NUM_FOLDS, log_dir=LOG_DIR)
    test_ds = by_pids(dataset, test_pids)
    logging.info(f"Hold-out TEST patients: {len(test_pids)} | graphs: {len(test_ds)}")

    # CSVs
    cv_summary_path = os.path.join(LOG_DIR, "cv_summary.csv")
    with open(cv_summary_path, "w", newline="") as f:
        csv.writer(f).writerow(["fold", "val_thr", "val_acc", "val_prec", "val_rec", "val_spec", "val_f1", "val_auroc", "val_auprc"])

    per_epoch_path = os.path.join(LOG_DIR, "per_epoch_val.csv")
    with open(per_epoch_path, "w", newline="") as f:
        csv.writer(f).writerow(["fold", "epoch", "lr", "train_loss", "val_f1", "val_prec", "val_rec", "val_spec", "val_auroc", "val_auprc", "val_thr"])

    # 5-fold CV
    fold_thresholds = []
    for fold_id, (train_pids, val_pids) in enumerate(cv_folds):
        logging.info(f"=== Fold {fold_id} ===")
        train_ds = by_pids(dataset, train_pids)
        val_ds = by_pids(dataset, val_pids)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        in_ch = train_ds[0].num_node_features
        model = GCN(in_ch).to(DEVICE)

        # ---- Loss (weighted CE from TRAIN nodes only)
        all_labels_train = torch.cat([d.y for d in train_ds]).long()
        counts = torch.bincount(all_labels_train, minlength=2).float()
        counts[counts == 0] = 1.0
        inv_freq = (counts.sum() / (2 * counts)).to(DEVICE)  # inverse frequency per class
        criterion = torch.nn.CrossEntropyLoss(weight=inv_freq)

        # ---- Optimizer & Scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        # Plateau scheduler: monitors AUPRC (good for imbalance)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=MIN_LR
        )

        best_state, best_val_f1, best_epoch, best_val_thr = None, -1.0, 0, 0.5

        for epoch in range(1, EPOCHS + 1):
            current_lr = optimizer.param_groups[0]['lr']
            train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)

            # Validate + threshold on VAL
            val_prob, val_y = infer_probs(model, val_loader, DEVICE)
            val_thr = pick_threshold(val_y, val_prob, mode=THRESHOLD_MODE, target_sens=TARGET_SENS)
            m = bin_metrics(val_y, val_prob, val_thr)

            logging.info(
                f"[Fold {fold_id}] Ep {epoch:03d} | lr {current_lr:.2e} | train {train_loss:.4f} | "
                f"Acc {m['acc']:.3f} F1 {m['f1']:.3f} P {m['prec']:.3f} R {m['rec']:.3f} Spec {m['spec']:.3f} "
                f"AUROC {m['auroc']:.3f} AUPRC {m['auprc']:.3f} | thr={val_thr:.3f}"
            )
            with open(per_epoch_path, "a", newline="") as f:
                csv.writer(f).writerow([fold_id, epoch, current_lr, train_loss, m['f1'], m['prec'], m['rec'], m['spec'], m['auroc'], m['auprc'], val_thr])

            # Step scheduler on the monitored validation metric
            scheduler.step(m['auprc'])

            # Early stopping on VAL F1
            if m["f1"] > best_val_f1:
                best_val_f1 = m["f1"]
                best_epoch = epoch
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                best_val_thr = float(val_thr)

            if epoch - best_epoch >= PATIENCE:
                logging.info(f"[Fold {fold_id}] Early stop at {epoch} (best epoch {best_epoch}, F1={best_val_f1:.3f})")
                break

        # Restore best-of-fold
        if best_state is not None:
            model.load_state_dict(best_state)

        # Final VAL snapshot at best threshold
        val_prob, val_y = infer_probs(model, val_loader, DEVICE)
        m = bin_metrics(val_y, val_prob, best_val_thr)
        with open(cv_summary_path, "a", newline="") as f:
            csv.writer(f).writerow([fold_id, best_val_thr, m['acc'], m['prec'], m['rec'], m['spec'], m['f1'], m['auroc'], m['auprc']])

        fold_ckpt = os.path.join(LOG_DIR, f"best_fold_{fold_id}.pt")
        torch.save(model.state_dict(), fold_ckpt)
        logging.info(f"[Fold {fold_id}] Saved -> {fold_ckpt} | Best thr={best_val_thr:.3f}, VAL F1={m['f1']:.3f}")

        fold_thresholds.append(best_val_thr)

    logging.info("5-fold CV complete. See cv_summary.csv for results.")

    # Aggregate threshold across folds
    agg_thr = float(np.median(fold_thresholds)) if len(fold_thresholds) else 0.5
    logging.info(f"Aggregated threshold (median): {agg_thr:.3f}")

    # Retrain on all train+val (all except TEST)
    trainval_pids = sorted(set([d.pid for d in dataset]) - set(test_pids))  # type: ignore
    trainval_ds = by_pids(dataset, trainval_pids)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    trainval_loader = DataLoader(trainval_ds, batch_size=BATCH_SIZE, shuffle=True)

    in_ch = trainval_ds[0].num_node_features
    final_model = GCN(in_ch).to(DEVICE)

    labels_tv = torch.cat([d.y for d in trainval_ds]).long()
    counts_tv = torch.bincount(labels_tv, minlength=2).float()
    counts_tv[counts_tv == 0] = 1.0
    inv_freq_tv = (counts_tv.sum() / (2 * counts_tv)).to(DEVICE)
    final_criterion = torch.nn.CrossEntropyLoss(weight=inv_freq_tv)

    optimizer = torch.optim.AdamW(final_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler_final = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS, eta_min=MIN_LR)

    for ep in range(1, FINAL_EPOCHS + 1):
        train_loss = train_epoch(final_model, trainval_loader, optimizer, final_criterion, DEVICE)
        train_prob, train_y = infer_probs(final_model, trainval_loader, DEVICE)
        m = bin_metrics(train_y, train_prob, agg_thr)
        scheduler_final.step()
        
        logging.info(
                f"[TRAIN] Ep {ep:03d} | train {train_loss:.4f} | "
                f"Acc {m['acc']:.3f} F1 {m['f1']:.3f} P {m['prec']:.3f} R {m['rec']:.3f} Spec {m['spec']:.3f} "
                f"AUROC {m['auroc']:.3f} AUPRC {m['auprc']:.3f}"
            )
        
    # TEST eval with aggregated threshold
    test_prob, test_y = infer_probs(final_model, test_loader, DEVICE)
    tm = bin_metrics(test_y, test_prob, agg_thr)
    logging.info(
        f"[TEST] thr={agg_thr:.3f} | Acc {tm['acc']:.3f} P {tm['prec']:.3f} "
        f"R {tm['rec']:.3f} Spec {tm['spec']:.3f} F1 {tm['f1']:.3f} "
        f"AUROC {tm['auroc']:.3f} AUPRC {tm['auprc']:.3f}"
    )

    write_masks_for_loader(final_model, test_loader, DEVICE, out_dir=RESULT_MASKS_DIR, threshold=agg_thr)
    logging.info(f"Wrote final TEST masks to: {RESULT_MASKS_DIR}")


if __name__ == "__main__":
    main()