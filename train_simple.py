import os
import glob
import csv
import logging
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.nn import CrossEntropyLoss
from torch_geometric.loader import DataLoader

from models import GCN as Model        # Choose between GCN, GAT, SAGE
from utils.utils import set_seeds, by_pids, patient_holdout_and_cv, train_epoch, infer_probs, pick_threshold, bin_metrics, write_masks_for_loader


# ------------- Configuration -------------
GRAPH_DIR = "Dataset/Graphs"
LOG_DIR = "Results/Logs"
RESULT_MASKS_DIR = "Results/Masks"
# Training
EPOCHS = 150
FINAL_EPOCHS = 200
BATCH_SIZE = 4
LAYERS = 4          # Change accordingly
HIDDEN = 128        # Change accordingly
# Optimizer/Scheduler
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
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
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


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
    test_pids, cv_folds = patient_holdout_and_cv(dataset, test_ratio=TEST_RATIO, folds=NUM_FOLDS)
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
    oof_probs, oof_y = [], []
    for fold_id, (train_pids, val_pids) in enumerate(cv_folds):
        logging.info(f"=== Fold {fold_id} ===")
        train_ds = by_pids(dataset, train_pids)
        val_ds = by_pids(dataset, val_pids)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        in_ch = train_ds[0].num_node_features
        model = Model(in_ch, hidden=HIDDEN, num_layers=LAYERS).to(DEVICE)

        # ---- Loss (weighted CE from TRAIN nodes only)
        all_labels_train = torch.cat([d.y for d in train_ds]).long()
        counts = torch.bincount(all_labels_train, minlength=2).float()
        counts[counts == 0] = 1.0
        inv_freq = (counts.sum() / (2 * counts)).to(DEVICE)  # inverse frequency per class
        criterion = CrossEntropyLoss(weight=inv_freq)

        # ---- Optimizer & Scheduler
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=MIN_LR)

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

            # Early stopping on F1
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

        oof_probs.append(val_prob)
        oof_y.append(val_y)
    logging.info("5-fold CV complete. See cv_summary.csv for results.")

    # Aggregate threshold across folds
    if oof_probs:
        oof_prob_all = np.concatenate(oof_probs)
        oof_y_all = np.concatenate(oof_y)
        agg_thr = pick_threshold(oof_y_all, oof_prob_all, mode=THRESHOLD_MODE, target_sens=TARGET_SENS)
    else:
        agg_thr = 0.5
    logging.info(f"Aggregated threshold (OOF-optimized): {agg_thr:.3f}")

    # Retrain on all train+val (all except TEST)
    trainval_pids = sorted(set([d.pid for d in dataset]) - set(test_pids))  # type: ignore
    trainval_ds = by_pids(dataset, trainval_pids)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    trainval_loader = DataLoader(trainval_ds, batch_size=BATCH_SIZE, shuffle=True)

    in_ch = trainval_ds[0].num_node_features
    final_model = Model(in_ch, hidden=HIDDEN, num_layers=LAYERS).to(DEVICE)

    labels_tv = torch.cat([d.y for d in trainval_ds]).long()
    counts_tv = torch.bincount(labels_tv, minlength=2).float()
    counts_tv[counts_tv == 0] = 1.0
    inv_freq_tv = (counts_tv.sum() / (2 * counts_tv)).to(DEVICE)
    final_criterion = CrossEntropyLoss(weight=inv_freq_tv)

    optimizer = AdamW(final_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler_final = CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS, eta_min=MIN_LR)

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