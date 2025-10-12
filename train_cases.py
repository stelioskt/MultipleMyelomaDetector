import os
import glob
import csv
import logging
from typing import List, Tuple, Dict, Type, Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import SimpleITK as sitk

from utils.utils import set_seeds, train_epoch, write_masks_for_loader, patient_holdout_and_cv, by_pids, infer_probs, pick_threshold, bin_metrics, evaluate_segmentation
from models import GCN, GAT, SAGE


# ------------- Configuration -------------
LOG_ROOT = "Results/Logs"
MASKS_ROOT = "Results/Masks"
CHECKPOINTS_ROOT = "Results/Models"
RESULTS_CSV = "Results/search_results.csv"
# Training
EPOCHS = 100
FINAL_EPOCHS = 200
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
# Splits / thresholds
TEST_RATIO = 0.20
NUM_FOLDS = 5
THRESHOLD_MODE = "f1"    # "f1" | "youden" | "target_sens"
TARGET_SENS = 0.90
# Reproducibility
SEED = 42
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# ----------- Run Configurations (change as needed) -----------
GRAPH_DIR_OPTIONS = [
    "Graphs",
    "Results/Graphs/initial",
    "Dataset/Graphs/initial",
    "Results/Graphs",
    "Dataset/Graphs",
]

FIXED_TEST_PATIENT_IDS = [f"Patient_{i}" for i in [5, 8, 11, 20, 22, 27, 28, 149]]

# ------------- Checkpoint functions -------------
def build_model(model_name: str, in_ch: int, hidden: int, layers: int) -> torch.nn.Module:
    name2cls = {"GCN": GCN, "GAT": GAT, "SAGE": SAGE}
    if model_name not in name2cls:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(name2cls)}")
    return name2cls[model_name](in_ch, hidden=hidden, num_layers=layers)

def save_checkpoint(path: str, model: torch.nn.Module, meta: Dict):
    ensure_dir(os.path.dirname(path))
    payload = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta,
        "torch_version": torch.__version__,
        "seed": SEED,
    }
    torch.save(payload, path)

def load_checkpoint(path: str) -> Tuple[torch.nn.Module, Dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    model = build_model(meta["model_name"], meta["in_ch"], meta["hidden"], meta["layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model, meta

# -------- Helpers --------
def slugify_path(p: str) -> str:
    return p.replace("\\", "/").strip("/").replace("/", "_")

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

# ───────── One experiment run ─────────
def run_experiment(
    model_name: str,
    model_cls: Type[torch.nn.Module],
    graph_dir: str,
    hidden: int,
    layers: int,
) -> Dict[str, float]:
    set_seeds(SEED)

    # Paths
    gslug = slugify_path(graph_dir)
    exp_tag = f"{model_name}_G-{gslug}_H{hidden}_L{layers}"
    log_dir = ensure_dir(os.path.join(LOG_ROOT, model_name, gslug, f"H{hidden}_L{layers}"))
    masks_dir = ensure_dir(os.path.join(MASKS_ROOT, model_name, gslug, f"H{hidden}_L{layers}"))

    # Logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "train.log")),
            logging.StreamHandler()
        ]
    )

    logging.info(f"=== EXPERIMENT: {exp_tag} ===")
    logging.info("Loading graphs...")
    graph_files = sorted(glob.glob(os.path.join(graph_dir, "*.pt")))
    if not graph_files:
        logging.warning(f"No .pt graphs in {graph_dir}. Skipping.")
        return {}

    dataset = [torch.load(f, weights_only=False) for f in graph_files]
    logging.info(f"Loaded {len(dataset)} graphs")

    # Splits
    test_pids, cv_folds = patient_holdout_and_cv(dataset, test_ratio=TEST_RATIO, folds=NUM_FOLDS, fixed_test_pids=FIXED_TEST_PATIENT_IDS)
    test_ds = by_pids(dataset, test_pids)
    logging.info(f"Hold-out TEST patients: {len(test_pids)} | graphs: {len(test_ds)}")

    # CV bookkeeping CSVs
    cv_summary_path = os.path.join(log_dir, "cv_summary.csv")
    with open(cv_summary_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["fold", "val_thr", "val_prec", "val_rec", "val_spec", "val_f1", "val_auroc", "val_auprc"]
        )
    per_epoch_path = os.path.join(log_dir, "per_epoch_val.csv")
    with open(per_epoch_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["fold", "epoch", "lr", "train_loss", "val_f1", "val_prec", "val_rec", "val_spec", "val_auroc", "val_auprc", "val_thr"]
        )

    # 5-fold CV
    oof_probs, oof_y = [], []
    for fold_id, (train_pids, val_pids) in enumerate(cv_folds):
        logging.info(f"=== Fold {fold_id} ===")
        train_ds = by_pids(dataset, train_pids)
        val_ds = by_pids(dataset, val_pids)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        in_ch = train_ds[0].num_node_features
        model = model_cls(in_ch, hidden=hidden, num_layers=layers).to(DEVICE)

        # Weighted CE (train nodes only)
        all_labels_train = torch.cat([d.y for d in train_ds]).long()
        counts = torch.bincount(all_labels_train, minlength=2).float()
        counts[counts == 0] = 1.0
        inv_freq = (counts.sum() / (2 * counts)).to(DEVICE)
        criterion = torch.nn.CrossEntropyLoss(weight=inv_freq)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=MIN_LR
        )

        best_state, best_val_f1, best_epoch, best_val_thr = None, -1.0, 0, 0.5
        for epoch in range(1, EPOCHS + 1):
            current_lr = optimizer.param_groups[0]['lr']
            train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)

            val_prob, val_y = infer_probs(model, val_loader, DEVICE)
            val_thr = pick_threshold(val_y, val_prob, mode=THRESHOLD_MODE, target_sens=TARGET_SENS)
            m = bin_metrics(val_y, val_prob, val_thr)

            logging.info(
                f"[Fold {fold_id}] Ep {epoch:03d} | lr {current_lr:.2e} | train {train_loss:.4f} | "
                f"F1 {m['f1']:.3f} P {m['prec']:.3f} R {m['rec']:.3f} Spec {m['spec']:.3f} "
                f"AUROC {m['auroc']:.3f} AUPRC {m['auprc']:.3f} | thr={val_thr:.3f}"
            )
            with open(per_epoch_path, "a", newline="") as f:
                csv.writer(f).writerow([fold_id, epoch, current_lr, train_loss, m['f1'], m['prec'], m['rec'], m['spec'], m['auroc'], m['auprc'], val_thr])

            scheduler.step(m['auprc'])

            if m["f1"] > best_val_f1:
                best_val_f1 = m["f1"]
                best_epoch = epoch
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                best_val_thr = float(val_thr)

            if epoch - best_epoch >= PATIENCE:
                logging.info(f"[Fold {fold_id}] Early stop at {epoch} (best epoch {best_epoch}, F1={best_val_f1:.3f})")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        val_prob, val_y = infer_probs(model, val_loader, DEVICE)
        m = bin_metrics(val_y, val_prob, best_val_thr)
        with open(cv_summary_path, "a", newline="") as f:
            csv.writer(f).writerow([fold_id, best_val_thr, m['prec'], m['rec'], m['spec'], m['f1'], m['auroc'], m['auprc']])

        fold_ckpt = os.path.join(log_dir, f"best_fold_{fold_id}.pt")
        torch.save(model.state_dict(), fold_ckpt)
        logging.info(f"[Fold {fold_id}] Saved -> {fold_ckpt} | Best thr={best_val_thr:.3f}, VAL F1={m['f1']:.3f}")

        oof_probs.append(val_prob)
        oof_y.append(val_y)

    logging.info("5-fold CV complete.")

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
    final_model = model_cls(in_ch, hidden=hidden, num_layers=layers).to(DEVICE)

    labels_tv = torch.cat([d.y for d in trainval_ds]).long()
    counts_tv = torch.bincount(labels_tv, minlength=2).float()
    counts_tv[counts_tv == 0] = 1.0
    inv_freq_tv = (counts_tv.sum() / (2 * counts_tv)).to(DEVICE)
    final_criterion = torch.nn.CrossEntropyLoss(weight=inv_freq_tv)

    optimizer = torch.optim.AdamW(final_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler_final = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS, eta_min=MIN_LR)

    zero_f1_epochs = 0  # Counter for epochs with zero F1
    for ep in range(1, FINAL_EPOCHS + 1):
        train_loss = train_epoch(final_model, trainval_loader, optimizer, final_criterion, DEVICE)
        train_prob, train_y = infer_probs(final_model, trainval_loader, DEVICE)
        m = bin_metrics(train_y, train_prob, agg_thr)
        scheduler_final.step()
        logging.info(
            f"[TRAIN] Ep {ep:03d} | train {train_loss:.4f} | "
            f"F1 {m['f1']:.3f} P {m['prec']:.3f} R {m['rec']:.3f} Spec {m['spec']:.3f} "
            f"AUROC {m['auroc']:.3f} AUPRC {m['auprc']:.3f}"
        )
        
        if m['f1'] == 0.0:
            zero_f1_epochs += 1
        else:
            zero_f1_epochs = 0  # Reset counter if F1 is non-zero

        if zero_f1_epochs >= 70:
            logging.info(f"[TRAIN] Stopping early after {ep} epochs due to zero F1 for 70 consecutive epochs.")
            break

    # TEST eval (node-level)
    test_prob, test_y = infer_probs(final_model, test_loader, DEVICE)
    tm = bin_metrics(test_y, test_prob, agg_thr)
    logging.info(
        f"[TEST-NODES] thr={agg_thr:.3f} | P {tm['prec']:.3f} R {tm['rec']:.3f} "
        f"Spec {tm['spec']:.3f} F1 {tm['f1']:.3f} AUROC {tm['auroc']:.3f} AUPRC {tm['auprc']:.3f}"
    )
    
        # ───────── Save final reusable model ─────────
    final_ckpt_dir = ensure_dir(os.path.join(CHECKPOINTS_ROOT, model_name, gslug, f"H{hidden}_L{layers}"))
    final_ckpt_path = os.path.join(final_ckpt_dir, "final.pt")
    save_checkpoint(
        final_ckpt_path,
        final_model,
        meta=dict(
            model_name=model_name,
            graph_dir=graph_dir,
            hidden=hidden,
            layers=layers,
            in_ch=in_ch,
            threshold=agg_thr,
            training="trainval_retrain",
            test_pids=list(test_pids),
            log_dir=log_dir,
            masks_dir=masks_dir,
        ),
    )
    logging.info(f"[SAVE] Final model checkpoint -> {final_ckpt_path}")

    # Write hard masks for TEST and evaluate segmentation (if GT available)
    suffix = f"{model_name}_H{hidden}_L{layers}"
    write_masks_for_loader(final_model, test_loader, DEVICE, out_dir=masks_dir, threshold=agg_thr, name_suffix=suffix)

    seg = evaluate_segmentation(test_loader, masks_dir, iou_thresh=0.15, tau_mm=2.0)
    if seg:
        logging.info(
            "[TEST-SEG] "
            f"Dice {seg['dice']:.3f} IoU {seg['iou']:.3f} VS {seg['vol_sim']:.3f} | "
            f"sDSC@2mm {seg['surface_dice_2mm']:.3f} HD95 {seg['hd95']:.2f}mm ASSD {seg['assd']:.2f}mm | "
            f"Lesion P {seg['lesion_precision']:.3f} R {seg['lesion_recall']:.3f} F1 {seg['lesion_f1']:.3f} | "
            f"PQ {seg['PQ']:.3f} (DQ {seg['DQ']:.3f}, SQ {seg['SQ']:.3f}) | CTS {seg['CTS']:.3f} | "
            f"patients={seg['evaluated_patients']}"
        )
    else:
        logging.info("[TEST-SEG] Skipped (missing GT masks).")

    seg_defaults = dict(
        dice=float("nan"), iou=float("nan"), vol_sim=float("nan"),
        surface_dice_2mm=float("nan"), hd95=float("nan"), assd=float("nan"),
        lesion_precision=float("nan"), lesion_recall=float("nan"), lesion_f1=float("nan"),
        PQ=float("nan"), DQ=float("nan"), SQ=float("nan"),
        CTS=float("nan"), evaluated_patients=0
    )
    seg_safe = {**seg_defaults, **(seg or {})}

    out = dict(
        # node-level (classification)
        thr=agg_thr,
        prec=tm['prec'], rec=tm['rec'], spec=tm['spec'],
        f1=tm['f1'], auroc=tm['auroc'], auprc=tm['auprc'],
        # segmentation (test-set)
        dice=seg_safe['dice'], iou=seg_safe['iou'], vol_sim=seg_safe['vol_sim'],
        surface_dice_2mm=seg_safe['surface_dice_2mm'], hd95=seg_safe['hd95'], assd=seg_safe['assd'],
        lesion_precision=seg_safe['lesion_precision'], lesion_recall=seg_safe['lesion_recall'], lesion_f1=seg_safe['lesion_f1'],
        PQ=seg_safe['PQ'], DQ=seg_safe['DQ'], SQ=seg_safe['SQ'],
        CTS=seg_safe['CTS'], evaluated_patients=seg_safe['evaluated_patients'],
    )
    return out

# ───────── Sweep launcher ─────────
def main():
    ensure_dir("Results")
    # Prepare master CSV (removed 'acc')
    write_header = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "model", "graph_dir", "hidden", "layers",
                # node-level (classification)
                "thr", "prec", "rec", "spec", "f1", "auroc", "auprc",
                # segmentation (test-set)
                "dice", "iou", "vol_sim", "surface_dice_2mm", "hd95", "assd",
                "lesion_precision", "lesion_recall", "lesion_f1",
                "PQ", "DQ", "SQ", "CTS", "evaluated_patients"
            ])

    # Filter existing graph dirs
    graph_dirs = [gd for gd in GRAPH_DIR_OPTIONS if os.path.isdir(gd)]
    if not graph_dirs:
        print("No candidate GRAPH_DIRS found on disk. Populate them first.")
        return

    models: Dict[str, Type[torch.nn.Module]] = {
        "GCN": GCN,
        "GAT": GAT,
        "SAGE": SAGE,
    }
    hidden_list = [64, 128]
    layers_list = [4, 5]

    for model_name, model_cls in models.items():
        for graph_dir in graph_dirs:
            for hidden in hidden_list:
                for layers in layers_list:
                    print(f"\n>>> Running {model_name} | {graph_dir} | H{hidden} L{layers}")
                    metrics = run_experiment(model_name, model_cls, graph_dir, hidden, layers)
                    if metrics:
                        with open(RESULTS_CSV, "a", newline="") as f:
                            csv.writer(f).writerow([
                                model_name, graph_dir, hidden, layers,
                                # node-level (classification)
                                metrics["thr"], metrics["prec"], metrics["rec"],
                                metrics["spec"], metrics["f1"], metrics["auroc"], metrics["auprc"],
                                # segmentation (test-set)
                                metrics["dice"], metrics["iou"], metrics["vol_sim"], metrics["surface_dice_2mm"],
                                metrics["hd95"], metrics["assd"],
                                metrics["lesion_precision"], metrics["lesion_recall"], metrics["lesion_f1"],
                                metrics["PQ"], metrics["DQ"], metrics["SQ"], metrics["CTS"], metrics["evaluated_patients"],
                            ])

if __name__ == "__main__":
    main()