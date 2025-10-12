import glob
import os
import logging
import random
from typing import List, Optional, Tuple, Dict
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from tqdm import tqdm
from utils.metrics import (
    overlap_metrics,               # Dice, IoU, Volume Similarity
    hd95_assd,                     # HD95, ASSD
    surface_dice_at_tolerance,     # Surface Dice @ τ mm
    lesion_level_metrics,          # lesion-level Precision/Recall/F1
    panoptic_quality,              # PQ, DQ, SQ
    contact_threshold_score,       # CTS
)

from utils.reconstruct import compute_supervoxel_path, load_label_volume, save_like, paint_volume_from_nodes
from utils.preprocessing import resample_image, relabel_components

# ------------- Configuration -------------
GT_LABELS_DIR = "Dataset/Labels"
CLIP_NORM = 5.0
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# ----------------- Helpers -----------------
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_quintiles(patient_id: str) -> np.ndarray:
    """
    Load and return the quintile features for a given patient ID.
    """
    num = int(patient_id.split('_')[1])

    t1_path        = f"Dataset/Images/T1W-TSE/{patient_id}.nii.gz"
    t2_path        = f"Dataset/Images/STIR/{patient_id}.nii.gz"
    lbl_path       = f"Dataset/Masks/BOT_{num:03d}.nii.gz"
    sv_path        = f"Results/Supervoxels/supervoxels_{num}.nii.gz"

    t1 = sitk.ReadImage(t1_path)
    t2 = sitk.ReadImage(t2_path)
    lbl = sitk.ReadImage(lbl_path)
    supervoxels = sitk.ReadImage(sv_path)
    
    target_spacing = [1.0, 1.0, 1.0]
    
    t1,_ = resample_image(t1, target_spacing) 
    t2 = sitk.Resample(t2, t1, sitk.Transform(), sitk.sitkLinear, 0.0, t2.GetPixelID())
    lbl = sitk.Resample(lbl, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, lbl.GetPixelID())
    lbl = sitk.Cast(lbl, sitk.sitkUInt8)
    
    connected_components = sitk.ConnectedComponent(lbl)
    lbl, _ = relabel_components(connected_components)

    t1_arr = sitk.GetArrayFromImage(sitk.Mask(t1, lbl)).astype(np.float32)
    t2_arr = sitk.GetArrayFromImage(sitk.Mask(t2, lbl)).astype(np.float32)
    supervoxels = sitk.GetArrayFromImage(supervoxels).astype(np.int32)

    def compute_quintiles(vol, mask):
        """Return the five 20%-increments over vol[mask]."""
        return np.percentile(vol[mask], [20, 40, 60, 80, 100])

    N = int(supervoxels.max())
    base_feat = np.zeros((N, 10), dtype=np.float32)
    for lab in tqdm(range(1, N + 1), desc="Extracting node features"):
        mask = (supervoxels == lab)
        if not mask.any():
            continue

        q1 = compute_quintiles(t1_arr, mask)
        q2 = compute_quintiles(t2_arr, mask)
        base_feat[lab - 1] = np.hstack([q1, q2])

    return base_feat

def find_gt_mask_path(pid: str) -> Optional[str]:
    """
    Resolve ground-truth mask path for a patient id.
    Expects: Dataset/Labels/<pid>.nii.gz
    """
    cand = os.path.join(GT_LABELS_DIR, f"{pid}.nii.gz")
    return cand if os.path.isfile(cand) else None

# ----------------- Data splits -----------------
def by_pids(dataset: List[torch.Tensor], keep_pids: List[str]) -> Dataset:
    keep = set(keep_pids)
    return [d for d in dataset if d.pid in keep]  # type: ignore


def patient_holdout_and_cv(
    dataset: List[torch.Tensor],
    test_ratio: float,
    folds: int,
    fixed_test_pids: Optional[List[str]] = None
) -> Tuple[List[str], List[Tuple[List[str], List[str]]]]:
    pids = np.array([d.pid for d in dataset])  # type: ignore
    uniq = np.unique(pids)

    if fixed_test_pids:
        fixed = np.array(sorted(set(fixed_test_pids)))
        test_pids = sorted([pid for pid in uniq if pid in fixed])
        if len(test_pids) < len(fixed):
            missing = sorted(set(fixed) - set(test_pids))
            logging.warning(f"[SPLIT] Some fixed test patients not found in dataset: {missing}")
        trainval_pids = sorted([pid for pid in uniq if pid not in test_pids])
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=SEED)
        tr_idx, te_idx = next(gss.split(uniq, groups=uniq))
        trainval_pids = list(uniq[tr_idx])
        test_pids = list(uniq[te_idx])

    # K-fold over train+val patients
    gkf = GroupKFold(n_splits=min(folds, max(2, len(trainval_pids))))
    cv_folds = []
    tv = np.array(trainval_pids)
    for tr_ids, va_ids in gkf.split(tv, groups=tv):
        tr_p = list(tv[tr_ids])
        va_p = list(tv[va_ids])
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
def write_masks_for_loader(model, loader, device, out_dir, threshold=0.5, name_suffix=""):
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
            hard_fname = f"{patient_id}__{name_suffix}_mask.nii.gz" if name_suffix else f"{patient_id}_mask.nii.gz"
            prob_fname = f"{patient_id}__{name_suffix}_prob.nii.gz" if name_suffix else f"{patient_id}_prob.nii.gz"

            # Hard mask (0/1)
            hard_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, y_g, out_dtype=np.uint8)
            save_like(lbl_img, hard_vol, os.path.join(out_dir, hard_fname), dtype=np.uint8)

            # Probability mask (0..255)
            prob_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, p_byte, out_dtype=np.uint8)
            save_like(lbl_img, prob_vol, os.path.join(out_dir, prob_fname), dtype=np.uint8)


# -------------- Evaluate Segmentation --------------
def evaluate_segmentation(test_loader: DataLoader, masks_dir: str,
                          iou_thresh: float = 0.15, tau_mm: float = 2.0) -> Dict[str, float]:
    """
    Loads each patient's predicted mask from masks_dir and the GT mask via find_gt_mask_path(pid),
    computes per-patient metrics, returns mean across patients.
    """
    pids = []
    for batch in test_loader:
        if hasattr(batch, "pid"):
            pids.extend(list(batch.pid))
        else:
            G = batch.ptr.numel() - 1
            pids.extend([f"graph_{i}" for i in range(G)])

    if not pids:
        logging.warning("[EVAL] No patient ids found in test loader.")
        return {}

    vox_dice, vox_iou, vox_vs = [], [], []
    surf_dice, hd95s, assds = [], [], []
    les_prec, les_rec, les_f1 = [], [], []
    pqs, dqs, sqs = [], [], []
    cts_list = []

    found = 0
    for pid in pids:
        # predicted mask file
        cand1 = glob.glob(os.path.join(masks_dir, f"{pid}__*_mask.nii.gz"))
        cand2 = glob.glob(os.path.join(masks_dir, f"{pid}_mask.nii.gz"))
        pred_path = cand1[0] if cand1 else (cand2[0] if cand2 else None)
        gt_path = find_gt_mask_path(pid)

        if not pred_path or not gt_path:
            logging.warning(f"[EVAL] Missing pred or GT for {pid}. pred={pred_path}, gt={gt_path}")
            continue

        pr_img = sitk.ReadImage(pred_path)
        gt_img = sitk.ReadImage(gt_path)

        # Align GT geometry to pred if needed
        if (gt_img.GetSpacing() != pr_img.GetSpacing() or
            gt_img.GetSize()    != pr_img.GetSize() or
            gt_img.GetOrigin()  != pr_img.GetOrigin() or
            gt_img.GetDirection()!= pr_img.GetDirection()):
            gt_img = sitk.Resample(gt_img, pr_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

        d, i, v = overlap_metrics(gt_img, pr_img)
        vox_dice.append(d); vox_iou.append(i); vox_vs.append(v)

        sd = surface_dice_at_tolerance(gt_img, pr_img, tau_mm=tau_mm)
        hd, asd = hd95_assd(gt_img, pr_img)
        surf_dice.append(sd); hd95s.append(hd); assds.append(asd)

        les = lesion_level_metrics(gt_img, pr_img, iou_thresh=iou_thresh)
        les_prec.append(les["precision"]); les_rec.append(les["recall"]); les_f1.append(les["f1"])

        pq = panoptic_quality(gt_img, pr_img, iou_thresh=iou_thresh)
        pqs.append(pq["PQ"]); dqs.append(pq["DQ"]); sqs.append(pq["SQ"])

        cts = contact_threshold_score(gt_img, pr_img, iou_thresh=iou_thresh)
        cts_list.append(cts["CTS"])

        found += 1

    if found == 0:
        logging.warning("[EVAL] No patients had both GT and predicted masks; segmentation metrics skipped.")
        return {}

    def mean(x): return float(np.nanmean(x)) if len(x) else float("nan")

    return dict(
        dice=mean(vox_dice), iou=mean(vox_iou), vol_sim=mean(vox_vs),
        surface_dice_2mm=mean(surf_dice), hd95=mean(hd95s), assd=mean(assds),
        lesion_precision=mean(les_prec), lesion_recall=mean(les_rec), lesion_f1=mean(les_f1),
        PQ=mean(pqs), DQ=mean(dqs), SQ=mean(sqs),
        CTS=mean(cts_list),
        evaluated_patients=found
    )