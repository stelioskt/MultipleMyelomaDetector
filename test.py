import os
import glob
from typing import List, Optional
import numpy as np
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from utils.utils import bin_metrics, by_pids, evaluate_segmentation, write_masks_for_loader
from train_cases import ensure_dir, load_checkpoint
import torch

CHECKPOINTS_ROOT = "Results/GCN_models"
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")


@torch.no_grad()
def evaluate_patients(
    ckpt_path: str,
    graph_dir: Optional[str] = None,
    patient_ids: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    write_masks: bool = False,
    masks_out_dir: Optional[str] = None,
    iou_thresh: float = 0.2,
    tau_mm: float = 2.0,
):
    """
    Loads a saved model and prints metrics for specific patients.
    - ckpt_path: path to Results/GCN_models/.../final.pt (or any checkpoint saved with save_checkpoint)
    - graph_dir: if None, use the one recorded in the checkpoint metadata
    - patient_ids: if None, evaluate all patients in graph_dir
    - threshold: if None, use the OOF-optimized threshold stored in the checkpoint
    - write_masks: if True, write hard masks for only these patients to masks_out_dir
    """
    # Load model + meta
    model, meta = load_checkpoint(ckpt_path)
    graph_dir = graph_dir or meta["graph_dir"]
    thr = float(threshold if threshold is not None else meta.get("threshold", 0.5))

    # Load graphs
    graph_files = sorted(glob.glob(os.path.join(graph_dir, "*.pt")))
    if not graph_files:
        print(f"[EVAL-PATS] No .pt graphs in {graph_dir}")
        return

    dataset = [torch.load(f, weights_only=False) for f in graph_files]
    if patient_ids:
        dataset = by_pids(dataset, patient_ids)

    if not dataset:
        print("[EVAL-PATS] No matching patients found.")
        return

    loader = DataLoader(dataset, batch_size=4, shuffle=False) # type: ignore

    # Node-level inference (collect per-patient)
    model.eval()
    per_patient = {}  # pid -> dict of arrays
    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch.x, batch.edge_index)
        p = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        y = batch.y.detach().cpu().numpy()

        # split by graphs in the batch
        ptr = batch.ptr.cpu().numpy()
        pids = list(batch.pid) if hasattr(batch, "pid") else [f"graph_{i}" for i in range(len(ptr)-1)]
        for g, pid in enumerate(pids):
            s, e = ptr[g], ptr[g+1]
            pp = p[s:e]
            yy = y[s:e]
            info = per_patient.setdefault(pid, dict(prob=[], y=[]))
            info["prob"].append(pp)
            info["y"].append(yy)

    # Compute metrics per patient
    def _cat(x): return np.concatenate(x) if len(x) and isinstance(x[0], np.ndarray) else np.array([])
    patient_metrics = {}
    for pid, info in per_patient.items():
        y_true = _cat(info["y"])
        y_prob = _cat(info["prob"])
        if y_true.size == 0:
            continue
        m = bin_metrics(y_true, y_prob, thr)
        patient_metrics[pid] = m

    # Print node-level metrics
    print("\n=== Node-level metrics (per patient) ===")
    if not patient_metrics:
        print("No patients had node labels.")
    else:
        for pid, m in sorted(patient_metrics.items()):
            print(f"{pid:>20} | thr={thr:.3f} | P {m['prec']:.3f} R {m['rec']:.3f} "
                  f"Spec {m['spec']:.3f} F1 {m['f1']:.3f} AUROC {m['auroc']:.3f} AUPRC {m['auprc']:.3f}")

    # Optional: write masks for just these patients
    if write_masks:
        masks_dir = masks_out_dir or ensure_dir(os.path.join(CHECKPOINTS_ROOT, "EvalMasks"))
        # Make a tiny loader with only these graphs
        small_loader = DataLoader(dataset, batch_size=4, shuffle=False) # type: ignore
        write_masks_for_loader(
            model, small_loader, DEVICE, out_dir=masks_dir, threshold=thr,
            name_suffix=os.path.basename(os.path.dirname(ckpt_path)) or "model"
        )
        print(f"\n[WRITE] Masks saved to: {masks_dir}")

    # Segmentation metrics (if GT + predicted masks exist)
    # We reuse evaluate_segmentation but restrict to these patients and masks_dir if provided/known.
    # Find masks_dir to read from: prefer user-provided, then checkpoint's training masks_dir.
    masks_dir_for_eval = masks_out_dir or meta.get("masks_dir", None)
    if masks_dir_for_eval and os.path.isdir(masks_dir_for_eval):
        # Create a loader again (we only need pids)
        small_loader = DataLoader(dataset, batch_size=4, shuffle=False) # type: ignore
        seg = evaluate_segmentation(small_loader, masks_dir_for_eval, iou_thresh=iou_thresh, tau_mm=tau_mm) # type: ignore
        if seg:
            print("\n=== Segmentation metrics (aggregated over requested patients with GT) ===")
            print(
                f"Dice {seg['dice']:.3f} | IoU {seg['iou']:.3f} | VS {seg['vol_sim']:.3f}\n"
                f"sDSC@2mm {seg['surface_dice_2mm']:.3f} | HD95 {seg['hd95']:.2f} mm | ASSD {seg['assd']:.2f} mm\n"
                f"Lesion P {seg['lesion_precision']:.3f} | R {seg['lesion_recall']:.3f} | F1 {seg['lesion_f1']:.3f}\n"
                f"PQ {seg['PQ']:.3f} (DQ {seg['DQ']:.3f}, SQ {seg['SQ']:.3f}) | CTS {seg['CTS']:.3f} | "
                f"patients={seg['evaluated_patients']}"
            )
        else:
            print("\n[SEG] Skipped: missing predicted masks or GT for the requested patients.")
    else:
        print("\n[SEG] Provide masks_out_dir (and set write_masks=True) or point to an existing masks dir to compute segmentation metrics.")


# Example: path to a saved model (created by run_experiment)
ckpt = "Results/Models/SAGE/Graphs/H64_L5/final.pt"

# Just node-level metrics for 3 patients
evaluate_patients(ckpt, patient_ids=["Patient_11", "Patient_25", "Patient_86", "Patient_139"])