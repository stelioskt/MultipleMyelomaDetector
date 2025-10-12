# Multiple Myeloma Detector

Graph-based multiple myeloma lesion detection pipeline that converts paired whole-spine MRI volumes into supervoxel graphs, extracts radiomic descriptors, and trains graph neural networks to classify individual supervoxels as lesion or background. The repository bundles everything needed to move from raw NIfTI scans to trained PyTorch Geometric models and volumetric lesion masks.

## Key Features
- **Supervoxel graph construction** – `clustering.py` segments each spine into supervoxels, recovers component labels, and logs the reconstruction ceiling.
- **Radiomics + Intensity quintiles** – `feature_extraction.py` and `utils/utils.py:load_quintiles` derive per-node descriptors from T1W-TSE & STIR volumes.
- **Automated feature selection** – `feature_selection.py` runs variance filtering, scaling, and elastic-net selection, persisting the transformers for reuse.
- **Graph neural models** – `models.py` implements GCN, GATv2, and GraphSAGE backbones with Jumping Knowledge, residuals, and structural dropout.
- **Full training workflow** – `pipeline.py`, `train_cases.py`, `train_simple.py`, and `test.py` cover data preparation, cross-validation, grid search, and evaluation.

## Repository Layout
- `Dataset/` – Expected data root (see structure below).
- `Results/` – Auto-created outputs: features, graphs, logs, checkpoints, metrics.
- `pipeline.py` – End-to-end feature extraction → selection → graph creation.
- `train_cases.py` – Cross-validated experiments (multiple models / graph folders).
- `train_simple.py` – Lightweight baseline training loop.
- `test.py` – Evaluate a saved checkpoint on selected patients, optionally export masks.
- `utils/` – Shared utilities for preprocessing, metrics, reconstruction, etc.

## Prerequisites
1. **Python** ≥ 3.10.
2. **System packages** for compiling PyTorch Geometric extensions (e.g., `build-essential`, `python3-dev` on Ubuntu). See `build.sh` for a full setup example.
3. **GPU** strongly recommended. CPU execution is supported but slow.
4. **Python dependencies** (installed into a virtual environment):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   > `pyradiomics` is installed from a Git source; ensure network access or vendor the wheel if needed.

## Expected Dataset Structure
Place NIfTI volumes inside `Dataset/` with the following layout:
```
Dataset/
├── Images/
│   ├── T1W-TSE/Patient_<ID>.nii.gz
│   └── STIR/Patient_<ID>.nii.gz
├── Masks/BOT_<NUM>.nii.gz          # spine mask used to limit SLIC
└── Labels/Patient_<ID>.nii.gz     # lesion ground-truth for supervision
```
- `<NUM>` uses zero-padded patient numbers (e.g., `Patient_20`, `BOT_020.nii.gz`).
- All volumes are resampled to 1 mm isotropic spacing during preprocessing.

## End-to-End Pipeline
1. **Integrity check & supervoxels**
   ```bash
   python pipeline.py
   ```
   - Runs `utils/check.py` to report missing files.
   - Executes `clustering.clustering` per patient, writing:
     - `Results/Supervoxels/<prefix>/supervoxels_<ID>.nii.gz`
     - `Results/Supervoxels/<prefix>/segmentation_metrics.txt` with SLIC ceilings.
     - `Results/Features/<PID>_*` arrays (radiomics, labels, components, centroids).

2. **Global feature selection**
   - `pipeline.py` stacks all node features, fits variance filtering + elastic-net, and stores artifacts in `Results/Models` (`var_thresh.pkl`, `scaler.pkl`, `selector.pkl`, coefficient plot, selected indices).

3. **Graph assembly**
   - Cleaned features are combined (radiomics and optional quintiles) and pushed through `graph.build_graph`, producing PyTorch Geometric `Data` objects in `Results/Graphs/<PID>.pt`.

> Re-run individual steps by calling `save_patient_features()`, `run_feature_selection()`, or `build_graphs()` from `pipeline.py`. Set `radiomics=True` / `quintile=True` to control feature sources.

## Training
### Quick Baseline
```bash
python train_simple.py
```
- Uses `Dataset/Graphs` (override `GRAPH_DIR`) and trains a `GCN` with configurable `HIDDEN`, `LAYERS`, and class-balanced loss.
- Performs 5-fold CV + held-out test split, then retrains on train+val and evaluates on the test set.
- Outputs:
  - `Results/Logs/train.log`, `cv_summary.csv`, `per_epoch_val.csv`
  - Fold checkpoints (`Results/Logs/best_fold_<k>.pt`)

### Experiment Runner
```bash
python train_cases.py
```
- Iterates over entries in `GRAPH_DIR_OPTIONS`, model families (GCN/GAT/SAGE), and hidden/layer combinations you configure inside the script.
- Supports fixed test cohorts (`FIXED_TEST_PATIENT_IDS`) for reproducibility.
- Saves:
  - Logs under `Results/Logs/<Model>/<GraphSlug>/H<h>_L<l>/`
  - Best fold checkpoints + final model in `Results/Models/...`
  - Predicted masks in `Results/Masks/...`
  - Aggregate CSV results in `Results/search_results.csv`

Both training scripts expose hyperparameters at the top—adjust seeds, scheduler settings, patience, and thresholds as needed.

## Evaluation & Mask Export
Use `test.py` to load a checkpoint produced by `train_cases.py` or `train_simple.py`:
```bash
python test.py
```
or programmatically:
```python
from test import evaluate_patients
evaluate_patients(
    ckpt_path="Results/Models/GCN/.../final.pt",
    patient_ids=["Patient_011", "Patient_020"],
    threshold=0.42,
    write_masks=True,
    masks_out_dir="Results/Masks/Eval",
)
```
- Reports node classification metrics per patient.
- Optionally writes hard/probability masks back into NIfTI space using stored supervoxel metadata.
- If ground-truth labels exist, segmentation metrics (Dice, surface Dice@2 mm, HD95, lesion-level F1, PQ, CTS) are aggregated automatically.

## Utilities & Supporting Scripts
- `feature_finetune.py`, `slic_finetune.py` – Experiment templates for tuning radiomics and SLIC parameters.
- `graph_stats.py` – Graph diagnostics and visualizations.
- `utils.check.py` - Checks the integrity of the dataset structure and reports patients with missing files (T1, T2, vertebrae mask, label).

## Tips & Troubleshooting
- **Large memory usage** – Supervoxel extraction can produce 10k+ nodes; monitor RAM and adjust `target_sv_vol`, `min_segments`, or `max_segments` in `clustering.py`.
- **Radiomics runtime** – `pyradiomics` is CPU-bound; expect several minutes per patient. Parallelize externally if needed.
- **Graph imbalance** – Lesion nodes are sparse. Class weighting is handled automatically, but you can modify `THRESHOLD_MODE` or `TARGET_SENS` for different operating points.
- **Reproducibility** – Seeds and deterministic flags are set globally (`utils/utils.py:set_seeds`). Disable deterministic algorithms if you hit backend constraints.

## Citation
If you build on this work, please cite the repository and the original datasets used to curate the multiple myeloma cohort. Add your institutional citation here once available.
