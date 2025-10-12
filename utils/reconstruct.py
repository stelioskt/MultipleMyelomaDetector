import os
import SimpleITK as sitk
import numpy as np
import torch


def load_label_volume(path: str):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)  # [Z, Y, X]
    return arr, img

def save_like(ref_img, array, out_path, dtype=np.uint8):
    out = sitk.GetImageFromArray(array.astype(dtype))
    out.CopyInformation(ref_img)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sitk.WriteImage(out, out_path)

def paint_volume_from_nodes(lbl_arr: np.ndarray, sv_ids: np.ndarray, node_values: np.ndarray, out_dtype=np.uint8) -> np.ndarray:
    """
    Map per-supervoxel values back into a 3D volume by label look-up.

    - lbl_arr: integer label map. 0 = background, 1..max_id = supervoxels
    - sv_ids: 1D array of label IDs (must match labels present in lbl_arr)
    - node_values: 1D array of values aligned with sv_ids
    """
    if isinstance(sv_ids, torch.Tensor):
        sv_ids = sv_ids.detach().cpu().numpy()
    else:
        sv_ids = np.asarray(sv_ids)
    sv_ids = sv_ids.astype(np.int64).ravel()
    node_values = np.asarray(node_values).ravel()

    if sv_ids.shape[0] != node_values.shape[0]:
        raise ValueError(f"sv_ids length ({sv_ids.shape[0]}) != node_values length ({node_values.shape[0]})")

    max_lbl = int(np.max(lbl_arr))
    if max_lbl < 0:
        raise ValueError("Label volume has no positive labels.")

    # Allocate LUT with +1 to allow indexing at max_lbl (labels are 0..max_lbl)
    lut = np.zeros(max_lbl + 1, dtype=node_values.dtype)

    # Filter out any sv_ids that don't exist in the volume (robustness)
    valid_mask = (sv_ids >= 0) & (sv_ids <= max_lbl)
    if not np.all(valid_mask):
        missing = sv_ids[~valid_mask]
        sv_ids = sv_ids[valid_mask]
        node_values = node_values[valid_mask]

    # Assign per-label values into LUT, then index the whole volume
    lut[sv_ids] = node_values.astype(lut.dtype, copy=False)

    # Paint: look up each voxel's label in LUT
    out = lut[np.asarray(lbl_arr, dtype=np.int64)]
    return out.astype(out_dtype, copy=False)


def compute_supervoxel_path(patient_id: str, initial: bool = False) -> str | None:
    """
    Derive the path to the saved supervoxel NIfTI from patient_id.
    Tries Results/supervoxels_<num>.nii.gz and Results/supervoxels_<num:03d>.nii.gz
    where <num> is the trailing integer in patient_id (e.g., Patient_12 -> 12).
    """
    try:
        num = int(patient_id.split('_')[-1])
    except Exception:
        return None
    
    if initial:
        path = os.path.join("Results/Supervoxels/initial", f"supervoxels_{num}.nii.gz")
    else:
        path = os.path.join("Results/Supervoxels", f"supervoxels_{num}.nii.gz")
    if os.path.exists(path):
        return path
    
    return None