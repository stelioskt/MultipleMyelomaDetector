import os
import SimpleITK as sitk
import numpy as np


def load_label_volume(path: str):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)  # [Z, Y, X]
    return arr, img

def save_like(ref_img, array, out_path, dtype=np.uint8):
    out = sitk.GetImageFromArray(array.astype(dtype))
    out.CopyInformation(ref_img)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sitk.WriteImage(out, out_path)

def paint_volume_from_nodes(label_volume, sv_ids_tensor, node_values, out_dtype=np.uint8):
    """
    Vectorized paint-back using a LUT (sv_id -> value).
    node_values must already be in the scale/dtype you want (e.g., 0/1 or 0..255).
    """
    sv_ids = sv_ids_tensor.detach().cpu().numpy()
    max_id = int(label_volume.max())
    lut = np.zeros(max_id + 1, dtype=out_dtype)
    lut[sv_ids] = node_values.astype(out_dtype)
    return lut[label_volume]  # [Z, Y, X]

def compute_supervoxel_path(patient_id: str):
    """
    Derive the path to the saved supervoxel NIfTI from patient_id.
    Tries Results/supervoxels_<num>.nii.gz and Results/supervoxels_<num:03d>.nii.gz
    where <num> is the trailing integer in patient_id (e.g., Patient_12 -> 12).
    """
    try:
        num = int(patient_id.split('_')[-1])
    except Exception:
        return None
    
    path = os.path.join("Results/Supervoxels", f"supervoxels_{num}.nii.gz")
    if os.path.exists(path):
        return path
    
    return None