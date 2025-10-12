import os
import numpy as np
import SimpleITK as sitk
from skimage.segmentation import slic
from tqdm import tqdm

from utils.preprocessing import resample_image, relabel_components, preprocess_image
from utils.metrics import overlap_metrics, hd95_assd, surface_dice_at_tolerance


def clustering(patient_id: str,
               min_lesion_vox: int = 10,
               min_fraction: float = 0.1,
               n_segments: int = 1600,
               compactness: float = 0.1,
               slic_zero: bool = False,
               use_two_images: bool = False,
               sigma: float = 0.0,
               save_prefix: str = "default",
               target_sv_vol: int = 150,
               min_segments: int = 200,
               max_segments: int = 10000
               ):
    num = int(patient_id.split('_')[1])

    # Paths
    t1_path     = f"Dataset/Images/T1W-TSE/{patient_id}.nii.gz"
    t2_path     = f"Dataset/Images/STIR/{patient_id}.nii.gz"
    lbl_path    = f"Dataset/Masks/BOT_{num:03d}.nii.gz"
    lesion_path = f"Dataset/Labels/{patient_id}.nii.gz"
    base_res    = "Results/Supervoxels"
    res_path = os.path.join(base_res, save_prefix)
    os.makedirs(res_path, exist_ok=True)

    # Read images
    t1 = sitk.ReadImage(t1_path)
    t2 = sitk.ReadImage(t2_path)
    lbl = sitk.ReadImage(lbl_path)
    lesion = sitk.ReadImage(lesion_path)

    # Define isotropic spacing
    target_spacing = [1.0, 1.0, 1.0]

    # Resample images
    t1,_ = resample_image(t1, target_spacing) 
    t2 = sitk.Resample(t2, t1, sitk.Transform(), sitk.sitkLinear, 0.0, t2.GetPixelID())
    lbl = sitk.Resample(lbl, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, lbl.GetPixelID())
    lesion = sitk.Resample(lesion, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, lesion.GetPixelID())
    lbl = sitk.Cast(lbl, sitk.sitkUInt8)
    
    # Preprocess images
    t1 = preprocess_image(t1)
    t2 = preprocess_image(t2)

    # Compute connected spine components
    connected_components = sitk.ConnectedComponent(lbl)
    lbl_img, total_vol = relabel_components(connected_components)

    # Convert to arrays
    t1_arr    = sitk.GetArrayFromImage(sitk.Mask(t1, lbl_img))
    t2_arr    = sitk.GetArrayFromImage(sitk.Mask(t2, lbl_img))
    lbl_arr   = sitk.GetArrayFromImage(lbl_img) > 0 # Binary mask
    cmp_arr   = sitk.GetArrayFromImage(lbl_img) # Connected components
    lesion_arr= sitk.GetArrayFromImage(lesion) > 0

    # ==================== Supervoxel segmentation ====================
    if use_two_images:
        img_for_slic = np.stack([t1_arr, t2_arr], axis=-1)
        channel_axis = -1
    else:
        img_for_slic = t1_arr
        channel_axis = None
    
    if target_sv_vol is not None:
        n_segments = int(total_vol / target_sv_vol)
        n_segments = max(min_segments, min(n_segments, max_segments))

    print(f"Running SLIC: n_segments={n_segments}, compactness={compactness}...")
    supervoxels = slic(
        img_for_slic,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        mask=lbl_arr,
        channel_axis=channel_axis,
        start_label=1,
        slic_zero=slic_zero,
        enforce_connectivity=True
    )
    num_nodes  = int(supervoxels.max())
    print(f"Generated {num_nodes} supervoxels\n")

    # Basic sanity check
    sh_t1, sh_t2, sh_sv = t1_arr.shape, t2_arr.shape, supervoxels.shape
    if not (sh_t1 == sh_t2 == sh_sv):
        raise RuntimeError(f"Shape mismatch after alignment: T1{sh_t1}, T2{sh_t2}, SV{sh_sv}")

    # Save supervoxels
    supervox_img = sitk.GetImageFromArray(supervoxels.astype(np.int32))
    supervox_img.CopyInformation(t1)
    sitk.WriteImage(supervox_img, os.path.join(res_path, f'supervoxels_{num}.nii.gz'))

    # ===================== Label Extraction =============================
    sv_labels = np.zeros(num_nodes, dtype=np.uint8)
    sv_comps = np.zeros(num_nodes, dtype=np.uint8)
    sv_centroids = np.zeros((num_nodes, 3), dtype=np.float32)

    for lab in tqdm(range(1, num_nodes+1), desc="Extracting supervoxel properties"):
        mask = (supervoxels == lab)
        if not mask.any():
            continue

        # lesion label
        region_size  = mask.sum()
        lesion_count = int(lesion_arr[mask].sum())
        if lesion_count >= min_lesion_vox and (lesion_count / region_size) >= min_fraction:
            sv_labels[lab-1] = 1

        # connected component label
        flat_idx = mask.argmax()
        z, y, x = np.unravel_index(flat_idx, mask.shape)
        sv_comps[lab-1] = cmp_arr[z, y, x]

        # centroid coordinates
        z_idx, y_idx, x_idx = np.nonzero(mask)
        sv_centroids[lab-1] = [z_idx.mean(), y_idx.mean(), x_idx.mean()]
    
    # ========= Reconstruct lesion mask from supervoxels =========
    # Map label->class once, then index the whole volume in one shot
    sv_labels_map = np.zeros(num_nodes + 1, dtype=np.uint8)  # 0 for background
    sv_labels_map[1:] = sv_labels                            # 1..num_nodes

    recon_mask_arr = (sv_labels_map[supervoxels] == 1)       # boolean mask

    # Save reconstructed mask (NIfTI)
    recon_mask_img = sitk.GetImageFromArray(recon_mask_arr.astype(np.uint8))
    recon_mask_img.CopyInformation(t1)  # same grid/spacing/origin
    sitk.WriteImage(recon_mask_img, os.path.join(res_path, f'recon_mask_{num}.nii.gz'))
    
    # ========= Metrics vs. ground truth lesion =========
    gt_img = sitk.GetImageFromArray(lesion_arr.astype(np.uint8))
    gt_img.CopyInformation(t1)
    pred_img = recon_mask_img

    dice, iou, vs = overlap_metrics(gt_img, pred_img)
    hd95, assd    = hd95_assd(gt_img, pred_img)
    sd_1mm        = surface_dice_at_tolerance(gt_img, pred_img, tau_mm=1.0)
    sd_2mm        = surface_dice_at_tolerance(gt_img, pred_img, tau_mm=2.0)

    # Relative Volume Difference (RVD) in %
    gt_vol   = float(sitk.GetArrayFromImage(gt_img).sum())
    pred_vol = float(sitk.GetArrayFromImage(pred_img).sum())
    rvd_pct  = 0.0 if gt_vol == 0 else 100.0 * (pred_vol - gt_vol) / gt_vol

    # Results string
    results_str = (
        f"Patient {patient_id}\n"
        f"Dice: {dice:.4f} | IoU: {iou:.4f} | VolSimilarity: {vs:.4f}\n"
        f"RVD: {rvd_pct:+.2f}% | HD95: {hd95:.2f} mm | ASSD: {assd:.2f} mm\n"
        f"SurfaceDice@1mm: {sd_1mm:.3f} | SurfaceDice@2mm: {sd_2mm:.3f}\n"
        "------------------------------------------------------\n"
    )

    # Print to console
    print("===== Reconstruction metrics (supervoxel ceiling) =====")
    print(results_str)

    # Append to a text file (one file per experiment)
    log_path = os.path.join(res_path, "segmentation_metrics.txt")
    with open(log_path, "a") as f:
        f.write(results_str)

    print(f"Finished extracting supervoxel properties\n")

    return supervoxels, t1_arr, t2_arr, sv_labels, sv_comps, sv_centroids