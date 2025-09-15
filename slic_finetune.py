import csv
import os
import numpy as np
import SimpleITK as sitk

from clustering import clustering
from utils.metrics import overlap_metrics, hd95_assd, surface_dice_at_tolerance

def run_experiments(patients):
    # Only sweep target supervoxel volume (mm³)
    TARGET_SV_VOL = [60, 100, 150, 200]

    csv_path = os.path.join("Results", "Supervoxels", "grid_results.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "config","patient_id","target_sv_mm3","num_supervoxels",
            "dice","iou","vol_similarity","rvd_pct",
            "hd95_mm","assd_mm","surf_dice_1mm","surf_dice_2mm"
        ])

        for vt in TARGET_SV_VOL:
            cfg = f"vt{vt}"
            print(f"\n=== Running config: {cfg} ===")

            for pid in patients:
                # Run clustering with target supervoxel volume
                supervoxels, t1_arr, t2_arr, sv_labels, sv_comps, sv_centroids = clustering(
                    pid, target_sv_vol=vt, save_prefix=cfg
                )

                num_nodes = int(np.max(supervoxels))

                # Reload outputs to compute metrics
                num = int(pid.split('_')[1])
                res_dir = os.path.join("Results", "Supervoxels", cfg)
                recon_mask_img = sitk.ReadImage(os.path.join(res_dir, f"recon_mask_{num}.nii.gz"))
                lesion_img     = sitk.ReadImage(f"Dataset/Labels/{pid}.nii.gz")
                lesion_img     = sitk.Resample(lesion_img, recon_mask_img, sitk.Transform(),
                                               sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8)

                dice, iou, vs = overlap_metrics(lesion_img, recon_mask_img)
                hd95, assd    = hd95_assd(lesion_img, recon_mask_img)
                sd1           = surface_dice_at_tolerance(lesion_img, recon_mask_img, tau_mm=1.0)
                sd2           = surface_dice_at_tolerance(lesion_img, recon_mask_img, tau_mm=2.0)

                gt_vol   = float(sitk.GetArrayFromImage(lesion_img).sum())
                pred_vol = float(sitk.GetArrayFromImage(recon_mask_img).sum())
                rvd_pct  = 0.0 if gt_vol == 0 else 100.0 * (pred_vol - gt_vol) / gt_vol

                w.writerow([cfg, pid, vt, num_nodes,
                            f"{dice:.6f}", f"{iou:.6f}", f"{vs:.6f}",
                            f"{rvd_pct:.6f}", f"{hd95:.6f}", f"{assd:.6f}",
                            f"{sd1:.6f}", f"{sd2:.6f}"])
                f.flush()

if __name__ == "__main__":
    dev_patients = ["Patient_1", "Patient_2", "Patient_3", "Patient_20", "Patient_77", "Patient_86", "Patient_106", "Patient_140"]
    run_experiments(dev_patients)