import SimpleITK as sitk
import numpy as np


def overlap_metrics(gt_img, pred_img):
    """Dice, Jaccard(IoU), Volume Similarity using SimpleITK."""
    f = sitk.LabelOverlapMeasuresImageFilter()
    f.Execute(gt_img, pred_img)
    dice = f.GetDiceCoefficient()                      # [0,1]
    iou  = f.GetJaccardCoefficient()                   # [0,1]
    vs   = f.GetVolumeSimilarity()                     # 0 is perfect, ± means over/under
    return dice, iou, vs

def surface_distances(gt_img, pred_img, use_spacing=True):
    """
    Symmetric surface distances (in mm if spacing is set).
    Returns arrays of distances (pred→gt and gt→pred), their union, and spacing tuple.
    """
    # binary surfaces
    gt_surf   = sitk.LabelContour(gt_img)   # 1-voxel thick surface
    pred_surf = sitk.LabelContour(pred_img)

    # distance maps (absolute distance to the closest boundary)
    dm_gt   = sitk.Abs(sitk.SignedMaurerDistanceMap(gt_img, squaredDistance=False, useImageSpacing=use_spacing))
    dm_pred = sitk.Abs(sitk.SignedMaurerDistanceMap(pred_img, squaredDistance=False, useImageSpacing=use_spacing))

    # sample distances on opposite surfaces
    d_pred_to_gt = sitk.GetArrayFromImage(sitk.Mask(dm_gt,   pred_surf))
    d_gt_to_pred = sitk.GetArrayFromImage(sitk.Mask(dm_pred, gt_surf))

    # keep strictly positive samples
    d_pred_to_gt = d_pred_to_gt[d_pred_to_gt > 0]
    d_gt_to_pred = d_gt_to_pred[d_gt_to_pred > 0]

    if d_pred_to_gt.size == 0: d_pred_to_gt = np.array([0.0])
    if d_gt_to_pred.size == 0: d_gt_to_pred = np.array([0.0])

    both = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return d_pred_to_gt, d_gt_to_pred, both, gt_img.GetSpacing()

def hd95_assd(gt_img, pred_img):
    """Compute HD95 and ASSD (mm)."""
    _, _, both, _ = surface_distances(gt_img, pred_img, use_spacing=True)
    hd95 = float(np.percentile(both, 95))
    assd = float(np.mean(both))
    return hd95, assd

def surface_dice_at_tolerance(gt_img, pred_img, tau_mm=1.0):
    """
    Surface Dice @ τ mm (symmetric). Fraction of surface points within τ of the other surface.
    Values in [0,1], higher is better.
    """
    d_p2g, d_g2p, _, _ = surface_distances(gt_img, pred_img, use_spacing=True)
    # symmetric coverage of surfaces
    cov_p2g = (d_p2g <= tau_mm).mean() if d_p2g.size else 1.0
    cov_g2p = (d_g2p <= tau_mm).mean() if d_g2p.size else 1.0
    # harmonic-like symmetric aggregation (average of coverages)
    return float((cov_p2g + cov_g2p) / 2.0)