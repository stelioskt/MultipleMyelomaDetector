import numpy as np
import SimpleITK as sitk


# --------------- Helper Functions -----------------

def _ensure_binary_uint8(img: sitk.Image) -> sitk.Image:
    """Cast any label/prob image to binary UInt8 (0/1)."""
    return sitk.Cast(img > 0, sitk.sitkUInt8)

def _connected_components(img_uint8: sitk.Image):
    """
    Extract connected components from a binary image.
    Returns: (label_img, num_components, list_of_voxel_indices)
    Each voxel index array has shape (N, 3) with (z,y,x) indices.
    """
    cc = sitk.ConnectedComponent(img_uint8)
    arr = sitk.GetArrayFromImage(cc)  # (z,y,x)
    num = int(arr.max())  # background=0
    voxels = []
    for lbl in range(1, num + 1):
        idx = np.argwhere(arr == lbl)
        voxels.append(idx)
    return cc, num, voxels

def _pairwise_iou(gt_voxels, pr_voxels):
    """
    Compute pairwise IoU matrix between lists of voxel index arrays.
    Each element is a set of linearized indices to speed up ops.
    """
    n_g, n_p = len(gt_voxels), len(pr_voxels)
    if n_g == 0 or n_p == 0:
        return np.zeros((n_g, n_p), dtype=float)

    # infer a shape big enough to linearize safely
    maxz = max(v[:, 0].max() for v in gt_voxels + pr_voxels) + 1
    maxy = max(v[:, 1].max() for v in gt_voxels + pr_voxels) + 1
    maxx = max(v[:, 2].max() for v in gt_voxels + pr_voxels) + 1
    shape = (int(maxz), int(maxy), int(maxx))

    def lin(z, y, x, shp):
        return (z.astype(np.int64) * shp[1] * shp[2]
                + y.astype(np.int64) * shp[2]
                + x.astype(np.int64))

    gt_sets = [set(lin(v[:, 0], v[:, 1], v[:, 2], shape)) for v in gt_voxels]
    pr_sets = [set(lin(v[:, 0], v[:, 1], v[:, 2], shape)) for v in pr_voxels]

    iou = np.zeros((n_g, n_p), dtype=float)
    for i, gs in enumerate(gt_sets):
        gsz = float(len(gs))
        for j, ps in enumerate(pr_sets):
            inter = len(gs & ps)
            union = gsz + len(ps) - inter
            iou[i, j] = 0.0 if union == 0 else inter / union
    return iou

def _hungarian_maximize(matrix: np.ndarray):
    """
    Maximize total assignment score (matrix), returning row/col indices.
    Tries scipy.optimize.linear_sum_assignment; falls back to greedy.
    """
    try:
        from scipy.optimize import linear_sum_assignment
        # linear_sum_assignment minimizes cost; convert score->cost
        cost = matrix.max() - matrix
        r, c = linear_sum_assignment(cost)
        return r, c
    except Exception:
        # Greedy fallback (works fine if matrix is small/moderate)
        M = matrix.copy()
        rows, cols = [], []
        used_rows = set()
        used_cols = set()
        while True:
            # find next max unused cell
            best = -1.0
            best_rc = None
            for i in range(M.shape[0]):
                if i in used_rows: continue
                for j in range(M.shape[1]):
                    if j in used_cols: continue
                    if M[i, j] > best:
                        best = M[i, j]
                        best_rc = (i, j)
            if best_rc is None or best <= 0:
                break
            i, j = best_rc
            rows.append(i); cols.append(j)
            used_rows.add(i); used_cols.add(j)
        return np.array(rows, dtype=int), np.array(cols, dtype=int)

# --------------- Boundary Metrics -----------------

def overlap_metrics(gt_img: sitk.Image, pred_img: sitk.Image):
    """
    Dice, Jaccard(IoU), Volume Similarity using SimpleITK.
    NOTE: Volume Similarity in SimpleITK is in [0,1] with 1.0 perfect.
    """
    gt = _ensure_binary_uint8(gt_img)
    pr = _ensure_binary_uint8(pred_img)

    f = sitk.LabelOverlapMeasuresImageFilter()
    f.Execute(gt, pr)
    dice = float(f.GetDiceCoefficient())
    iou  = float(f.GetJaccardCoefficient())
    vs   = float(f.GetVolumeSimilarity())
    return dice, iou, vs

def surface_distances(gt_img: sitk.Image, pred_img: sitk.Image, use_spacing=True):
    """
    Symmetric surface distances (in mm if spacing is set).
    Returns arrays of distances (pred→gt and gt→pred), their union, and spacing tuple.
    """
    gt = _ensure_binary_uint8(gt_img)
    pr = _ensure_binary_uint8(pred_img)

    # handle empty masks early
    if sitk.StatisticsImageFilter().Execute(gt) or sitk.StatisticsImageFilter().Execute(pr):
        pass  # continue
    # 1-voxel contours
    gt_surf   = sitk.LabelContour(gt)
    pr_surf   = sitk.LabelContour(pr)

    # distance maps (absolute distance to closest boundary)
    dm_gt   = sitk.Abs(sitk.SignedMaurerDistanceMap(gt, squaredDistance=False, useImageSpacing=use_spacing))
    dm_pr   = sitk.Abs(sitk.SignedMaurerDistanceMap(pr, squaredDistance=False, useImageSpacing=use_spacing))

    d_p2g = sitk.GetArrayFromImage(sitk.Mask(dm_gt, pr_surf))
    d_g2p = sitk.GetArrayFromImage(sitk.Mask(dm_pr, gt_surf))

    # keep strictly positive samples
    d_p2g = d_p2g[d_p2g > 0]
    d_g2p = d_g2p[d_g2p > 0]
    if d_p2g.size == 0: d_p2g = np.array([0.0])
    if d_g2p.size == 0: d_g2p = np.array([0.0])

    both = np.concatenate([d_p2g, d_g2p])
    return d_p2g, d_g2p, both, gt.GetSpacing()

def hd95_assd(gt_img: sitk.Image, pred_img: sitk.Image):
    """Compute HD95 and ASSD (mm)."""
    _, _, both, _ = surface_distances(gt_img, pred_img, use_spacing=True)
    hd95 = float(np.percentile(both, 95))
    assd = float(np.mean(both))
    return hd95, assd

def surface_dice_at_tolerance(gt_img: sitk.Image, pred_img: sitk.Image, tau_mm: float = 2.0):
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

# ------------ Lesion-level metrics + PQ + CTS ------------

def lesion_level_metrics(gt_img: sitk.Image, pred_img: sitk.Image, iou_thresh: float = 0.2):
    """
    Lesion-level TP/FP/FN and Precision/Recall/F1 at IoU >= iou_thresh.
    Matching: 1-to-1 Hungarian on IoU.
    """
    gt = _ensure_binary_uint8(gt_img)
    pr = _ensure_binary_uint8(pred_img)

    _, n_gt, gt_vox = _connected_components(gt)
    _, n_pr, pr_vox = _connected_components(pr)

    if n_gt == 0 and n_pr == 0:
        return dict(tp=0, fp=0, fn=0, precision=1.0, recall=1.0, f1=1.0)
    if n_gt == 0:
        return dict(tp=0, fp=n_pr, fn=0, precision=0.0, recall=1.0, f1=0.0)
    if n_pr == 0:
        return dict(tp=0, fp=0, fn=n_gt, precision=1.0, recall=0.0, f1=0.0)

    iou = _pairwise_iou(gt_vox, pr_vox)
    r, c = _hungarian_maximize(iou)

    # true positives = assigned pairs meeting IoU threshold
    tp_pairs = [(ri, ci) for ri, ci in zip(r, c) if iou[ri, ci] >= iou_thresh]
    tp = len(tp_pairs)
    matched_gt = {ri for ri, _ in tp_pairs}
    matched_pr = {ci for _, ci in tp_pairs}

    fn = n_gt - len(matched_gt)
    fp = n_pr - len(matched_pr)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return dict(tp=tp, fp=fp, fn=fn, precision=float(precision), recall=float(recall), f1=float(f1))

def panoptic_quality(gt_img: sitk.Image, pred_img: sitk.Image, iou_thresh: float = 0.2):
    """
    Panoptic Quality (PQ) with adjustable IoU threshold.
    PQ = DQ * SQ, where
      DQ = TP / (TP + 0.5*FP + 0.5*FN)
      SQ = mean IoU of matched pairs (those with IoU>=threshold)
    """
    gt = _ensure_binary_uint8(gt_img)
    pr = _ensure_binary_uint8(pred_img)

    _, n_gt, gt_vox = _connected_components(gt)
    _, n_pr, pr_vox = _connected_components(pr)

    if n_gt == 0 and n_pr == 0:
        return dict(PQ=1.0, DQ=1.0, SQ=1.0)
    if n_gt == 0 or n_pr == 0:
        return dict(PQ=0.0, DQ=0.0, SQ=0.0)

    iou = _pairwise_iou(gt_vox, pr_vox)
    r, c = _hungarian_maximize(iou)
    matches = [(ri, ci) for ri, ci in zip(r, c) if iou[ri, ci] >= iou_thresh]
    tp = len(matches)
    fp = n_pr - tp
    fn = n_gt - tp

    DQ = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) > 0 else 0.0
    SQ = np.mean([iou[i, j] for i, j in matches]) if tp > 0 else 0.0
    PQ = DQ * SQ
    return dict(PQ=float(PQ), DQ=float(DQ), SQ=float(SQ))

def contact_threshold_score(gt_img: sitk.Image,
                            pred_img: sitk.Image,
                            iou_thresh: float = 0.2,
                            alpha: float = 0.5,  # penalty weight for under-threshold matches
                            beta: float = 1.0,   # penalty for FN
                            gamma: float = 1.0   # penalty for FP
                            ):
    """
    Custom Contact-Threshold Score (CTS):
      CTS = TP_theta / (TP_theta + alpha*Under + beta*FN + gamma*FP)
    Where 'Under' are assigned pairs with 0 < IoU < threshold (near-misses).
    """
    gt = _ensure_binary_uint8(gt_img)
    pr = _ensure_binary_uint8(pred_img)

    _, n_gt, gt_vox = _connected_components(gt)
    _, n_pr, pr_vox = _connected_components(pr)

    if n_gt == 0 and n_pr == 0:
        return dict(CTS=1.0, tp=0, under=0, fn=0, fp=0)

    iou = _pairwise_iou(gt_vox, pr_vox)
    r, c = _hungarian_maximize(iou)

    tp = 0
    under = 0
    for ri, ci in zip(r, c):
        val = iou[ri, ci]
        if val >= iou_thresh:
            tp += 1
        elif val > 0:
            under += 1

    matched_pairs = len(r)  # includes both ≥threshold and under-threshold pairings
    fp = max(0, n_pr - matched_pairs)
    fn = max(0, n_gt - matched_pairs)

    denom = tp + alpha * under + beta * fn + gamma * fp
    CTS = tp / denom if denom > 0 else 0.0
    return dict(CTS=float(CTS), tp=int(tp), under=int(under), fn=int(fn), fp=int(fp))