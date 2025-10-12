import os
import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor, logger
import logging
from tqdm import tqdm

logger.setLevel(logging.ERROR)
logging.getLogger('radiomics').setLevel(logging.ERROR)


def configure_radiomics(bin_width=25, spacing=(1,1,1), enabled_features=None):
    settings = {
        'binWidth': bin_width,
        'resampledPixelSpacing': spacing,
        'enableCExtensions': True,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    classes = enabled_features or [
        'firstorder', 'shape', 'glcm', 'glrlm', 'glszm'
        ]
    for cls in classes:
        extractor.enableFeatureClassByName(cls)
    return extractor


def extract_radiomics_features(t1_arr, t2_arr, supervoxels, extractor):
    N = int(supervoxels.max())
    node_feats = []
    for lab in tqdm(range(1, N+1), desc="Extracting radiomic features"):
        mask = (supervoxels == lab)
        if not mask.any():
            continue
        mask_uint = mask.astype(np.uint8)
        feats_t1 = _extract(t1_arr, mask_uint, extractor)
        feats_t2 = _extract(t2_arr, mask_uint, extractor)
        feat = np.hstack([feats_t1, feats_t2])
        node_feats.append(feat)
    print(f"Finished extracting radiomic features\n")
    return np.array(node_feats, dtype=np.float32)


def _extract(vol, mask, extractor):
    sitk_vol = sitk.GetImageFromArray(vol.astype(np.float32))
    sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8))
    result = extractor.execute(sitk_vol, sitk_mask)
    feats = {k: v for k, v in result.items() if k.startswith('original_')}
    keys = sorted(feats.keys())
    return np.array([feats[k] for k in keys], dtype=np.float32)