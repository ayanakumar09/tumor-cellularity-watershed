import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from skimage.draw import disk

from tumor_cellularity.config import Config


@pytest.fixture
def synthetic_cfg(tmp_path):
    """Six small fields of random discs in the PAIP file layout, and a config pointing at them."""
    rng = np.random.default_rng(0)
    size = 256
    for d in ("images", "tumor", "nontumor"):
        os.makedirs(tmp_path / d)
    rows = []
    for i in range(6):
        cid = f"case{i}"
        img = np.full((size, size, 3), 220, np.uint8)
        counts = rng.integers(4, 20, 2)
        for name, count, radius in (("tumor", counts[0], 9), ("nontumor", counts[1], 6)):
            mask = np.zeros((size, size), np.uint8)
            for _ in range(count):
                mask[disk(rng.integers(0, size, 2), radius, shape=mask.shape)] = 255
            img[mask > 0] = (100, 60, 140)
            Image.fromarray(mask).save(tmp_path / name / f"{cid}_{name}.tif")
        Image.fromarray(img).save(tmp_path / "images" / f"{cid}.png")
        rows.append(dict(ID=cid, TC=100 * counts[0] / counts.sum(), MPP=0.5))
    pd.DataFrame(rows).to_excel(tmp_path / "tc.xlsx", index=False)
    return Config(gt_excel=str(tmp_path / "tc.xlsx"), image_dir=str(tmp_path / "images"),
                  tumor_mask_dir=str(tmp_path / "tumor"), nontumor_mask_dir=str(tmp_path / "nontumor"),
                  output_dir=str(tmp_path / "out"), patch=128, stride=128, n_folds=2, n_boot=50,
                  fixed_radii=[3, 10], adaptive_configs=[[3, 15]])
