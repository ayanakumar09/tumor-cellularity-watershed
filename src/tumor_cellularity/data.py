"""Loading of PAIP 2023 cases: images, nuclei masks and pathologist cellularity."""
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image


def load_ground_truth(path):
    """Read the cellularity spreadsheet (columns ID, TC and optionally MPP)."""
    df = pd.read_excel(path)
    df = df.rename(columns={c: str(c).replace("#", "").strip().upper() for c in df.columns})
    for need in ("ID", "TC"):
        if need not in df.columns:
            raise ValueError(f"Column '{need}' not found. Columns are: {list(df.columns)}")
    df["ID"] = df["ID"].astype(str).str.strip()
    df["TC"] = pd.to_numeric(df["TC"], errors="coerce")
    if df["TC"].max() <= 1.0:
        df["TC"] *= 100.0
    if "MPP" not in df.columns:
        df["MPP"] = np.nan
    df = df.dropna(subset=["TC"]).drop_duplicates("ID").reset_index(drop=True)
    print(f"ground truth: {len(df)} cases | TC {df.TC.min():.0f}-{df.TC.max():.0f}% | "
          f"mean {df.TC.mean():.1f}%")
    return df


def read_mask(directory, cid, suffix, target_hw=None, mask_ext=".tif"):
    """Read a binary mask as bool, or return None if no file matches the case id."""
    for sfx in (suffix, ""):
        for ext in (mask_ext, ".tif", ".tiff", ".png"):
            p = os.path.join(directory, f"{cid}{sfx}{ext}")
            if os.path.exists(p):
                a = np.array(Image.open(p))
                if a.ndim == 3:
                    a = a[..., 0]
                m = a > 0
                if target_hw is not None and m.shape != tuple(target_hw):
                    m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(
                        (target_hw[1], target_hw[0]), Image.NEAREST)) > 127
                return m
    return None


def _load_one(cfg, row):
    cid = row["ID"]
    ip = os.path.join(cfg.image_dir, f"{cid}{cfg.image_ext}")
    if not os.path.exists(ip):
        return cid, None, "missing image", 0.0
    img = np.array(Image.open(ip).convert("RGB"))
    hw = img.shape[:2]
    tum = read_mask(cfg.tumor_mask_dir, cid, cfg.tumor_suffix, hw, cfg.mask_ext)
    non = read_mask(cfg.nontumor_mask_dir, cid, cfg.nontumor_suffix, hw, cfg.mask_ext)
    if tum is None or non is None:
        return cid, None, f"missing mask (tumor={tum is not None}, non-tumor={non is not None})", 0.0
    overlap = float((tum & non).mean() * 100)
    non = non & ~tum                              # tumor takes priority where masks overlap
    rec = dict(id=cid, image=img, tumor=tum, nontumor=non, cell=tum | non,
               gt_tc=float(row["TC"]), mpp=float(row["MPP"]))
    return cid, rec, "", overlap


def load_cases(cfg, gt_df):
    """Load every case listed in the ground-truth table; returns {case id: record}."""
    rows = [r for _, r in gt_df.iterrows()]
    recs, n_overlap, t0 = OrderedDict(), 0, time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (cid, rec, msg, ov) in enumerate(ex.map(lambda r: _load_one(cfg, r), rows), 1):
            if rec is None:
                print(f"\n  {cid}: {msg}")
            else:
                recs[cid] = rec; n_overlap += ov > 0
            print(f"  loaded {i}/{len(rows)} cases ({time.time() - t0:.0f}s)", end="\r")
    print(f"\nloaded {len(recs)} cases | cases with tumor/non-tumor overlap: {n_overlap}")
    return recs
