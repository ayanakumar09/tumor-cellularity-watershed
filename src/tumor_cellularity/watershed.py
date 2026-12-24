"""Watershed seed-placement strategies and the cellularity estimates built on them.

Rules: ("adaptive", r_min, r_max) sets a radius per tile from predicted density (DCW);
("fixed", r) uses one radius, tile by tile or over the whole field (global_mode).
"""
import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.exposure import equalize_adapthist
from skimage.feature import peak_local_max
from skimage.filters import gaussian, sobel
from skimage.segmentation import watershed

R_MIN, R_MAX, TILE = 3, 15, 32
W_GRAD, COMPACT = 0.3, 0.01
EXCLUDE_BORDER = False        # peak_local_max border exclusion inside tiles
FIXED_R = 10


def elevation_from(p, w=W_GRAD):
    """Watershed elevation from a probability map: inverted probability plus its gradient."""
    s = gaussian(p.astype(np.float32), sigma=1)
    return (1 - w) * (1 - s) + w * sobel(s)            # sobel() is the gradient MAGNITUDE


def suppress_cross_tile(coords, dt, radius_map):
    """Optional: greedy suppression of seeds closer than the local radius across tile borders."""
    if len(coords) < 2:
        return coords
    coords = coords[np.argsort(-dt[coords[:, 0], coords[:, 1]])]
    tree, keep = cKDTree(coords), np.ones(len(coords), bool)
    for i in range(len(coords)):
        if keep[i]:
            r = radius_map[coords[i, 0], coords[i, 1]]
            for j in tree.query_ball_point(coords[i], r):
                if j > i:
                    keep[j] = False
    return coords[keep]


def dcw_labels(omega, elev, dens, rule, tile=TILE, exclude_border=EXCLUDE_BORDER,
               global_mode=False, cross_tile=False, compactness=COMPACT):
    """
    rule: ('adaptive', r_min, r_max) or ('fixed', r).
    global_mode: one peak_local_max call over the whole image (classical baseline).
    Returns labels, seed coordinates, radius map.
    """
    H, W = omega.shape
    dt = distance_transform_edt(omega)
    radius_map = np.zeros((H, W), np.float32)
    coords = []
    if global_mode:
        r = int(rule[1]); radius_map[omega] = r
        c = peak_local_max(dt, min_distance=r, labels=omega.astype(np.uint8),
                           exclude_border=exclude_border)
        if len(c): coords.append(c)
    else:
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                m = omega[y:y + tile, x:x + tile]
                if not m.any():
                    continue
                if rule[0] == "adaptive":
                    d_t = float(dens[y:y + tile, x:x + tile][m].mean())
                    r = int(np.clip(np.round(rule[2] - d_t * (rule[2] - rule[1])), rule[1], rule[2]))
                else:
                    r = int(rule[1])
                radius_map[y:y + tile, x:x + tile][m] = r
                sub = dt[y:y + tile, x:x + tile]
                if sub[m].max() <= 0:
                    continue
                c = peak_local_max(sub, min_distance=r, labels=m.astype(np.uint8),
                                   exclude_border=exclude_border)
                if len(c): coords.append(c + np.array([y, x]))
    if not coords:
        return np.zeros((H, W), np.int32), np.empty((0, 2), int), radius_map
    coords = np.unique(np.vstack(coords), axis=0)
    if cross_tile:
        coords = suppress_cross_tile(coords, dt, radius_map)
    markers = np.zeros((H, W), np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(elev, markers=markers, mask=omega, compactness=compactness)
    return labels, coords, radius_map


def region_flags(labels, omega, score_map, thr):
    """Region ids and tumor flags: tumor if the mean of `score_map > thr` indicator exceeds 0.5."""
    ids = np.unique(labels[omega]); ids = ids[ids > 0]
    if len(ids) == 0:
        return ids, np.zeros(0, bool)
    frac = ndimage.mean((score_map > thr).astype(np.float32), labels=labels, index=ids)
    return ids, np.asarray(frac) > 0.5


def dcw_full(p_tum, p_cell, dens, rule=("adaptive", R_MIN, R_MAX), tile=TILE,
             exclude_border=EXCLUDE_BORDER, global_mode=False, cross_tile=False):
    """Split the all-nuclei mask, label each region by the tumor map, return TC and intermediates."""
    p_tum, p_cell, dens = [np.asarray(a, np.float32) for a in (p_tum, p_cell, dens)]
    omega = p_cell > 0.5
    if omega.sum() < 50:
        omega = p_cell > np.percentile(p_cell, 80)
    if omega.sum() == 0:
        z = np.zeros(omega.shape, np.int32)
        return dict(tc=0.0, n=0, nt=0, labels=z, omega=omega, coords=np.empty((0, 2), int),
                    radius_map=np.zeros(omega.shape, np.float32), ids=np.zeros(0, int),
                    flags=np.zeros(0, bool))
    labels, coords, rmap = dcw_labels(omega, elevation_from(p_cell), dens, rule, tile,
                                      exclude_border, global_mode, cross_tile)
    ids, flags = region_flags(labels, omega, p_tum, 0.5)
    n = len(ids); nt = int(flags.sum())
    return dict(tc=100.0 * nt / n if n else 0.0, n=n, nt=nt, labels=labels, omega=omega,
                coords=coords, radius_map=rmap, ids=ids, flags=flags)


def dcw_percentile(p_tum, dens, rule=("adaptive", R_MIN, R_MAX), tile=TILE,
                   exclude_border=EXCLUDE_BORDER):
    """Earlier variant: no all-nuclei head. Watershed inside the predicted
    tumor mask; a region is tumor if its mean P_tum exceeds the 40th percentile in the mask."""
    p_tum, dens = np.asarray(p_tum, np.float32), np.asarray(dens, np.float32)
    omega = p_tum > 0.5
    if omega.sum() < 50:
        omega = p_tum > np.percentile(p_tum, 80)
    if omega.sum() == 0:
        return 0.0
    labels, _, _ = dcw_labels(omega, elevation_from(p_tum), dens, rule, tile, exclude_border)
    ids = np.unique(labels[omega]); ids = ids[ids > 0]
    if len(ids) == 0:
        return 0.0
    thr = np.percentile(p_tum[omega], 40)
    mean_p = np.asarray(ndimage.mean(p_tum, labels=labels, index=ids))
    return 100.0 * float((mean_p > thr).sum()) / len(ids)


def count_instances(region, elev, r=FIXED_R):
    """Watershed instance count inside a binary region (used for the GT-mask counting rows).

    Every seed keeps its own region, so the count depends on the seeds and not on `elev`.
    """
    if region.sum() < 10:
        return 0
    dt = distance_transform_edt(region)
    c = peak_local_max(dt, min_distance=r, labels=region.astype(np.uint8), exclude_border=False)
    if len(c) == 0:
        return 0
    mk = np.zeros(region.shape, np.int32)
    mk[tuple(c.T)] = np.arange(1, len(c) + 1)
    lab = watershed(elev, markers=mk, mask=region, compactness=COMPACT)
    return int(len(np.unique(lab[lab > 0])))


def image_elevation(img_u8):
    """Network-free elevation: inverted green channel (nuclei absorb green), CLAHE, smoothing."""
    enh = equalize_adapthist(255 - img_u8[..., 1], clip_limit=0.03).astype(np.float32)
    return 1.0 - gaussian(enh, sigma=2)


def gt_count_tc(n_tum, n_non):
    tot = n_tum + n_non
    return 100.0 * n_tum / tot if tot else 0.0
