"""Case-level K-fold cross-validation that yields out-of-fold maps for every case."""
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import KFold, train_test_split

from .inference import predict_field, simulate_maps
from .patches import extract_patches, resized_sample
from .watershed import dcw_percentile


def make_folds(case_ids, n_folds, val_frac, seed):
    """Split cases into train / val / test per fold; returns (folds, {case id: test fold})."""
    folds, fold_of = [], {}
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(kf.split(case_ids)):
        tr_ids, te_ids = [case_ids[i] for i in tr], [case_ids[i] for i in te]
        tr_ids, va_ids = train_test_split(tr_ids, test_size=val_frac, random_state=seed + k)
        folds.append(dict(train=tr_ids, val=va_ids, test=te_ids))
        fold_of.update({c: k for c in te_ids})
        print(f"fold {k}: train {len(tr_ids)} | val {len(va_ids)} | test {len(te_ids)}")
    return folds, fold_of


def _train_fold(cfg, rec, fold, k, tr_patches, va_patches, device):
    import torch

    from .train import train_model

    model, log = train_model(cfg, tr_patches, va_patches, f"fold{k}", device)
    info = dict(fold=k, n_train_patches=len(tr_patches), n_val_patches=len(va_patches),
                pretrained=model.pretrained_loaded,
                best_epoch=int((log.dice_tum + log.dice_cell).idxmax() + 1),
                best_val_loss=float(log.val_loss.min()),
                best_val_loss_epoch=int(log.val_loss.idxmin() + 1),
                dice_tum=float(log.dice_tum.max()), dice_cell=float(log.dice_cell.max()))
    log.to_csv(os.path.join(cfg.output_dir, f"training_log_fold{k}.csv"), index=False)
    maps = {c: predict_field(model, rec[c]["image"], device, cfg.patch, cfg.stride, cfg.use_amp)
            for c in fold["test"]}
    del model

    resized_tc = {}
    if cfg.run_resized_baseline:
        train = [resized_sample(rec[c]) for c in fold["train"]]
        val = [resized_sample(rec[c]) for c in fold["val"]]
        model, _ = train_model(cfg, train, val, f"resized_fold{k}", device)

        def half(r):                 # the image is half-size, so the radii are halved too
            return max(2, int(round(r * 0.5)))

        for c in fold["test"]:
            small = resized_sample(rec[c])[0]
            p = predict_field(model, small, device, 512, 512, cfg.use_amp)
            resized_tc[c] = dcw_percentile(p[0], p[2], tile=cfg.tile,
                                           rule=("adaptive", half(cfg.r_min), half(cfg.r_max)),
                                           exclude_border=cfg.exclude_border)
        del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return maps, resized_tc, log, info


def _simulate_fold(cfg, rec, fold, k, tr_patches, va_patches, rng):
    """Dry-run counterpart of _train_fold: no training, maps faked from the annotation."""
    maps, resized_tc = {}, {}
    for c in fold["test"]:
        maps[c] = simulate_maps(rec[c], rng)
        h, w = rec[c]["image"].shape[:2]
        small = [np.array(Image.fromarray(np.asarray(m, np.float32)).resize((w // 2, h // 2)))
                 for m in maps[c]]
        resized_tc[c] = dcw_percentile(small[0], small[2], rule=("adaptive", 2, 8))
    log = pd.DataFrame(dict(epoch=[1, 2], train_loss=[1., .8], val_loss=[1., .9],
                            dice_tum=[.3, .5], dice_cell=[.4, .6], lr=[1e-4, 1e-5]))
    info = dict(fold=k, n_train_patches=len(tr_patches), n_val_patches=len(va_patches),
                pretrained=False, best_epoch=2, best_val_loss=.9, best_val_loss_epoch=2,
                dice_tum=.5, dice_cell=.6)
    return maps, resized_tc, log, info


def run_cv(cfg, rec, folds, simulate=False):
    """Returns out-of-fold maps, resized-baseline TC, per-fold logs and per-fold info."""
    oof, resized_tc, logs, infos = {}, {}, [], []
    if simulate:
        rng = np.random.default_rng(cfg.seed)
    else:
        from .train import get_device
        device = get_device()
        print(f"device: {device}")
    for k, fold in enumerate(folds):
        print(f"\n===== FOLD {k + 1}/{len(folds)} =====")
        tr = [p for c in fold["train"]
              for p in extract_patches(rec[c], cfg.patch, cfg.stride, cfg.min_cov)]
        va = [p for c in fold["val"]
              for p in extract_patches(rec[c], cfg.patch, cfg.patch, 0, keep_all=True)]
        print(f"  patches: train {len(tr)} | val {len(va)}")
        if simulate:
            out = _simulate_fold(cfg, rec, fold, k, tr, va, rng)
        else:
            out = _train_fold(cfg, rec, fold, k, tr, va, device)
        oof.update(out[0]); resized_tc.update(out[1]); logs.append(out[2]); infos.append(out[3])
    return oof, resized_tc, logs, infos
