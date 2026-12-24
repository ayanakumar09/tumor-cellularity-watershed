"""Scores every method and runs the seed-radius ablation on the same out-of-fold maps."""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import dice_np, lofo_calibrate, metrics, paired_boot
from .watershed import (count_instances, dcw_full, dcw_percentile, elevation_from, gt_count_tc,
                        image_elevation)


def method_spec(cfg):
    """(column, display name, uses annotation at inference, group)"""
    return [
        ("area_pred_cal", "U-Net, area ratio of predicted masks (linear fit)", False, "reference"),
        ("area_gt_raw", "Area ratio of ground-truth masks", True, "reference"),
        ("area_gt_cal", "Area ratio of ground-truth masks (linear fit)", True, "reference"),
        ("dcw_percentile_resized", "DCW, percentile classification, resized input", False, "variant"),
        ("dcw_percentile", "DCW, percentile classification, native crops", False, "variant"),
        ("gtcount_img", "Watershed counts in GT masks, image-only elevation", True, "variant"),
        ("gtcount_net", "Watershed counts in GT masks, network elevation", True, "variant"),
        ("fixed_global", f"Fixed-spacing watershed (global, r = {cfg.fixed_r})", False, "main"),
        ("dcw", "Density-conditioned watershed (DCW)", False, "main"),
        ("dcw_cal", "DCW with linear recalibration", False, "main"),
    ]


def _maps(maps):
    return [np.asarray(m, np.float32) for m in maps]


def evaluate_case(cfg, rec, maps):
    """All cellularity estimates for one case."""
    pt, pc, dn = _maps(maps)
    rule = ("adaptive", cfg.r_min, cfg.r_max)
    o = dict(area_pred_raw=min(100.0, 100.0 * (pt > 0.5).sum() / max((pc > 0.5).sum(), 1)),
             area_gt_raw=100.0 * rec["tumor"].sum() / max(rec["cell"].sum(), 1))
    d = dcw_full(pt, pc, dn, rule=rule, tile=cfg.tile, exclude_border=cfg.exclude_border)
    o.update(dcw=d["tc"], n_total=d["n"], n_tumor=d["nt"])
    f = dcw_full(pt, pc, dn, rule=("fixed", cfg.fixed_r), global_mode=True,
                 exclude_border=cfg.exclude_border)
    o.update(fixed_global=f["tc"], fixed_n=f["n"])
    o["dcw_percentile"] = dcw_percentile(pt, dn, rule=rule, tile=cfg.tile,
                                         exclude_border=cfg.exclude_border)
    for key, elev in (("net", elevation_from(pc)), ("img", image_elevation(rec["image"]))):
        n_tum = count_instances(rec["tumor"], elev, cfg.fixed_r)
        n_non = count_instances(rec["nontumor"], elev, cfg.fixed_r)
        o[f"gtcount_{key}"] = gt_count_tc(n_tum, n_non)
        o[f"gt_nuclei_{key}"] = n_tum + n_non
    o["dice_tum"] = dice_np(pt > 0.5, rec["tumor"])
    o["dice_cell"] = dice_np(pc > 0.5, rec["cell"])
    return o


def evaluate_methods(cfg, rec, oof, resized_tc, fold_of):
    """Returns (per-case frame, method table, DCW recalibration coefficients); writes CSVs."""
    ids = list(rec)
    gt = np.array([rec[c]["gt_tc"] for c in ids])
    rows = Parallel(n_jobs=cfg.n_jobs, backend="threading")(
        delayed(evaluate_case)(cfg, rec[c], oof[c]) for c in ids)
    pc = pd.DataFrame(rows, index=ids)
    pc["gt_tc"] = gt
    pc["fold"] = [fold_of[c] for c in ids]
    pc["dcw_percentile_resized"] = [resized_tc.get(c, np.nan) for c in ids]
    folds = pc["fold"].values
    pc["area_pred_cal"], _ = lofo_calibrate(pc["area_pred_raw"], gt, folds)
    pc["area_gt_cal"], _ = lofo_calibrate(pc["area_gt_raw"], gt, folds)
    pc["dcw_cal"], cal_dcw = lofo_calibrate(pc["dcw"], gt, folds)
    pc["abs_err_dcw"] = np.abs(pc["dcw"] - gt)
    pc.to_csv(os.path.join(cfg.output_dir, "per_case_predictions.csv"))

    table = [dict(key=key, name=name, annot=annot, group=group,
                  m=metrics(gt, pc[key].values, cfg.n_boot))
             for key, name, annot, group in method_spec(cfg) if not pc[key].isna().all()]
    res = pd.DataFrame([dict(method=r["name"], annotation_at_inference=r["annot"], **r["m"])
                        for r in table])
    res.to_csv(os.path.join(cfg.output_dir, "results_table.csv"), index=False)
    print("\n" + res.round(2).to_string(index=False))

    err = {k: np.abs(pc[k].values - gt) for k in pc.columns if k != "gt_tc"}
    paired = []
    for other in ("area_gt_raw", "area_gt_cal", "area_pred_cal", "fixed_global",
                  "dcw_percentile", "dcw_cal"):
        d, ci = paired_boot(err["dcw"], err[other], cfg.n_boot)
        paired.append(dict(comparison=f"DCW minus {other}", mae_diff=d, ci_lo=ci[0], ci_hi=ci[1],
                           significant=bool(ci[1] < 0 or ci[0] > 0)))
    paired = pd.DataFrame(paired)
    paired.to_csv(os.path.join(cfg.output_dir, "paired_tests_main.csv"), index=False)
    print("\nPaired bootstrap (negative = DCW has the lower MAE; "
          "significant if the interval excludes 0):")
    print(paired.round(2).to_string(index=False))
    return pc, table, cal_dcw


def run_ablation(cfg, rec, oof):
    """Radius rules compared on identical network outputs. Returns the ablation frame."""
    ids = list(rec)
    gt = np.array([rec[c]["gt_tc"] for c in ids])

    def run(rule, exclude_border, global_mode=False, cross_tile=False):
        def one(cid):
            r = dcw_full(*_maps(oof[cid]), rule=rule, tile=cfg.tile, exclude_border=exclude_border,
                         global_mode=global_mode, cross_tile=cross_tile)
            return r["tc"], r["n"]
        out = Parallel(n_jobs=cfg.n_jobs, backend="threading")(delayed(one)(c) for c in ids)
        return np.array([x[0] for x in out]), np.array([x[1] for x in out])

    base = f"adaptive r={cfg.r_min}-{cfg.r_max}"
    runs = [(f"adaptive r={a}-{b}", ("adaptive", a, b), False) for a, b in cfg.adaptive_configs]
    runs += [(f"{base} + cross-tile suppression", ("adaptive", cfg.r_min, cfg.r_max), True)]
    runs += [(f"fixed r={r} (tiled)", ("fixed", r), False) for r in cfg.fixed_radii]

    rows, err = [], {}

    def record(name, eb, tc, n):
        m = metrics(gt, tc, cfg.n_boot)
        rows.append(dict(config=name, exclude_border=eb, **m, median_cells=float(np.median(n))))
        err[(name, eb)] = np.abs(tc - gt)
        print(f"  {name:<44} exclude_border={eb!s:<5} MAE {m['MAE']:6.2f}  "
              f"r {m['Pearson']:5.2f}  median cells {np.median(n):5.0f}")

    for name, rule, cross in runs:
        for eb in (False, True):
            record(name, eb, *run(rule, eb, cross_tile=cross))
    for r in cfg.fixed_radii:
        record(f"fixed r={r} (global)", False, *run(("fixed", r), False, global_mode=True))
    abl = pd.DataFrame(rows)
    abl.to_csv(os.path.join(cfg.output_dir, "ablation_radius.csv"), index=False)

    tests = []
    for eb in (False, True):
        tiled = [k for k in err if k[1] == eb and "tiled" in k[0]]
        best = min(tiled, key=lambda k: err[k].mean())
        for k in err:
            if k[1] == eb and k[0].startswith("adaptive"):
                d, ci = paired_boot(err[k], err[best], cfg.n_boot)
                tests.append(dict(exclude_border=eb, adaptive=k[0], best_fixed=best[0],
                                  mae_adaptive=err[k].mean(), mae_best_fixed=err[best].mean(),
                                  diff=d, ci_lo=ci[0], ci_hi=ci[1],
                                  adaptive_significantly_better=bool(ci[1] < 0)))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(cfg.output_dir, "ablation_paired_tests.csv"), index=False)
    print("\nAdaptive vs best fixed radius (paired bootstrap):")
    print(tests.round(2).to_string(index=False))
    return abl
