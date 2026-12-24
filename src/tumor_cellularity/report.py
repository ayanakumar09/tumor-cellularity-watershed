"""Figures, LaTeX table rows, dataset statistics and the plain-text run summary."""
import json
import os
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import figures
from .metrics import metrics
from .patches import AUG_NOTES


def write_figures(cfg, rec, oof, pc, table, logs, abl):
    def out(name):
        return os.path.join(cfg.output_dir, name)

    gt = pc["gt_tc"].values
    order = pc.sort_values("gt_tc").index.tolist()
    median = order[len(order) // 2]
    picks = [("lowest TC", order[0]), ("median TC", median), ("highest TC", order[-1]),
             ("largest DCW error", pc["abs_err_dcw"].idxmax())]
    for tag, cid in picks:
        figures.fig_pipeline(cfg, rec[cid], oof[cid], out(f"fig_pipeline_{cid}.png"), f"({tag})")
    figures.fig_radius_comparison(cfg, rec[median], oof[median], out("fig_radius_comparison.png"))
    figures.fig_agreement(gt, pc["dcw"].values, out("fig_agreement.png"),
                          "DCW vs pathologist TC (out-of-fold, all cases)")
    figures.fig_agreement(gt, pc["fixed_global"].values, out("fig_agreement_fixed_global.png"),
                          "Global fixed-spacing watershed vs pathologist TC (out-of-fold)")
    figures.fig_agreement(gt, pc["gtcount_net"].values, out("fig_agreement_gt_counting.png"),
                          "Watershed counts inside ground-truth masks (annotation used)")
    figures.fig_mae_bars(table, out("fig_mae_by_method.png"))
    figures.fig_ablation(abl, out("fig_ablation_radius.png"))
    figures.fig_training_curves(logs, out("training_curves.png"))


def _num(x, sign=False):
    if not np.isfinite(x):
        return "---"
    return f"{x:+.2f}" if sign else f"{x:.2f}"


def write_latex(cfg, table):
    lines, previous = [], None
    for i, r in enumerate(table, 1):
        if previous not in (None, r["group"]):
            lines.append("\\midrule")
        previous, m = r["group"], r["m"]
        lines.append(" & ".join([
            str(i), r["name"], "Yes" if r["annot"] else "No",
            f"{m['MAE']:.2f} [{m['MAE_lo']:.2f}, {m['MAE_hi']:.2f}]", _num(m["RMSE"]),
            _num(m["Pearson"]), _num(m["Spearman"]), _num(m["Bias"], True), _num(m["ICC"])]) + " \\\\")
    with open(os.path.join(cfg.output_dir, "results_table.tex"), "w") as f:
        f.write("% Row & Method & Annotation at inference & MAE [95% CI] & RMSE & Pearson & "
                "Spearman & Bias & ICC(2,1)\n" + "\n".join(lines) + "\n")


def write_summary(cfg, rec, pc, table, infos, cal_dcw, run_info):
    gt = pc["gt_tc"].values
    tumor = [100 * r["tumor"].mean() for r in rec.values()]
    cell = [100 * r["cell"].mean() for r in rec.values()]
    stats = dict(n_cases=len(rec), tc_min=gt.min(), tc_max=gt.max(), tc_mean=gt.mean(),
                 tumor_cov_min=min(tumor), tumor_cov_max=max(tumor),
                 cell_cov_min=min(cell), cell_cov_max=max(cell),
                 median_instances_gt_masks=float(pc["gt_nuclei_net"].median()),
                 median_instances_fixed_global=float(pc["fixed_n"].median()),
                 median_instances_dcw=float(pc["n_total"].median()),
                 field_px=str(next(iter(rec.values()))["image"].shape[:2]))
    pd.Series(stats).to_csv(os.path.join(cfg.output_dir, "dataset_stats.csv"), header=["value"])

    fi = pd.DataFrame(infos)
    run_info = dict(asdict(cfg), **run_info, pretrained_loaded=bool(fi.pretrained.all()),
                    augmentation_notes=sorted(set(AUG_NOTES)))
    with open(os.path.join(cfg.output_dir, "run_config.json"), "w") as f:
        json.dump(run_info, f, indent=2, default=str)

    m = metrics(gt, pc["dcw"].values, cfg.n_boot)
    worst = pc.sort_values("abs_err_dcw", ascending=False).head(5)
    lines = [
        "RUN SUMMARY (all numbers out-of-fold unless stated)",
        *(["*** SIMULATED NETWORK: pipeline check only, not a result ***"]
          if run_info["simulated_network"] else []),
        f"cases: {len(rec)} | folds: {cfg.n_folds} | epochs per fold: {cfg.epochs}",
        f"ImageNet weights loaded: {run_info['pretrained_loaded']}",
        f"augmentation notes: {run_info['augmentation_notes'] or 'none (full augmentation set used)'}",
        "", "[Dataset]", *(f"  {k}: {v}" for k, v in stats.items()),
        "", "[Training]",
        f"  training patches per fold: {fi.n_train_patches.tolist()}",
        f"  best epoch per fold (by val Dice): {fi.best_epoch.tolist()}",
        f"  lowest val loss per fold: {fi.best_val_loss.round(3).tolist()} "
        f"at epochs {fi.best_val_loss_epoch.tolist()}",
        f"  best val Dice, tumor head: {fi.dice_tum.round(3).tolist()}  mean {fi.dice_tum.mean():.3f}",
        f"  best val Dice, all-nuclei head: {fi.dice_cell.round(3).tolist()}  mean {fi.dice_cell.mean():.3f}",
        f"  full-field Dice on held-out cases: tumor {pc.dice_tum.mean():.3f} +/- {pc.dice_tum.std():.3f}, "
        f"all-nuclei {pc.dice_cell.mean():.3f} +/- {pc.dice_cell.std():.3f}",
        "", "[Methods]",
        *(f"  {r['name']}: MAE {r['m']['MAE']:.2f} [{r['m']['MAE_lo']:.2f}, {r['m']['MAE_hi']:.2f}], "
          f"bias {r['m']['Bias']:+.2f}, r {r['m']['Pearson']:.2f}" for r in table),
        "", "[DCW detail]",
        f"  over-predicted in {int(round(m['Over'] * len(gt)))} of {len(gt)} cases",
        f"  linear recalibration (fit on all cases, for reference): "
        f"TC_cal = {cal_dcw[0]:.3f} * TC_pred + {cal_dcw[1]:.2f}",
        "  largest errors (pathologist -> predicted, instances):",
        *(f"    {i}: {r.gt_tc:.0f}% -> {r.dcw:.1f}% (N = {int(r.n_total)})" for i, r in worst.iterrows()),
    ]
    with open(os.path.join(cfg.output_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
