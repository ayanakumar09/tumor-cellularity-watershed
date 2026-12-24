"""Command line entry point: python -m tumor_cellularity --config configs/default.yaml"""
import argparse
import os
import time

import numpy as np

from .config import Config


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="tumor_cellularity", description=__doc__)
    p.add_argument("--config", help="YAML file with settings (defaults are used if omitted)")
    p.add_argument("--output-dir", help="override output_dir")
    p.add_argument("--quick", action="store_true",
                   help="2 folds, 3 epochs, small ablation: checks every stage before a long run")
    p.add_argument("--simulate-network", action="store_true",
                   help="skip training and fake the network maps from the annotation (pipeline check, "
                        "no PyTorch needed; the numbers are meaningless as results)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.quick:
        cfg.make_quick()
    run(cfg, simulate=args.simulate_network, quick=args.quick)


def run(cfg, simulate=False, quick=False):
    from .crossval import make_folds, run_cv
    from .data import load_cases, load_ground_truth
    from .evaluate import evaluate_methods, run_ablation
    from .report import write_figures, write_latex, write_summary

    start = time.time()
    os.makedirs(cfg.output_dir, exist_ok=True)
    np.random.seed(cfg.seed)
    if not simulate:
        import torch
        torch.manual_seed(cfg.seed)

    rec = load_cases(cfg, load_ground_truth(cfg.gt_excel))
    if len(rec) < cfg.n_folds * 2:
        raise SystemExit(f"only {len(rec)} cases loaded: check the paths in the config")
    folds, fold_of = make_folds(list(rec), cfg.n_folds, cfg.val_frac, cfg.seed)
    oof, resized_tc, logs, infos = run_cv(cfg, rec, folds, simulate)

    print("\nevaluating all methods on out-of-fold maps ...")
    pc, table, cal_dcw = evaluate_methods(cfg, rec, oof, resized_tc, fold_of)
    print("\nradius ablation (identical network outputs, only the radius rule changes) ...")
    abl = run_ablation(cfg, rec, oof)
    write_figures(cfg, rec, oof, pc, table, logs, abl)
    write_latex(cfg, table)
    write_summary(cfg, rec, pc, table, infos, cal_dcw,
                  dict(quick_test=quick, simulated_network=simulate))
    print(f"\ndone in {(time.time() - start) / 60:.1f} min, files are in {cfg.output_dir}")
