import os

import numpy as np
import pandas as pd
import pytest

from tumor_cellularity.cli import run
from tumor_cellularity.config import Config
from tumor_cellularity.crossval import make_folds


def test_folds_do_not_leak():
    ids = [f"c{i}" for i in range(53)]
    folds, fold_of = make_folds(ids, 5, 0.15, 42)
    assert sorted(c for f in folds for c in f["test"]) == sorted(ids) == sorted(fold_of)
    for f in folds:
        assert not set(f["test"]) & (set(f["train"]) | set(f["val"]))
        assert not set(f["train"]) & set(f["val"])


def test_config_rejects_unknown_setting(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("epoch: 3\n")
    with pytest.raises(ValueError, match="epoch"):
        Config.from_yaml(p)


def test_simulated_run_writes_all_outputs(synthetic_cfg):
    run(synthetic_cfg, simulate=True)
    out = synthetic_cfg.output_dir
    for name in ("results_table.csv", "results_table.tex", "ablation_radius.csv", "summary.txt",
                 "fig_radius_comparison.png", "training_curves.png", "run_config.json"):
        assert os.path.exists(os.path.join(out, name)), name
    assert len(pd.read_csv(os.path.join(out, "per_case_predictions.csv"))) == 6


def test_training_is_reproducible(synthetic_cfg):
    pytest.importorskip("torch")
    cfg, frames = synthetic_cfg, []
    cfg.epochs, cfg.use_pretrained, cfg.run_resized_baseline = 1, False, False
    for name in ("a", "b"):
        cfg.output_dir = os.path.join(cfg.output_dir, name)
        run(cfg)
        frames.append(pd.read_csv(os.path.join(cfg.output_dir, "per_case_predictions.csv")))
    if not __import__("torch").cuda.is_available():      # GPU kernels are not bit-exact
        pd.testing.assert_frame_equal(*frames)


def test_augmentation_differs_between_epochs():
    pytest.importorskip("torch")
    pytest.importorskip("albumentations")
    from torch.utils.data import DataLoader

    from tumor_cellularity.dataset import PAIPDataset, seed_worker

    rng = np.random.default_rng(0)
    patch = (rng.integers(0, 255, (64, 64, 3), np.uint8), rng.random((64, 64)) > .8,
             rng.random((64, 64)) > .6)
    loader = DataLoader(PAIPDataset([patch] * 4, True, seed=0), batch_size=4, num_workers=1,
                        worker_init_fn=seed_worker)
    first, second = next(iter(loader))[0], next(iter(loader))[0]
    assert not (first == second).all()
