import numpy as np
import pytest

from tumor_cellularity.metrics import icc21, lofo_calibrate, metrics, paired_boot


def test_icc_matches_anova_formula():
    a, b = np.array([9, 6, 8, 7, 10, 6]), np.array([2, 1, 4, 1, 5, 2])
    n, k, x = 6, 2, np.c_[a, b].astype(float)
    ss_total = ((x - x.mean()) ** 2).sum()
    ss_rows = k * ((x.mean(1) - x.mean()) ** 2).sum()
    ss_cols = n * ((x.mean(0) - x.mean()) ** 2).sum()
    msr, msc, mse = ss_rows / 5, ss_cols, (ss_total - ss_rows - ss_cols) / 5
    assert icc21(a, b) == pytest.approx((msr - mse) / (msr + mse + k * (msc - mse) / n))


def test_metrics_of_constant_offset():
    gt = np.array([10., 30., 50., 90.])
    m = metrics(gt, gt + 5, n_boot=50)
    assert m["MAE"] == m["Bias"] == pytest.approx(5)
    assert m["Pearson"] == pytest.approx(1)


def test_paired_boot_of_equal_errors_is_zero():
    d, ci = paired_boot([1, 2, 3], [1, 2, 3], n_boot=50)
    assert d == 0 and (ci == 0).all()


def test_calibration_recovers_linear_map():
    gt = np.linspace(10, 90, 10)
    out, _ = lofo_calibrate((gt - 5) / 0.8, gt, np.arange(10) % 2)
    assert np.allclose(out, gt)
