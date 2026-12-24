"""Agreement metrics, bootstrap intervals and linear recalibration."""
import numpy as np
from scipy.stats import pearsonr, spearmanr

N_BOOT = 2000


def icc21(a, b):
    """ICC(2,1): two-way random effects, absolute agreement, single rater."""
    X = np.c_[np.asarray(a, float), np.asarray(b, float)]
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def boot_ci(v, n_boot=N_BOOT, seed=0):
    """95% percentile bootstrap interval of the mean."""
    rng = np.random.default_rng(seed); v = np.asarray(v, float); n = len(v)
    bs = np.array([v[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return np.percentile(bs, [2.5, 97.5])


def paired_boot(ae_a, ae_b, n_boot=N_BOOT, seed=1):
    """Mean paired difference a - b and its 95% bootstrap interval."""
    d = np.asarray(ae_a, float) - np.asarray(ae_b, float)
    rng = np.random.default_rng(seed); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(bs, [2.5, 97.5])


def metrics(gt, pred, n_boot=N_BOOT):
    """All agreement metrics for one method, in percentage points where applicable."""
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    err = pred - gt
    out = dict(MAE=np.abs(err).mean(), RMSE=np.sqrt((err ** 2).mean()), Bias=err.mean(),
               Over=float((err > 0).mean()))
    ok = len(gt) > 2 and np.std(pred) > 0
    out["Pearson"] = pearsonr(gt, pred)[0] if ok else np.nan
    out["Spearman"] = spearmanr(gt, pred)[0] if ok else np.nan
    out["ICC"] = icc21(gt, pred) if ok else np.nan
    out["MAE_lo"], out["MAE_hi"] = boot_ci(np.abs(err), n_boot)
    return out


def lofo_calibrate(pred, gt, fold_of):
    """Linear recalibration fitted on the other folds' out-of-fold predictions."""
    pred, gt, fold_of = map(np.asarray, (pred, gt, fold_of))

    def fit(x, y):                       # a constant prediction has no slope: use the mean
        return np.polyfit(x, y, 1) if np.ptp(x) > 0 else (0.0, float(np.mean(y)))

    out = np.zeros_like(pred, float)
    for k in np.unique(fold_of):
        m = fold_of == k
        a, b = fit(pred[~m], gt[~m])
        out[m] = np.clip(a * pred[m] + b, 0, 100)
    a, b = fit(pred, gt)
    return out, (a, b)


def dice_np(p, g):
    return (2.0 * (p & g).sum() + 1) / (p.sum() + g.sum() + 1)
