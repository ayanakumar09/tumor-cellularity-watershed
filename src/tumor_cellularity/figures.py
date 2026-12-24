"""All figures. Each function writes one PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries

from .metrics import metrics
from .watershed import dcw_full


def overlay_regions(img, labels, ids, flags, alpha=0.5):
    tum_id = np.zeros(labels.max() + 1, bool)
    non_id = np.zeros(labels.max() + 1, bool)
    tum_id[ids[flags]] = True; non_id[ids[~flags]] = True
    tum_px, non_px = tum_id[labels], non_id[labels]
    out = img.astype(np.float32) / 255.0
    out[tum_px] = (1 - alpha) * out[tum_px] + alpha * np.array([0.9, 0.1, 0.1])
    out[non_px] = (1 - alpha) * out[non_px] + alpha * np.array([0.1, 0.3, 0.9])
    return mark_boundaries(out, labels, color=(1, 1, 0), mode="inner")


def fig_pipeline(cfg, rec, maps, path, tag=""):
    """Whole-field figure: input -> annotation -> maps -> radius -> seeds -> instances -> TC."""
    pt, pc, dn = [np.asarray(m, np.float32) for m in maps]
    res = dcw_full(pt, pc, dn, rule=("adaptive", cfg.r_min, cfg.r_max),
                   tile=cfg.tile, exclude_border=cfg.exclude_border)
    img = rec["image"]
    fig, ax = plt.subplots(3, 3, figsize=(15, 15.6))
    ax = ax.ravel()
    ax[0].imshow(img); ax[0].set_title("(a) Input H&E field")
    ann = img.astype(np.float32) / 255.0
    ann[rec["tumor"]] = 0.55 * ann[rec["tumor"]] + 0.45 * np.array([0.9, 0.1, 0.1])
    ann[rec["nontumor"]] = 0.55 * ann[rec["nontumor"]] + 0.45 * np.array([0.1, 0.3, 0.9])
    ax[1].imshow(ann); ax[1].set_title("(b) Annotation (red tumor, blue non-tumor)")
    for a, m, t, cm in ((ax[2], pt, "(c) Tumor map $P_{tum}$", "magma"),
                        (ax[3], pc, "(d) All-nuclei map $P_{cell}$", "viridis"),
                        (ax[4], dn, "(e) Predicted density $D$", "YlOrRd")):
        im = a.imshow(m, cmap=cm, vmin=0, vmax=1); a.set_title(t)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    rm = np.ma.masked_where(res["radius_map"] == 0, res["radius_map"])
    im = ax[5].imshow(img, alpha=0.35)
    im = ax[5].imshow(rm, cmap="RdYlGn_r", vmin=cfg.r_min, vmax=cfg.r_max)
    plt.colorbar(im, ax=ax[5], fraction=0.046, pad=0.02)
    ax[5].set_title(f"(f) Adaptive NMS radius $r_T$ ({cfg.r_min}-{cfg.r_max} px)")
    ax[6].imshow(img)
    if len(res["coords"]):
        ax[6].scatter(res["coords"][:, 1], res["coords"][:, 0], s=7, c="red", linewidths=0)
    ax[6].set_title(f"(g) Seeds ({len(res['coords'])})")
    ax[7].imshow(mark_boundaries(img, res["labels"], color=(1, 1, 0), mode="inner"))
    ax[7].set_title(f"(h) Watershed instances ($N$ = {res['n']})")
    if res["n"]:
        ax[8].imshow(overlay_regions(img, res["labels"], res["ids"], res["flags"]))
    else:
        ax[8].imshow(img)
    ax[8].set_title(f"(i) Classified nuclei: TC = {res['tc']:.1f}% (pathologist {rec['gt_tc']:.0f}%)")
    for a in ax: a.axis("off")
    fig.suptitle(f"{rec['id']}  {tag}", fontsize=14, y=0.995)
    plt.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def best_mixed_window(res, win_tiles=8, tile=32):
    """Find the window whose tile densities are most heterogeneous (dense + sparse together)."""
    rm = res["radius_map"]; H, W = rm.shape
    gh, gw = H // tile, W // tile
    grid = np.full((gh, gw), np.nan)
    for i in range(gh):
        for j in range(gw):
            blk = rm[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile]
            if (blk > 0).any():
                grid[i, j] = blk[blk > 0].mean()
    best, pos = -1, (0, 0)
    for i in range(0, gh - win_tiles + 1):
        for j in range(0, gw - win_tiles + 1):
            w = grid[i:i + win_tiles, j:j + win_tiles]
            if np.isfinite(w).mean() >= 0.6 and np.nanstd(w) > best:
                best, pos = np.nanstd(w), (i * tile, j * tile)
    return pos, win_tiles * tile


def fig_radius_comparison(cfg, rec, maps, path):
    """Same field, same maps: fixed small radius, fixed large radius, adaptive radius."""
    pt, pc, dn = [np.asarray(m, np.float32) for m in maps]
    cfgs = [("fixed $r$ = %d" % cfg.r_min, ("fixed", cfg.r_min)), ("fixed $r$ = %d" % cfg.r_max, ("fixed", cfg.r_max)),
            ("adaptive (DCW)", ("adaptive", cfg.r_min, cfg.r_max))]
    runs = [(n, dcw_full(pt, pc, dn, rule=r, tile=cfg.tile, exclude_border=cfg.exclude_border)) for n, r in cfgs]
    (y0, x0), s = best_mixed_window(runs[2][1], tile=cfg.tile)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.3))
    crop = rec["image"][y0:y0 + s, x0:x0 + s]
    ax[0].imshow(crop); ax[0].set_title(f"Input ({s}x{s} px crop)")
    for a, (n, r) in zip(ax[1:], runs):
        lab = r["labels"][y0:y0 + s, x0:x0 + s]
        a.imshow(mark_boundaries(crop, lab, color=(1, 1, 0), mode="inner"))
        sd = r["coords"]
        sd = sd[(sd[:, 0] >= y0) & (sd[:, 0] < y0 + s) & (sd[:, 1] >= x0) & (sd[:, 1] < x0 + s)] \
            if len(sd) else sd
        if len(sd):
            a.scatter(sd[:, 1] - x0, sd[:, 0] - y0, s=14, c="red", linewidths=0)
        a.set_title(f"{n}: {len(np.unique(lab[lab > 0]))} instances in crop | field TC {r['tc']:.1f}%")
    for a in ax: a.axis("off")
    fig.suptitle(f"{rec['id']}: effect of the NMS radius rule on identical network outputs", y=1.0)
    plt.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_agreement(gt, pred, path, title):
    gt, pred = np.asarray(gt), np.asarray(pred)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    lim = [0, 100]
    ax[0].scatter(gt, pred, s=45, c="steelblue", edgecolors="k", lw=0.5)
    ax[0].plot(lim, lim, "r--", label="identity")
    m = metrics(gt, pred)
    ax[0].set(xlabel="Pathologist TC (%)", ylabel="Predicted TC (%)", xlim=lim, ylim=lim,
              title=f"r = {m['Pearson']:.2f}, MAE = {m['MAE']:.1f}%"); ax[0].legend()
    d = pred - gt; mu = (gt + pred) / 2; b, loa = d.mean(), 1.96 * d.std(ddof=1)
    ax[1].scatter(mu, d, s=45, c="steelblue", edgecolors="k", lw=0.5)
    for v, st in ((b, "-"), (b + loa, ":"), (b - loa, ":")):
        ax[1].axhline(v, color="r", ls=st)
    ax[1].set(xlabel="Mean of the two values (%)", ylabel="Predicted - pathologist (%)",
              title=f"Bland-Altman: bias {b:+.1f}, limits [{b - loa:.1f}, {b + loa:.1f}]")
    ax[2].hist(np.abs(d), bins=15, color="steelblue", edgecolor="k")
    ax[2].axvline(np.abs(d).mean(), color="r", ls="--")
    ax[2].set(xlabel="Absolute error (%)", ylabel="Cases", title="Error distribution")
    fig.suptitle(title); plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_mae_bars(table_rows, path):
    names = [r["name"] for r in table_rows]
    mae = np.array([r["m"]["MAE"] for r in table_rows])
    lo = mae - np.array([r["m"]["MAE_lo"] for r in table_rows])
    hi = np.array([r["m"]["MAE_hi"] for r in table_rows]) - mae
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.5))
    cols = ["#b0b0b0" if r["annot"] else "#1f4e79" for r in table_rows]
    ax.barh(range(len(names)), mae, xerr=[lo, hi], color=cols, edgecolor="k", capsize=3)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("MAE (%) with 95% bootstrap interval"); ax.grid(axis="x", alpha=0.3)
    ax.set_title("Grey bars use ground-truth annotation at inference")
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_training_curves(logs, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    E = min(len(l) for l in logs)
    stack = lambda c: np.stack([l[c].values[:E] for l in logs])
    ep = np.arange(1, E + 1)
    for l in logs:
        ax[0].plot(ep, l["val_loss"].values[:E], color="tab:orange", alpha=0.2)
    ax[0].plot(ep, stack("train_loss").mean(0), label="train (mean of folds)", color="tab:blue")
    ax[0].plot(ep, stack("val_loss").mean(0), label="validation (mean of folds)", color="tab:orange")
    ax[0].set(xlabel="Epoch", ylabel="Loss", title="Loss"); ax[0].legend()
    for c, lab, col in (("dice_tum", "tumor head", "tab:red"), ("dice_cell", "all-nuclei head", "tab:green")):
        s = stack(c)
        ax[1].plot(ep, s.mean(0), label=lab, color=col)
        ax[1].fill_between(ep, s.min(0), s.max(0), color=col, alpha=0.15)
    ax[1].set(xlabel="Epoch", ylabel="Validation Dice", title="Validation Dice (band = min/max over folds)")
    ax[1].legend()
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_ablation(df, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, eb in zip(ax, (False, True)):
        s = df[df.exclude_border == eb]
        fx = s[s.config.str.contains("tiled")]
        rr = lambda t: int(t.split("r=")[1].split(" ")[0])
        a.errorbar(fx.config.map(rr), fx.MAE, yerr=[fx.MAE - fx.MAE_lo, fx.MAE_hi - fx.MAE],
                   marker="o", capsize=3, label="fixed radius, tiled")
        gl = df[df.config.str.contains("global")]
        a.plot(gl.config.map(rr), gl.MAE, "s--", label="fixed radius, global (no tiles)")
        ad = s[s.config.str.startswith("adaptive") & ~s.config.str.contains("cross")]
        if len(ad):
            a.axhline(ad.MAE.min(), color="tab:red", label=f"adaptive, best of {len(ad)}")
        a.set(title=f"exclude_border = {eb}", xlabel="fixed NMS radius (px)"); a.grid(alpha=0.3)
    ax[0].set_ylabel("MAE (%), out-of-fold"); ax[0].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
