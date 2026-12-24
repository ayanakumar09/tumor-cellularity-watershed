# =============================================================================
#  DENSITY-CONDITIONED WATERSHED (DCW) FOR TUMOR CELLULARITY - PAIP 2023
#  Complete pipeline: data -> 4-head attention U-Net (K-fold CV) -> DCW and all
#  baselines -> ablations -> figures -> auto-filled result tables.
#
#  Run order on Kaggle:
#    1. Set QUICK_TEST = True below and run once (about 10-15 min). This checks
#       that every stage works on your GPU before the long run.
#    2. Set QUICK_TEST = False and run the full pipeline.
#
#  All results are written to OUTPUT_DIR:
#    results_table.tex / .csv      main comparison table, every cell filled
#    paired_tests_main.csv         DCW vs baselines with bootstrap intervals
#    ablation_radius.csv           fixed vs adaptive radius, both border settings
#    ablation_paired_tests.csv
#    per_case_predictions.csv      every case, every method
#    dataset_stats.csv             numbers for the dataset table
#    run_summary.txt               all headline numbers
#    training_curves.png, fig_pipeline_*.png, fig_radius_comparison.png,
#    fig_agreement.png, fig_mae_by_method.png, fig_ablation_radius.png
# =============================================================================

# %% ===================== CELL 1: imports and setup =========================
import os, sys, json, time, math, warnings
from collections import OrderedDict
import numpy as np
import pandas as pd
import matplotlib
if os.environ.get("SMOKE"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from skimage.segmentation import watershed, mark_boundaries
from skimage.feature import peak_local_max
from skimage.filters import gaussian, sobel
from skimage.exposure import equalize_adapthist
from sklearn.model_selection import KFold, train_test_split
warnings.filterwarnings("ignore")

SMOKE = bool(os.environ.get("SMOKE"))      # used only by the test harness
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torchvision
    from torch.utils.data import Dataset, DataLoader
    TORCH_OK = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    TORCH_OK = False
    DEVICE = None
print(f"torch available: {TORCH_OK} | device: {DEVICE}")


# %% ===================== CELL 2: configuration (EDIT HERE) =================
# ---- paths ----
GT_EXCEL_PATH     = "/kaggle/input/d/ayanakumar/paip-2023/PAIP/PAIP2023_Traning masks/3. Tumor_cellularity_mpp.xlsx"       # columns: ID, TC, MPP
RGB_IMAGE_DIR     = "/kaggle/input/d/ayanakumar/paip-2023/PAIP/PAIP2023_Training"
TUMOR_MASK_DIR    = "/kaggle/input/d/ayanakumar/paip-2023/binary_masks/binary_masks/tumor_binary"
NONTUMOR_MASK_DIR = "/kaggle/input/d/ayanakumar/paip-2023/binary_masks/binary_masks/non_tumor_binary"
IMAGE_EXT, MASK_EXT = ".png", ".tif"
MASK_SUFFIX, NONTUMOR_SUFFIX = "_tumor", "_nontumor"
OUTPUT_DIR        = "/kaggle/working/outputs"

# ---- run mode ----
QUICK_TEST = False            # True: 2 folds, 3 epochs, small ablation (pipeline check)

# ---- evaluation protocol ----
SEED       = 42
N_FOLDS    = 5                # case-level K-fold; every case is predicted out-of-fold
VAL_FRAC   = 0.15             # share of each training fold used for checkpoint selection

# ---- training ----
EPOCHS, BATCH, LR, WARMUP = 100, 4, 1e-4, 5
NUM_WORKERS = 2
PATCH, STRIDE, MIN_COV = 512, 256, 0.05     # native-resolution crops, cell coverage filter
USE_PRETRAINED = True         # tries ImageNet weights; falls back to random init and says so
USE_AMP = True
RUN_RESIZED_BASELINE = True   # trains the resized-input model

# ---- DCW ----
R_MIN, R_MAX, TILE = 3, 15, 32
W_GRAD, COMPACT = 0.3, 0.01
EXCLUDE_BORDER = False        # peak_local_max border exclusion inside tiles (see ablation)
FIXED_R = 10                  # a-priori radius for the fixed-radius baselines

# ---- ablation grid ----
FIXED_RADII      = [3, 5, 8, 10, 15]
ADAPTIVE_CONFIGS = [(3, 15), (3, 10), (5, 15)]
N_BOOT, N_JOBS   = 2000, 4

OVERRIDES = globals().get("OVERRIDES", {})         # test harness hook
for _k, _v in OVERRIDES.items():
    globals()[_k] = _v
if QUICK_TEST:
    EPOCHS, N_FOLDS = 3, 2
    FIXED_RADII, ADAPTIVE_CONFIGS, N_BOOT = [3, 10], [(3, 15)], 300

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)
if TORCH_OK:
    torch.manual_seed(SEED)
RUN_INFO = dict(quick_test=QUICK_TEST, n_folds=N_FOLDS, epochs=EPOCHS, seed=SEED,
                patch=PATCH, stride=STRIDE, r_min=R_MIN, r_max=R_MAX, tile=TILE,
                exclude_border=EXCLUDE_BORDER, fixed_r=FIXED_R)


# %% ===================== CELL 3: data loading ==============================
def load_ground_truth(path):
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


def read_mask(directory, cid, suffix, target_hw=None):
    for sfx in (suffix, ""):
        for ext in (MASK_EXT, ".tif", ".tiff", ".png"):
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


def probe_io(cid):
    """Time each file read for one case, so a slow source is visible."""
    for label, fn in (("image", lambda: np.array(Image.open(os.path.join(RGB_IMAGE_DIR, cid + IMAGE_EXT)).convert("RGB"))),
                      ("tumor mask", lambda: read_mask(TUMOR_MASK_DIR, cid, MASK_SUFFIX)),
                      ("non-tumor mask", lambda: read_mask(NONTUMOR_MASK_DIR, cid, NONTUMOR_SUFFIX))):
        t = time.time(); a = fn()
        print(f"  probe {cid} {label}: {time.time() - t:.2f}s, shape {None if a is None else a.shape}")


def _load_one(row):
    cid = row["ID"]
    ip = os.path.join(RGB_IMAGE_DIR, f"{cid}{IMAGE_EXT}")
    if not os.path.exists(ip):
        return cid, None, "missing image", 0.0
    img = np.array(Image.open(ip).convert("RGB"))
    hw = img.shape[:2]
    tum = read_mask(TUMOR_MASK_DIR, cid, MASK_SUFFIX, hw)
    non = read_mask(NONTUMOR_MASK_DIR, cid, NONTUMOR_SUFFIX, hw)
    if tum is None or non is None:
        return cid, None, f"missing mask (tumor={tum is not None}, non-tumor={non is not None})", 0.0
    overlap = float((tum & non).mean() * 100)
    non = non & ~tum                              # tumor takes priority where masks overlap
    rec = dict(id=cid, image=img, tumor=tum, nontumor=non, cell=tum | non,
               gt_tc=float(row["TC"]), mpp=float(row["MPP"]))
    return cid, rec, "", overlap


def load_cases(gt_df):
    from concurrent.futures import ThreadPoolExecutor
    rows = [r for _, r in gt_df.iterrows()]
    print("timing the first case:")
    probe_io(rows[0]["ID"])
    recs, n_overlap, t0 = OrderedDict(), 0, time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (cid, rec, msg, ov) in enumerate(ex.map(_load_one, rows), 1):
            if rec is None:
                print(f"\n  {cid}: {msg}")
            else:
                recs[cid] = rec; n_overlap += ov > 0
            print(f"  loaded {i}/{len(rows)} cases ({time.time() - t0:.0f}s)", end="\r")
    print(f"\nloaded {len(recs)} cases | cases with tumor/non-tumor overlap: {n_overlap}")
    return recs


# %% ===================== CELL 4: patches, augmentation, dataset ============
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def norm_img(img_u8):
    return ((img_u8.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def extract_patches(rec, size, stride, min_cov, keep_all=False):
    img, tum, cell = rec["image"], rec["tumor"], rec["cell"]
    H, W = img.shape[:2]
    ys = list(range(0, max(H - size, 0) + 1, stride))
    xs = list(range(0, max(W - size, 0) + 1, stride))
    if ys[-1] != max(H - size, 0): ys.append(max(H - size, 0))
    if xs[-1] != max(W - size, 0): xs.append(max(W - size, 0))
    out = []
    for y in ys:
        for x in xs:
            c = cell[y:y + size, x:x + size]
            if keep_all or c.mean() >= min_cov:
                out.append((img[y:y + size, x:x + size], tum[y:y + size, x:x + size], c))
    if not out:                                          # never return an empty list
        cy, cx = max((H - size) // 2, 0), max((W - size) // 2, 0)
        out.append((img[cy:cy + size, cx:cx + size], tum[cy:cy + size, cx:cx + size],
                    cell[cy:cy + size, cx:cx + size]))
    return out


def resized_sample(rec, size=512):
    im = np.array(Image.fromarray(rec["image"]).resize((size, size), Image.BILINEAR))
    rs = lambda m: np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(
        (size, size), Image.NEAREST)) > 127
    return (im, rs(rec["tumor"]), rs(rec["cell"]))


AUG_NOTES = []


def build_augmentation():
    try:
        import albumentations as A
    except ImportError:
        AUG_NOTES.append("albumentations missing: flips and rotations only")
        return None
    tf = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]

    def add(name, fn):
        try:
            tf.append(fn())
        except Exception as e:
            AUG_NOTES.append(f"{name} skipped ({type(e).__name__})")

    add("ElasticTransform", lambda: A.ElasticTransform(alpha=60, sigma=6, p=0.4))
    add("GridDistortion", lambda: A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.3))
    add("HueSaturationValue", lambda: A.HueSaturationValue(10, 20, 15, p=0.5))
    add("RandomBrightnessContrast", lambda: A.RandomBrightnessContrast(0.2, 0.2, p=0.5))
    add("CLAHE", lambda: A.CLAHE(clip_limit=3.0, p=0.3))
    add("GaussNoise", lambda: A.GaussNoise(p=0.3))
    add("GaussianBlur", lambda: A.GaussianBlur(blur_limit=(3, 5), p=0.2))

    def dropout():
        try:
            return A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.3)
        except Exception:
            return A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(16, 32),
                                   hole_width_range=(16, 32), p=0.3)
    add("CoarseDropout", dropout)
    return A.Compose(tf, additional_targets={"cell": "mask"})


if TORCH_OK:
    class PAIPDataset(Dataset):
        """Returns image, tumor mask, all-nuclei mask, marker map, density map."""
        def __init__(self, patches, augment=False):
            self.patches, self.augment = patches, augment
            self.aug = build_augmentation() if augment else None

        def __len__(self):
            return len(self.patches)

        def __getitem__(self, i):
            img, tum, cell = self.patches[i]
            img = img.copy(); tum = tum.astype(np.uint8); cell = cell.astype(np.uint8)
            if self.aug is not None:
                o = self.aug(image=img, mask=tum, cell=cell)
                img, tum, cell = o["image"], o["mask"], o["cell"]
            elif self.augment:
                k = np.random.randint(4)
                img, tum, cell = np.rot90(img, k).copy(), np.rot90(tum, k).copy(), np.rot90(cell, k).copy()
                if np.random.rand() < 0.5:
                    img, tum, cell = img[:, ::-1].copy(), tum[:, ::-1].copy(), cell[:, ::-1].copy()
            cellf = (cell > 0).astype(np.float32)
            d = distance_transform_edt(cellf)
            marker = (d / d.max()).astype(np.float32) if d.max() > 0 else np.zeros_like(cellf)
            dens = gaussian(cellf, sigma=5).astype(np.float32)      # absolute fill fraction
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0)
            return (torch.from_numpy(norm_img(img)), t(tum > 0), t(cellf), t(marker), t(dens))


# %% ===================== CELL 5: model =====================================
if TORCH_OK:
    class ConvBlock(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.b = nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        def forward(self, x): return self.b(x)

    class AttentionGate(nn.Module):
        """alpha = sigmoid(psi^T ReLU(Wg g + Wx x)); output = alpha * x"""
        def __init__(self, fg, fl, fint):
            super().__init__()
            self.wg = nn.Sequential(nn.Conv2d(fg, fint, 1), nn.BatchNorm2d(fint))
            self.wx = nn.Sequential(nn.Conv2d(fl, fint, 1), nn.BatchNorm2d(fint))
            self.psi = nn.Sequential(nn.Conv2d(fint, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        def forward(self, g, x):
            return x * self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))

    _PRETRAIN_WARNED = [False]

    class FourHeadAttnUNet(nn.Module):
        """ResNet-34 encoder, attention-gated skips, four 1x1 heads on one shared tensor.
        forward() returns LOGITS (tumor, all-nuclei, marker, density), each (B,1,H,W)."""
        def __init__(self, pretrained=True):
            super().__init__()
            self.pretrained_loaded = False
            r = None
            if pretrained:
                try:
                    r = torchvision.models.resnet34(
                        weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
                    self.pretrained_loaded = True
                except Exception as e:
                    if not _PRETRAIN_WARNED[0]:
                        print(f"  !! ImageNet weights unavailable ({type(e).__name__}); "
                              f"using random init. Enable Internet in Kaggle settings to fix.")
                        _PRETRAIN_WARNED[0] = True
            if r is None:
                r = torchvision.models.resnet34(weights=None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # 64  @ 1/2
            self.pool = r.maxpool
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.up4 = nn.ConvTranspose2d(512, 256, 2, 2); self.ag4 = AttentionGate(256, 256, 128); self.d4 = ConvBlock(512, 256)
            self.up3 = nn.ConvTranspose2d(256, 128, 2, 2); self.ag3 = AttentionGate(128, 128, 64);  self.d3 = ConvBlock(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, 2);  self.ag2 = AttentionGate(64, 64, 32);    self.d2 = ConvBlock(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 64, 2, 2);   self.ag1 = AttentionGate(64, 64, 32);    self.d1 = ConvBlock(128, 64)
            self.up0 = nn.ConvTranspose2d(64, 32, 2, 2);   self.d0 = ConvBlock(32, 32)
            self.heads = nn.ModuleList([nn.Conv2d(32, 1, 1) for _ in range(4)])

        def encoder_parameters(self):
            mods = [self.stem, self.l1, self.l2, self.l3, self.l4]
            return [p for m in mods for p in m.parameters()]

        def forward(self, x):
            e0 = self.stem(x); e1 = self.l1(self.pool(e0)); e2 = self.l2(e1)
            e3 = self.l3(e2);  e4 = self.l4(e3)
            d = self.up4(e4); d = self.d4(torch.cat([self.ag4(d, e3), d], 1))
            d = self.up3(d);  d = self.d3(torch.cat([self.ag3(d, e2), d], 1))
            d = self.up2(d);  d = self.d2(torch.cat([self.ag2(d, e1), d], 1))
            d = self.up1(d);  d = self.d1(torch.cat([self.ag1(d, e0), d], 1))
            d = self.d0(self.up0(d))
            return tuple(h(d) for h in self.heads)

    # ---- losses ----
    def focal_loss(logits, target, alpha=0.75, gamma=2.0):
        p = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.where(target > 0.5, p, 1 - p)
        at = torch.where(target > 0.5, torch.full_like(p, alpha), torch.full_like(p, 1 - alpha))
        return (at * (1 - pt) ** gamma * bce).mean()

    def dice_loss(logits, target, eps=1.0):
        p = torch.sigmoid(logits).flatten(1); t = target.flatten(1)
        return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()

    LAMBDAS = (1.0, 1.0, 0.4, 0.2)

    def total_loss(out, tum, cell, marker, dens):
        lt = focal_loss(out[0], tum) + dice_loss(out[0], tum)
        lc = focal_loss(out[1], cell) + dice_loss(out[1], cell)
        m = cell > 0.5                                         # marker MSE only on nuclei pixels
        pm = torch.sigmoid(out[2])
        lm = ((pm - marker) ** 2)[m].mean() if m.any() else pm.mean() * 0
        ld = F.mse_loss(torch.sigmoid(out[3]), dens)
        return LAMBDAS[0] * lt + LAMBDAS[1] * lc + LAMBDAS[2] * lm + LAMBDAS[3] * ld

    def lr_factor(e, total):
        if e < WARMUP:
            return (e + 1) / WARMUP
        prog = (e - WARMUP) / max(total - WARMUP, 1)
        floor = 1e-6 / LR
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

    def make_scaler(enabled):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except Exception:
            return torch.cuda.amp.GradScaler(enabled=enabled)

    def train_model(train_patches, val_patches, tag, epochs=None):
        epochs = epochs or EPOCHS
        use_amp = USE_AMP and DEVICE.type == "cuda"
        model = FourHeadAttnUNet(pretrained=USE_PRETRAINED).to(DEVICE)
        enc = model.encoder_parameters(); enc_ids = {id(p) for p in enc}
        dec = [p for p in model.parameters() if id(p) not in enc_ids]
        enc_lr = LR * 0.1 if model.pretrained_loaded else LR
        opt = torch.optim.AdamW([{"params": enc, "lr": enc_lr}, {"params": dec, "lr": LR}],
                                weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_factor(e, epochs))
        scaler = make_scaler(use_amp)
        tl = DataLoader(PAIPDataset(train_patches, True), batch_size=BATCH, shuffle=True,
                        num_workers=NUM_WORKERS, drop_last=len(train_patches) >= BATCH,
                        pin_memory=DEVICE.type == "cuda")
        vl = DataLoader(PAIPDataset(val_patches, False), batch_size=BATCH, shuffle=False,
                        num_workers=NUM_WORKERS)
        log, best, best_path = [], -1.0, os.path.join(OUTPUT_DIR, f"best_{tag}.pth")
        t0 = time.time()
        for ep in range(1, epochs + 1):
            model.train(); run = 0.0; nb = 0
            for img, tum, cell, mk, dn in tl:
                img, tum, cell, mk, dn = [a.to(DEVICE, non_blocking=True) for a in (img, tum, cell, mk, dn)]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    out = model(img)
                loss = total_loss([o.float() for o in out], tum, cell, mk, dn)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                run += loss.item(); nb += 1
            sched.step()
            model.eval(); vloss = 0.0; vn = 0
            acc = {k: np.zeros(3) for k in ("tum", "cell")}      # intersection, sum_pred, sum_true
            with torch.no_grad():
                for img, tum, cell, mk, dn in vl:
                    img, tum, cell, mk, dn = [a.to(DEVICE) for a in (img, tum, cell, mk, dn)]
                    out = [o.float() for o in model(img)]
                    vloss += total_loss(out, tum, cell, mk, dn).item(); vn += 1
                    for k, (o, g) in {"tum": (out[0], tum), "cell": (out[1], cell)}.items():
                        pb = (torch.sigmoid(o) > 0.5).float()
                        acc[k] += [(pb * g).sum().item(), pb.sum().item(), g.sum().item()]
            dsc = {k: (2 * v[0] + 1) / (v[1] + v[2] + 1) for k, v in acc.items()}
            row = dict(epoch=ep, train_loss=run / max(nb, 1), val_loss=vloss / max(vn, 1),
                       dice_tum=dsc["tum"], dice_cell=dsc["cell"],
                       lr=opt.param_groups[-1]["lr"])
            log.append(row)
            score = dsc["tum"] + dsc["cell"]
            if score > best:
                best = score; torch.save(model.state_dict(), best_path); row["best"] = True
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"    [{tag}] ep {ep:3d}/{epochs} train {row['train_loss']:.3f} "
                      f"val {row['val_loss']:.3f} Dice tum {dsc['tum']:.3f} cell {dsc['cell']:.3f} "
                      f"({time.time() - t0:.0f}s)")
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        return model, pd.DataFrame(log)

    @torch.no_grad()
    def predict_field(model, img_u8, tile=512, stride=256):
        """Overlap-averaged inference. Returns P_tum, P_cell, D as float16 (H, W)."""
        model.eval()
        H, W = img_u8.shape[:2]
        ys = list(range(0, max(H - tile, 0) + 1, stride))
        xs = list(range(0, max(W - tile, 0) + 1, stride))
        if ys[-1] != max(H - tile, 0): ys.append(max(H - tile, 0))
        if xs[-1] != max(W - tile, 0): xs.append(max(W - tile, 0))
        acc = np.zeros((3, H, W), np.float32); cnt = np.zeros((H, W), np.float32)
        pos = [(y, x) for y in ys for x in xs]
        use_amp = USE_AMP and DEVICE.type == "cuda"
        for i in range(0, len(pos), 4):
            chunk = pos[i:i + 4]
            batch = torch.from_numpy(np.stack(
                [norm_img(img_u8[y:y + tile, x:x + tile]) for y, x in chunk])).to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                out = model(batch)
            maps = [torch.sigmoid(out[k].float()).cpu().numpy() for k in (0, 1, 3)]
            for j, (y, x) in enumerate(chunk):
                for k in range(3):
                    acc[k, y:y + tile, x:x + tile] += maps[k][j, 0]
                cnt[y:y + tile, x:x + tile] += 1
        acc /= np.maximum(cnt, 1)
        return acc[0].astype(np.float16), acc[1].astype(np.float16), acc[2].astype(np.float16)


def simulate_maps(rec, rng):
    """Stand-in for the network, used only by the test harness."""
    f = lambda m, s: np.clip(gaussian(m.astype(np.float32), s) * 1.4
                             + rng.normal(0, 0.03, m.shape), 0, 1).astype(np.float16)
    return f(rec["tumor"], 1.0), f(rec["cell"], 1.0), \
        gaussian(rec["cell"].astype(np.float32), 5).astype(np.float16)


# %% ===================== CELL 6: DCW and baselines =========================
def elevation_from(p, w=W_GRAD):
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
    """DCW: Omega from P_cell, classification by the predicted tumor map."""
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
    """Watershed instance count inside a binary region (used for the GT-mask counting rows)."""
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


# %% ===================== CELL 7: metrics and statistics ====================
def icc21(a, b):
    X = np.c_[np.asarray(a, float), np.asarray(b, float)]
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def boot_ci(v, n_boot=None, seed=0):
    n_boot = n_boot or N_BOOT
    rng = np.random.default_rng(seed); v = np.asarray(v, float); n = len(v)
    bs = np.array([v[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return np.percentile(bs, [2.5, 97.5])


def paired_boot(ae_a, ae_b, n_boot=None, seed=1):
    n_boot = n_boot or N_BOOT
    d = np.asarray(ae_a, float) - np.asarray(ae_b, float)
    rng = np.random.default_rng(seed); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(bs, [2.5, 97.5])


def metrics(gt, pred):
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    err = pred - gt
    out = dict(MAE=np.abs(err).mean(), RMSE=np.sqrt((err ** 2).mean()), Bias=err.mean(),
               Over=float((err > 0).mean()))
    ok = len(gt) > 2 and np.std(pred) > 0
    out["Pearson"] = pearsonr(gt, pred)[0] if ok else np.nan
    out["Spearman"] = spearmanr(gt, pred)[0] if ok else np.nan
    out["ICC"] = icc21(gt, pred) if ok else np.nan
    out["MAE_lo"], out["MAE_hi"] = boot_ci(np.abs(err))
    return out


def lofo_calibrate(pred, gt, fold_of):
    """Linear recalibration fitted on the other folds' out-of-fold predictions."""
    pred, gt, fold_of = map(np.asarray, (pred, gt, fold_of))
    out = np.zeros_like(pred, float)
    for k in np.unique(fold_of):
        m = fold_of == k
        a, b = np.polyfit(pred[~m], gt[~m], 1)
        out[m] = np.clip(a * pred[m] + b, 0, 100)
    a, b = np.polyfit(pred, gt, 1)
    return out, (a, b)


def dice_np(p, g):
    return (2.0 * (p & g).sum() + 1) / (p.sum() + g.sum() + 1)


# %% ===================== CELL 8: figures ===================================
def overlay_regions(img, labels, ids, flags, alpha=0.5):
    tum_id = np.zeros(labels.max() + 1, bool)
    non_id = np.zeros(labels.max() + 1, bool)
    tum_id[ids[flags]] = True; non_id[ids[~flags]] = True
    tum_px, non_px = tum_id[labels], non_id[labels]
    out = img.astype(np.float32) / 255.0
    out[tum_px] = (1 - alpha) * out[tum_px] + alpha * np.array([0.9, 0.1, 0.1])
    out[non_px] = (1 - alpha) * out[non_px] + alpha * np.array([0.1, 0.3, 0.9])
    return mark_boundaries(out, labels, color=(1, 1, 0), mode="inner")


def fig_pipeline(rec, maps, path, tag=""):
    """Whole-field figure: input -> annotation -> maps -> radius -> seeds -> instances -> TC."""
    pt, pc, dn = [np.asarray(m, np.float32) for m in maps]
    res = dcw_full(pt, pc, dn)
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
    im = ax[5].imshow(rm, cmap="RdYlGn_r", vmin=R_MIN, vmax=R_MAX)
    plt.colorbar(im, ax=ax[5], fraction=0.046, pad=0.02)
    ax[5].set_title(f"(f) Adaptive NMS radius $r_T$ ({R_MIN}-{R_MAX} px)")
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
    plt.show(); plt.close(fig)


def best_mixed_window(res, win_tiles=8, tile=TILE):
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


def fig_radius_comparison(rec, maps, path):
    """Same field, same maps: fixed small radius, fixed large radius, adaptive radius."""
    pt, pc, dn = [np.asarray(m, np.float32) for m in maps]
    cfgs = [("fixed $r$ = %d" % R_MIN, ("fixed", R_MIN)), ("fixed $r$ = %d" % R_MAX, ("fixed", R_MAX)),
            ("adaptive (DCW)", ("adaptive", R_MIN, R_MAX))]
    runs = [(n, dcw_full(pt, pc, dn, rule=r)) for n, r in cfgs]
    (y0, x0), s = best_mixed_window(runs[2][1])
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
    plt.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.show(); plt.close(fig)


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
    fig.suptitle(title); plt.tight_layout(); fig.savefig(path, dpi=150); plt.show(); plt.close(fig)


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
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.show(); plt.close(fig)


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
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.show(); plt.close(fig)


# %% ===================== CELL 9: run the experiment ========================
T_START = time.time()
GT_DF = load_ground_truth(GT_EXCEL_PATH)
REC = load_cases(GT_DF)
CASE_IDS = list(REC.keys())
assert len(CASE_IDS) >= N_FOLDS * 2, "too few cases loaded - check the paths above"
GT = np.array([REC[c]["gt_tc"] for c in CASE_IDS])
print(f"image size of first case: {REC[CASE_IDS[0]]['image'].shape}")

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLD_OF, FOLDS = {}, []
for k, (tr, te) in enumerate(kf.split(CASE_IDS)):
    tr_ids = [CASE_IDS[i] for i in tr]; te_ids = [CASE_IDS[i] for i in te]
    tr_ids, va_ids = train_test_split(tr_ids, test_size=VAL_FRAC, random_state=SEED + k)
    FOLDS.append(dict(train=tr_ids, val=va_ids, test=te_ids))
    for c in te_ids: FOLD_OF[c] = k
    print(f"fold {k}: train {len(tr_ids)} | val {len(va_ids)} | test {len(te_ids)}")

OOF = {}                  # case id -> (P_tum, P_cell, D) from the model that never saw the case
RESIZED_TC = {}           # case id -> TC from the resized-input percentile baseline
LOGS, FOLD_INFO = [], []
rng_sim = np.random.default_rng(SEED)

for k, fd in enumerate(FOLDS):
    print(f"\n===== FOLD {k + 1}/{N_FOLDS} =====")
    tr_patches = [p for c in fd["train"] for p in extract_patches(REC[c], PATCH, STRIDE, MIN_COV)]
    va_patches = [p for c in fd["val"] for p in extract_patches(REC[c], PATCH, PATCH, 0, keep_all=True)]
    print(f"  patches: train {len(tr_patches)} | val {len(va_patches)}")
    if TORCH_OK and not SMOKE:
        model, log = train_model(tr_patches, va_patches, f"fold{k}")
        LOGS.append(log)
        FOLD_INFO.append(dict(fold=k, n_train_patches=len(tr_patches), n_val_patches=len(va_patches),
                              pretrained=model.pretrained_loaded,
                              best_epoch=int(log.assign(s=log.dice_tum + log.dice_cell).s.idxmax() + 1),
                              best_val_loss=float(log.val_loss.min()),
                              best_val_loss_epoch=int(log.val_loss.idxmin() + 1),
                              dice_tum=float(log.dice_tum.max()), dice_cell=float(log.dice_cell.max())))
        log.to_csv(os.path.join(OUTPUT_DIR, f"training_log_fold{k}.csv"), index=False)
        for c in fd["test"]:
            OOF[c] = predict_field(model, REC[c]["image"], PATCH, STRIDE)
        del model
        if DEVICE.type == "cuda": torch.cuda.empty_cache()
        if RUN_RESIZED_BASELINE:
            rtr = [resized_sample(REC[c]) for c in fd["train"]]
            rva = [resized_sample(REC[c]) for c in fd["val"]]
            mr, _ = train_model(rtr, rva, f"resized_fold{k}")
            half = lambda r: max(2, int(round(r * 0.5)))        # radii halved: image is half-size
            for c in fd["test"]:
                im512 = resized_sample(REC[c])[0]
                p512 = predict_field(mr, im512, 512, 512)
                RESIZED_TC[c] = dcw_percentile(p512[0], p512[2],
                                               rule=("adaptive", half(R_MIN), half(R_MAX)))
            del mr
            if DEVICE.type == "cuda": torch.cuda.empty_cache()
    else:                                                   # test harness: simulated network
        for c in fd["test"]:
            OOF[c] = simulate_maps(REC[c], rng_sim)
            half_maps = [np.array(Image.fromarray(np.asarray(m, np.float32)).resize(
                (REC[c]["image"].shape[1] // 2, REC[c]["image"].shape[0] // 2))) for m in OOF[c]]
            RESIZED_TC[c] = dcw_percentile(half_maps[0], half_maps[2],
                                           rule=("adaptive", 2, 8))
        LOGS.append(pd.DataFrame(dict(epoch=[1, 2], train_loss=[1., .8], val_loss=[1., .9],
                                      dice_tum=[.3, .5], dice_cell=[.4, .6], lr=[1e-4, 1e-5])))
        FOLD_INFO.append(dict(fold=k, n_train_patches=len(tr_patches), n_val_patches=len(va_patches),
                              pretrained=False, best_epoch=2, best_val_loss=.9, best_val_loss_epoch=2,
                              dice_tum=.5, dice_cell=.6))
print(f"\nout-of-fold maps ready for {len(OOF)} cases | elapsed {(time.time() - T_START) / 60:.1f} min")
RUN_INFO["pretrained_loaded"] = bool(FOLD_INFO and FOLD_INFO[0]["pretrained"])
RUN_INFO["augmentation_notes"] = AUG_NOTES


# %% ===================== CELL 10: evaluate every method ====================
from joblib import Parallel, delayed


def per_case(cid):
    rec = REC[cid]
    pt, pc, dn = [np.asarray(m, np.float32) for m in OOF[cid]]
    o = {}
    o["area_pred_raw"] = min(100.0, 100.0 * (pt > 0.5).sum() / max((pc > 0.5).sum(), 1))
    o["area_gt_raw"] = 100.0 * rec["tumor"].sum() / max(rec["cell"].sum(), 1)
    d = dcw_full(pt, pc, dn)
    o.update(dcw=d["tc"], n_total=d["n"], n_tumor=d["nt"])
    f = dcw_full(pt, pc, dn, rule=("fixed", FIXED_R), global_mode=True)
    o.update(fixed_global=f["tc"], fixed_n=f["n"])
    o["dcw_percentile"] = dcw_percentile(pt, dn)
    el_net, el_img = elevation_from(pc), image_elevation(rec["image"])
    nt_n, nn_n = count_instances(rec["tumor"], el_net), count_instances(rec["nontumor"], el_net)
    nt_i, nn_i = count_instances(rec["tumor"], el_img), count_instances(rec["nontumor"], el_img)
    o.update(gtcount_net=gt_count_tc(nt_n, nn_n), gtcount_img=gt_count_tc(nt_i, nn_i),
             gt_nuclei_net=nt_n + nn_n)
    o["dice_tum"] = dice_np(pt > 0.5, rec["tumor"])
    o["dice_cell"] = dice_np(pc > 0.5, rec["cell"])
    return o


print("evaluating all methods on out-of-fold maps ...")
rows = Parallel(n_jobs=N_JOBS, backend="threading")(delayed(per_case)(c) for c in CASE_IDS)
PC = pd.DataFrame(rows, index=CASE_IDS)
PC["gt_tc"] = GT
PC["fold"] = [FOLD_OF[c] for c in CASE_IDS]
PC["dcw_percentile_resized"] = [RESIZED_TC.get(c, np.nan) for c in CASE_IDS]
fold_arr = PC["fold"].values
PC["area_pred_cal"], cal_pred = lofo_calibrate(PC["area_pred_raw"], GT, fold_arr)
PC["area_gt_cal"], cal_gt = lofo_calibrate(PC["area_gt_raw"], GT, fold_arr)
PC["dcw_cal"], cal_dcw = lofo_calibrate(PC["dcw"], GT, fold_arr)
PC["abs_err_dcw"] = np.abs(PC["dcw"] - GT)
PC.to_csv(os.path.join(OUTPUT_DIR, "per_case_predictions.csv"))

SPEC = [  # (key, name for the table, annotation used at inference?, group)
    ("area_pred_cal", "U-Net, area ratio of predicted masks (linear fit)", False, "ref"),
    ("area_gt_raw", "Area ratio of ground-truth masks", True, "ref"),
    ("area_gt_cal", "Area ratio of ground-truth masks (linear fit)", True, "ref"),
    ("dcw_percentile_resized", "DCW, percentile classification, resized input", False, "var"),
    ("dcw_percentile", "DCW, percentile classification, native crops", False, "var"),
    ("gtcount_img", "Watershed counts in GT masks, image-only elevation", True, "var"),
    ("gtcount_net", "Watershed counts in GT masks, network elevation", True, "var"),
    ("fixed_global", f"Fixed-radius watershed (r = {FIXED_R}), predicted maps", False, "prop"),
    ("dcw", "DCW (proposed)", False, "prop"),
    ("dcw_cal", "DCW with linear recalibration", False, "prop"),
]
TABLE = []
for key, name, annot, grp in SPEC:
    if PC[key].isna().all():
        continue
    TABLE.append(dict(key=key, name=name, annot=annot, group=grp, m=metrics(GT, PC[key].values)))
RES = pd.DataFrame([dict(method=r["name"], annotation_at_inference=r["annot"],
                         **{k: v for k, v in r["m"].items()}) for r in TABLE])
RES.to_csv(os.path.join(OUTPUT_DIR, "results_table.csv"), index=False)
pd.set_option("display.width", 220, "display.max_columns", 30)
print("\n" + RES.round(2).to_string(index=False))

# ---- paired comparisons of DCW against the baselines ----
ae = lambda key: np.abs(PC[key].values - GT)
paired = []
for other in ("area_gt_raw", "area_gt_cal", "area_pred_cal", "fixed_global", "dcw_percentile", "dcw_cal"):
    d, ci = paired_boot(ae("dcw"), ae(other))
    paired.append(dict(comparison=f"DCW minus {other}", mae_diff=d, ci_lo=ci[0], ci_hi=ci[1],
                       significant=bool(ci[1] < 0 or ci[0] > 0)))
PAIRED = pd.DataFrame(paired)
PAIRED.to_csv(os.path.join(OUTPUT_DIR, "paired_tests_main.csv"), index=False)
print("\nPaired bootstrap (negative = DCW has the lower MAE; significant if the interval excludes 0):")
print(PAIRED.round(2).to_string(index=False))


# %% ===================== CELL 11: radius ablation ==========================
print("\nradius ablation (identical network outputs, only the radius rule changes) ...")


def run_cfg(rule, tile, glob, eb, cross=False):
    def one(cid):
        pt, pc, dn = [np.asarray(m, np.float32) for m in OOF[cid]]
        r = dcw_full(pt, pc, dn, rule=rule, tile=tile, exclude_border=eb,
                     global_mode=glob, cross_tile=cross)
        return r["tc"], r["n"]
    res = Parallel(n_jobs=N_JOBS, backend="threading")(delayed(one)(c) for c in CASE_IDS)
    return np.array([x[0] for x in res]), np.array([x[1] for x in res])


ABL_CFGS = [(f"adaptive r={a}-{b}", ("adaptive", a, b), TILE, False, False) for a, b in ADAPTIVE_CONFIGS]
ABL_CFGS += [(f"adaptive r={R_MIN}-{R_MAX} + cross-tile suppression", ("adaptive", R_MIN, R_MAX), TILE, False, True)]
ABL_CFGS += [(f"fixed r={r} (tiled)", ("fixed", r), TILE, False, False) for r in FIXED_RADII]
abl_rows, abl_ae = [], {}
for name, rule, tile, glob, cross in ABL_CFGS:
    for eb in (False, True):
        tc, nn = run_cfg(rule, tile, glob, eb, cross)
        m = metrics(GT, tc)
        abl_rows.append(dict(config=name, exclude_border=eb, **m, median_cells=float(np.median(nn))))
        abl_ae[(name, eb)] = np.abs(tc - GT)
        print(f"  {name:<44} exclude_border={eb!s:<5} MAE {m['MAE']:6.2f}  r {m['Pearson']:5.2f}  "
              f"median cells {np.median(nn):5.0f}")
for r in FIXED_RADII:                                  # classical global baseline, no tiling
    tc, nn = run_cfg(("fixed", r), TILE, True, False)
    m = metrics(GT, tc)
    abl_rows.append(dict(config=f"fixed r={r} (global)", exclude_border=False, **m,
                         median_cells=float(np.median(nn))))
    abl_ae[(f"fixed r={r} (global)", False)] = np.abs(tc - GT)
ABL = pd.DataFrame(abl_rows)
ABL.to_csv(os.path.join(OUTPUT_DIR, "ablation_radius.csv"), index=False)

tests = []
for eb in (False, True):
    fixed_keys = [k for k in abl_ae if k[1] == eb and k[0].startswith("fixed") and "tiled" in k[0]]
    best = min(fixed_keys, key=lambda k: abl_ae[k].mean())
    for k in abl_ae:
        if k[1] == eb and k[0].startswith("adaptive"):
            d, ci = paired_boot(abl_ae[k], abl_ae[best])
            tests.append(dict(exclude_border=eb, adaptive=k[0], best_fixed=best[0],
                              mae_adaptive=abl_ae[k].mean(), mae_best_fixed=abl_ae[best].mean(),
                              diff=d, ci_lo=ci[0], ci_hi=ci[1],
                              adaptive_significantly_better=bool(ci[1] < 0)))
ABL_T = pd.DataFrame(tests)
ABL_T.to_csv(os.path.join(OUTPUT_DIR, "ablation_paired_tests.csv"), index=False)
print("\nAdaptive vs best fixed radius (paired bootstrap):")
print(ABL_T.round(2).to_string(index=False))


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
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.show(); plt.close(fig)


fig_ablation(ABL, os.path.join(OUTPUT_DIR, "fig_ablation_radius.png"))


# %% ===================== CELL 12: figures ==================================
print("\nfigures ...")
order = PC.sort_values("gt_tc").index.tolist()
picks = OrderedDict([("lowest TC", order[0]), ("median TC", order[len(order) // 2]),
                     ("highest TC", order[-1]), ("largest DCW error", PC["abs_err_dcw"].idxmax())])
for tag, cid in picks.items():
    fig_pipeline(REC[cid], OOF[cid], os.path.join(OUTPUT_DIR, f"fig_pipeline_{cid}.png"), tag=f"({tag})")
fig_radius_comparison(REC[picks["median TC"]], OOF[picks["median TC"]],
                      os.path.join(OUTPUT_DIR, "fig_radius_comparison.png"))
fig_agreement(GT, PC["dcw"].values, os.path.join(OUTPUT_DIR, "fig_agreement.png"),
              "DCW vs pathologist TC (out-of-fold, all cases)")
fig_agreement(GT, PC["gtcount_net"].values, os.path.join(OUTPUT_DIR, "fig_agreement_gt_counting.png"),
              "Watershed counts inside ground-truth masks (annotation used)")
fig_mae_bars(TABLE, os.path.join(OUTPUT_DIR, "fig_mae_by_method.png"))
fig_training_curves(LOGS, os.path.join(OUTPUT_DIR, "training_curves.png"))


# %% ===================== CELL 13: result tables and numbers =================
def fnum(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "---"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


groups = {"ref": [], "var": [], "prop": []}
for i, r in enumerate(TABLE):
    groups[r["group"]].append(r)
tex, num = [], 0
for g in ("ref", "var", "prop"):
    for r in groups[g]:
        num += 1; m = r["m"]
        bold = (r["key"] == "dcw")
        b = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
        tex.append(" & ".join([
            str(num), b(r["name"].replace("%", "\\%")), b("Yes" if r["annot"] else "No"),
            b(f"{m['MAE']:.2f} [{m['MAE_lo']:.2f}, {m['MAE_hi']:.2f}]"), b(fnum(m["RMSE"])),
            b(fnum(m["Pearson"])), b(fnum(m["Spearman"])), b(fnum(m["Bias"], 2, True)),
            b(fnum(m["ICC"]))]) + " \\\\")
    tex.append("\\midrule")
with open(os.path.join(OUTPUT_DIR, "results_table.tex"), "w") as f:
    f.write("% Columns: Row & Method & Annotation at inference & "
            "MAE [95% CI] & RMSE & Pearson & Spearman & Bias & ICC(2,1)\n")
    f.write("\n".join(tex[:-1]) + "\n")

ds = dict(
    n_cases=len(CASE_IDS), tc_min=GT.min(), tc_max=GT.max(), tc_mean=GT.mean(),
    tumor_cov_min=100 * min(REC[c]["tumor"].mean() for c in CASE_IDS),
    tumor_cov_max=100 * max(REC[c]["tumor"].mean() for c in CASE_IDS),
    cell_cov_min=100 * min(REC[c]["cell"].mean() for c in CASE_IDS),
    cell_cov_max=100 * max(REC[c]["cell"].mean() for c in CASE_IDS),
    median_instances_gt_masks=float(PC["gt_nuclei_net"].median()),
    median_instances_dcw=float(PC["n_total"].median()),
    field_px=str(REC[CASE_IDS[0]]["image"].shape[:2]))
pd.Series(ds).to_csv(os.path.join(OUTPUT_DIR, "dataset_stats.csv"), header=["value"])

dm = metrics(GT, PC["dcw"].values)
top = PC.assign(err=PC["dcw"] - PC["gt_tc"]).sort_values("abs_err_dcw", ascending=False).head(5)
fi = pd.DataFrame(FOLD_INFO)
lines = [
    "RUN SUMMARY (all out-of-fold unless stated)",
    f"cases: {len(CASE_IDS)} | folds: {N_FOLDS} | epochs per fold: {EPOCHS} | quick_test: {QUICK_TEST}",
    f"ImageNet weights loaded: {RUN_INFO['pretrained_loaded']}",
    f"augmentation notes: {AUG_NOTES if AUG_NOTES else 'none (full augmentation set used)'}",
    "",
    "[Dataset table]",
    *(f"  {k}: {v}" for k, v in ds.items()),
    "",
    "[Training]",
    f"  training patches per fold: {fi.n_train_patches.tolist()}",
    f"  best epoch per fold (by mean val Dice): {fi.best_epoch.tolist()}",
    f"  lowest val loss per fold: {[round(x, 3) for x in fi.best_val_loss]} at epochs {fi.best_val_loss_epoch.tolist()}",
    f"  best val Dice, tumor head: {fi.dice_tum.round(3).tolist()}  mean {fi.dice_tum.mean():.3f}",
    f"  best val Dice, all-nuclei head: {fi.dice_cell.round(3).tolist()}  mean {fi.dice_cell.mean():.3f}",
    f"  full-field Dice on held-out cases: tumor {PC.dice_tum.mean():.3f} +/- {PC.dice_tum.std():.3f}, "
    f"all-nuclei {PC.dice_cell.mean():.3f} +/- {PC.dice_cell.std():.3f}",
    "",
    "[DCW headline]",
    f"  MAE {dm['MAE']:.2f}% [{dm['MAE_lo']:.2f}, {dm['MAE_hi']:.2f}] | RMSE {dm['RMSE']:.2f}% | "
    f"Pearson {dm['Pearson']:.3f} | Spearman {dm['Spearman']:.3f} | ICC(2,1) {dm['ICC']:.3f}",
    f"  mean signed bias {dm['Bias']:+.2f} points | over-predicted in {int(round(dm['Over'] * len(GT)))} of {len(GT)} cases",
    f"  linear recalibration (fit on all cases, for reference): TC_cal = {cal_dcw[0]:.3f} * TC_pred + {cal_dcw[1]:.2f}",
    "",
    "[Five largest DCW errors: id, pathologist, predicted, instances]",
    *(f"  {i}: {r.gt_tc:.0f}% -> {r.dcw:.1f}% (N = {int(r.n_total)})" for i, r in top.iterrows()),
    f"  smallest instance count in the cohort: {PC.n_total.idxmin()} with {int(PC.n_total.min())}",
    "",
    "[Where the annotation-assisted rows come from]",
    f"  GT-mask counting, network elevation: MAE {metrics(GT, PC.gtcount_net.values)['MAE']:.2f}%, "
    f"absolute errors below 10 points in {int((np.abs(PC.gtcount_net - GT) < 10).sum())} of {len(GT)} cases",
    "",
    "[Radius ablation]  see ablation_radius.csv and ablation_paired_tests.csv",
    f"  seeds are dropped near tile edges when exclude_border=True. Median instance count of "
    f"adaptive r={R_MIN}-{R_MAX}: "
    f"{ABL[(ABL.config == f'adaptive r={R_MIN}-{R_MAX}') & (~ABL.exclude_border)].median_cells.iloc[0]:.0f} "
    f"(False) vs {ABL[(ABL.config == f'adaptive r={R_MIN}-{R_MAX}') & (ABL.exclude_border)].median_cells.iloc[0]:.0f} (True)",
]
with open(os.path.join(OUTPUT_DIR, "run_summary.txt"), "w") as f:
    f.write("\n".join(lines))
json.dump(RUN_INFO, open(os.path.join(OUTPUT_DIR, "run_config.json"), "w"), indent=2, default=str)
print("\n".join(lines))
print(f"\nDONE in {(time.time() - T_START) / 60:.1f} min. Files are in {OUTPUT_DIR}")
