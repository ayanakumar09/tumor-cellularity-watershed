"""Training loop with warm-up + cosine schedule, AMP and best-Dice checkpointing."""
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import PAIPDataset, seed_worker
from .losses import total_loss
from .model import FourHeadAttnUNet


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_factor(e, total, lr, warmup):
    """Linear warm-up, then cosine decay to an absolute floor of 1e-6."""
    if e < warmup:
        return (e + 1) / warmup
    prog = (e - warmup) / max(total - warmup, 1)
    floor = 1e-6 / lr
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_model(cfg, train_patches, val_patches, tag, device):
    """Train one model; returns it with the best checkpoint loaded, plus the epoch log."""
    epochs = cfg.epochs
    use_amp = cfg.use_amp and device.type == "cuda"
    model = FourHeadAttnUNet(pretrained=cfg.use_pretrained).to(device)
    enc = model.encoder_parameters(); enc_ids = {id(p) for p in enc}
    dec = [p for p in model.parameters() if id(p) not in enc_ids]
    enc_lr = cfg.lr * 0.1 if model.pretrained_loaded else cfg.lr
    opt = torch.optim.AdamW([{"params": enc, "lr": enc_lr}, {"params": dec, "lr": cfg.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_factor(e, epochs, cfg.lr, cfg.warmup))
    scaler = make_scaler(use_amp)
    tl = DataLoader(PAIPDataset(train_patches, True, seed=cfg.seed), batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, drop_last=len(train_patches) >= cfg.batch_size,
                    pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    vl = DataLoader(PAIPDataset(val_patches, False), batch_size=cfg.batch_size, shuffle=False,
                    num_workers=cfg.num_workers)
    log, best, best_path = [], -1.0, os.path.join(cfg.output_dir, f"best_{tag}.pth")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); run = 0.0; nb = 0
        for img, tum, cell, mk, dn in tl:
            img, tum, cell, mk, dn = [a.to(device, non_blocking=True) for a in (img, tum, cell, mk, dn)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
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
                img, tum, cell, mk, dn = [a.to(device) for a in (img, tum, cell, mk, dn)]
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
    model.load_state_dict(torch.load(best_path, map_location=device))
    return model, pd.DataFrame(log)
