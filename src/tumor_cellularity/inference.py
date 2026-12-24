"""Sliding-window inference, plus a network stand-in for dry runs."""
import numpy as np
from skimage.filters import gaussian

from .patches import grid_starts, norm_img


def predict_field(model, img_u8, device, tile=512, stride=256, use_amp=True):
    """Overlap-averaged inference. Returns P_tum, P_cell, D as float16 (H, W)."""
    import torch                    # kept local so dry runs work without PyTorch
    model.eval()
    H, W = img_u8.shape[:2]
    ys, xs = grid_starts(H, tile, stride), grid_starts(W, tile, stride)
    acc = np.zeros((3, H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    pos = [(y, x) for y in ys for x in xs]
    use_amp = use_amp and device.type == "cuda"
    for i in range(0, len(pos), 4):
        chunk = pos[i:i + 4]
        batch = torch.from_numpy(np.stack(
            [norm_img(img_u8[y:y + tile, x:x + tile]) for y, x in chunk])).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch)
        maps = [torch.sigmoid(out[k].float()).cpu().numpy() for k in (0, 1, 3)]
        for j, (y, x) in enumerate(chunk):
            for k in range(3):
                acc[k, y:y + tile, x:x + tile] += maps[k][j, 0]
            cnt[y:y + tile, x:x + tile] += 1
    acc /= np.maximum(cnt, 1)
    return acc[0].astype(np.float16), acc[1].astype(np.float16), acc[2].astype(np.float16)


def simulate_maps(rec, rng):
    """Fake network output made from the annotation. For pipeline checks only, never for results."""
    f = lambda m, s: np.clip(gaussian(m.astype(np.float32), s) * 1.4
                             + rng.normal(0, 0.03, m.shape), 0, 1).astype(np.float16)
    return f(rec["tumor"], 1.0), f(rec["cell"], 1.0), \
        gaussian(rec["cell"].astype(np.float32), 5).astype(np.float16)
