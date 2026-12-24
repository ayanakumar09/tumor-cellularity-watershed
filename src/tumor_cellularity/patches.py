"""Patch extraction, augmentation and the training dataset."""
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
AUG_NOTES = []          # records any augmentation that could not be built


def norm_img(img_u8):
    """uint8 HWC image to ImageNet-normalised float CHW."""
    return ((img_u8.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def grid_starts(length, size, stride):
    """Start offsets of windows covering `length`, with the last one flush to the edge."""
    last = max(length - size, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def extract_patches(rec, size, stride, min_cov, keep_all=False):
    """Crops with at least `min_cov` nuclei coverage (or all crops), as (image, tumor, cell)."""
    img, tum, cell = rec["image"], rec["tumor"], rec["cell"]
    H, W = img.shape[:2]
    ys, xs = grid_starts(H, size, stride), grid_starts(W, size, stride)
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
    """Whole field shrunk to `size`, used by the resized-input baseline."""
    im = np.array(Image.fromarray(rec["image"]).resize((size, size), Image.BILINEAR))
    rs = lambda m: np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(
        (size, size), Image.NEAREST)) > 127
    return (im, rs(rec["tumor"]), rs(rec["cell"]))


def build_augmentation(seed=None):
    """Albumentations pipeline. Recent versions ignore NumPy's seed, so it is passed explicitly."""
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

    # albumentations >= 2 accepts the old argument names with only a warning and then uses its own
    # default hole count and sizes. Kept as in the original run; swap the order to force 16-32 px.
    def dropout():
        try:
            return A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.3)
        except Exception:
            return A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(16, 32),
                                   hole_width_range=(16, 32), p=0.3)
    add("CoarseDropout", dropout)
    targets = {"cell": "mask"}
    try:
        return A.Compose(tf, additional_targets=targets, seed=seed)
    except TypeError:                                    # older versions have no `seed` argument
        return A.Compose(tf, additional_targets=targets)
