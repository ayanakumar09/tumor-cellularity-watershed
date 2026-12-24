"""PyTorch dataset that derives the distance and density targets on the fly."""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.filters import gaussian
from torch.utils.data import Dataset

from .patches import build_augmentation, norm_img


def seed_worker(worker_id):
    """Reseed augmentation in each loader worker. The torch seed is fixed by the run seed but
    changes every epoch, so runs repeat exactly while epochs still see different crops."""
    aug = torch.utils.data.get_worker_info().dataset.aug
    if aug is not None and hasattr(aug, "set_random_seed"):
        aug.set_random_seed(torch.initial_seed() % 2**32)


class PAIPDataset(Dataset):
    """Returns image, tumor mask, all-nuclei mask, marker map, density map."""
    def __init__(self, patches, augment=False, seed=None):
        self.patches, self.augment = patches, augment
        self.aug = build_augmentation(seed) if augment else None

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
