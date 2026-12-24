"""Run configuration. Defaults match the saved notebook run; YAML files override them."""
from dataclasses import dataclass, field, fields

import yaml


@dataclass
class Config:
    # paths
    gt_excel: str = "data/Tumor_cellularity_mpp.xlsx"       # columns: ID, TC, MPP
    image_dir: str = "data/images"
    tumor_mask_dir: str = "data/masks/tumor"
    nontumor_mask_dir: str = "data/masks/nontumor"
    output_dir: str = "outputs"
    image_ext: str = ".png"
    mask_ext: str = ".tif"
    tumor_suffix: str = "_tumor"
    nontumor_suffix: str = "_nontumor"
    # evaluation protocol
    seed: int = 42
    n_folds: int = 5                 # case-level; every case is predicted out-of-fold
    val_frac: float = 0.15           # share of each training fold used to pick the checkpoint
    # training
    epochs: int = 100
    batch_size: int = 4
    lr: float = 1e-4                 # the pretrained encoder uses a tenth of this
    warmup: int = 5
    num_workers: int = 2
    patch: int = 512
    stride: int = 256
    min_cov: float = 0.05            # minimum nuclei coverage of a training crop
    use_pretrained: bool = True
    use_amp: bool = True
    run_resized_baseline: bool = True
    # watershed
    r_min: int = 3
    r_max: int = 15
    tile: int = 32
    exclude_border: bool = False
    fixed_r: int = 10
    # ablation and statistics
    fixed_radii: list = field(default_factory=lambda: [3, 5, 8, 10, 15])
    adaptive_configs: list = field(default_factory=lambda: [[3, 15], [3, 10], [5, 15]])
    n_boot: int = 2000
    n_jobs: int = 4

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings in {path}: {sorted(unknown)}")
        return cls(**values)

    def make_quick(self):
        """Shrink the run so every stage can be checked in minutes."""
        self.epochs, self.n_folds, self.n_boot = 3, 2, 300
        self.fixed_radii, self.adaptive_configs = [3, 10], [[3, 15]]
        return self
