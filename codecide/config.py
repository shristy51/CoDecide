"""Hyperparameters of the CoDecide student, its targets, augmentation and training.

The defaults are the values used for the paper checkpoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    in_ch: int = 4
    hid: int = 48
    mem: int = 32
    ema_decay: float = 0.75
    detach: bool = True           # novelty head does not train the encoder


@dataclass
class LabelConfig:
    floor: float = 0.4            # teacher novelty counted as novel
    close_r: int = 2              # temporal closing radius (bins) before taking the onset
    onset_w: int = 2              # onset target width (bins)


@dataclass
class AugConfig:
    """Novelty paste augmentation: real teacher events are moved or pasted into GOPs."""
    mv_scale: tuple = (1.0, 8.0)
    mv_cap: float = 5.0
    res_scale: tuple = (0.8, 2.2)
    rotate_full: bool = True
    coh_jitter: tuple = (0.0, 0.9)
    size_scale: tuple = (0.6, 1.9)
    dur_scale: tuple = (0.7, 2.0)
    roll_max: int = 12
    p_spatial_rot90: float = 0.5
    paste_prob: float = 0.9
    relocate_prob: float = 0.7
    max_events: int = 3
    position_prior: bool = True   # bias paste positions to frame borders and top


@dataclass
class TrainConfig:
    seed: int = 0
    epochs: int = 40
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hard_neg_w: float = 5.0       # weight on present-but-not-novel cells in L_nov
    sparse_w: float = 0.2         # lambda_s, L_sparse
    decode_w: float = 0.3         # lambda_g, L_gop
    nov_pw_cap: float = 20.0
    pres_pw_cap: float = 20.0
    tau: float = 6.0              # smooth-max temperature in L_gop

    model: ModelConfig = field(default_factory=ModelConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    aug: AugConfig = field(default_factory=AugConfig)

    def as_dict(self) -> dict:
        return asdict(self)
