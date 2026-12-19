from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import numpy as np
import torch


@dataclass(frozen=True)
class Settings:
    device: str = "cuda:0"
    transfer_device: str = "cuda:1"
    seed: int = 42
    height: int = 480
    width: int = 640
    hypotheses: int = 64
    threshold: float = 10.0
    solver: str = "consensus"
    window: int = 100
    history: int = 50
    trigger: int = 20
    capacity: int = 8_000_000
    samples: int = 1024
    batch: int = 5120
    head_epochs: int = 10
    offline_steps: int = 1_000_000
    margin: float = 1.0
    cycle_epochs: int = 8
    cycle_size: int = 256
    refine_epochs: int = 20
    refine_batch: int = 12
    refine_size: int = 320
    refine_lr: float = 2e-5
    refinement: str = "ace"
    encoder: str = "recovery/weights/0526_grayencoder.pt"
    head: str = "new_case"
    decoder: str = "recovery/weights/0605_endoslam_2_real2_89999recon.pt"
    cycle_dir: str = "recovery/weights/cyclegan_animal_trial_all2"
    cycle_epoch: str = "latest"
    retrieval: str = "recovery/weights/r2_backbone.pt"
    fractals: str = "recovery/fractals"
    diffusion_model: str = "../diffuseMix/models"
    diffusion_steps: int = 100
    guidance_scale: float = 4.0
    image_guidance_scale: float = 1.5
    texture_policy: str = "source_aug"
    offline_lr: float = 1e-4
    cycle_lr: float = 2e-4
    cycle_weight: float = 10.0
    identity_ratio: float = 0.5
    mix_min: float = 0.6
    mix_max: float = 1.0
    color_jitter: float = 0.2
    angle_rad: float = 0.1
    intrinsic_delta: float = 0.1
    unet_height: int = 256
    protocol: str = "route"
    online_aug: bool = True
    adapt_transfer: bool = True
    whole_gallery: bool = False
    amp: bool = True

    def __post_init__(self):
        if self.diffusion_steps < 1 or self.guidance_scale < 0 or self.image_guidance_scale < 0:
            raise ValueError("Invalid diffusion parameters")
        if self.texture_policy not in ("source_aug", "strict"):
            raise ValueError("texture_policy must be source_aug or strict")
        if not (
            0 <= self.mix_min <= self.mix_max <= 1
            and 0 <= self.intrinsic_delta < 1
            and 0 <= self.color_jitter <= 1
            and self.angle_rad >= 0
        ):
            raise ValueError("Invalid OnlineAug range")
        if (
            self.unet_height % 32
            or self.unet_height < 32
            or min(self.offline_lr, self.cycle_lr, self.refine_lr) <= 0
        ):
            raise ValueError("Invalid U-Net height or learning rate")
        if self.solver not in ("native", "consensus") or self.refinement not in ("ace", "unet"):
            raise ValueError("Invalid solver or refinement")
        if self.protocol not in ("route", "phantom"):
            raise ValueError("protocol must be route or phantom")
        if self.height % 8 or self.width % 8 or self.refine_size % 32 or self.cycle_size % 4:
            raise ValueError("Invalid image dimensions")
        if (
            min(
                self.window,
                self.capacity,
                self.samples,
                self.batch,
                self.history,
                self.head_epochs,
                self.refine_epochs,
                self.refine_batch,
                self.offline_steps,
                self.hypotheses,
                self.threshold,
                self.width,
                self.height,
                self.cycle_size,
                self.refine_size,
                self.cycle_epochs,
            )
            <= 0
        ):
            raise ValueError("Sizes and training budgets must be positive")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def seed_all(self):
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
