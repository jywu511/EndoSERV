"""RGB in [0, 1], with camera-to-model poses."""

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def images(folder):
    files = [
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ]
    if not files:
        raise ValueError(f"No images in {folder}")
    return sorted(
        files, key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)]
    )


def key(p):
    return re.sub(r"_color$", "", p.stem)


def rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size and im.size != size[::-1]:
            im = im.resize(size[::-1], Image.Resampling.BILINEAR)
        return to_tensor(im)


def calibration(path, original, size):
    k = np.loadtxt(path, dtype=np.float32)
    w, h = original
    if k.size == 1:
        f = float(k.item())
        k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
    ):
        raise ValueError(f"Bad calibration: {path}")
    k[0] *= size[1] / w
    k[1] *= size[0] / h
    return torch.from_numpy(k)


def pose(path):
    t = np.loadtxt(path, dtype=np.float32)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=0.005)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError(f"Expected a rigid camera-to-model matrix in {path}")
    return torch.from_numpy(t)


@dataclass
class Frame:
    id: str
    image: torch.Tensor
    K: torch.Tensor


class Stream:
    def __init__(self, root, cfg):
        self.root = Path(root)
        self.files = images(self.root / "rgb")
        self.ids = [key(p) for p in self.files]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Ambiguous frame IDs")
        self.size = (cfg.height, cfg.width)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        with Image.open(p) as im:
            k = calibration(self.root / "calibration" / (self.ids[i] + ".txt"), im.size, self.size)
        return Frame(self.ids[i], rgb(p, self.size), k)


class Gallery(Stream):
    def __init__(self, root, cfg):
        super().__init__(root, cfg)
        self.poses = torch.stack([pose(self.root / "poses" / (k + ".txt")) for k in self.ids])

    def depth(self, i):
        p = self.root / "depth" / self.ids[i]
        if p.with_suffix(".npy").exists():
            d = np.load(p.with_suffix(".npy"), allow_pickle=False)
        elif p.with_suffix(".png").exists():
            with Image.open(p.with_suffix(".png")) as im:
                d = np.array(im)
        else:
            raise FileNotFoundError(f"OnlineAug needs rendered depth {p}.npy or .png")
        d = torch.tensor(d, dtype=torch.float32)
        if d.ndim != 2 or not (torch.isfinite(d) & (d > 0)).any():
            raise ValueError(f"Invalid depth {p}")
        return torch.nn.functional.interpolate(d[None, None], self.size, mode="nearest")[0, 0]
