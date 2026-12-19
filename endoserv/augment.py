import random
import torch
from torchvision.transforms import ColorJitter
import torch.nn.functional as F
from .data import images, rgb


def rotation(angles):
    a, b, c = angles.unbind(-1)
    ca, cb, cc = a.cos(), b.cos(), c.cos()
    sa, sb, sc = a.sin(), b.sin(), c.sin()
    return torch.stack(
        [
            cc * cb,
            cc * sb * sa - sc * ca,
            cc * sb * ca + sc * sa,
            sc * cb,
            sc * sb * sa + cc * ca,
            sc * sb * ca - cc * sa,
            -sb,
            cb * sa,
            cb * ca,
        ],
        -1,
    ).view(-1, 3, 3)


def warp(x, depth, K, R, Kp):
    """Under pure rotation, depth only masks invalid pixels."""
    b, _, h, w = x.shape
    v, u = torch.meshgrid(
        torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
    )
    uv = torch.stack([u, v, torch.ones_like(u)]).float().reshape(1, 3, -1)
    p = K @ R.transpose(1, 2) @ torch.linalg.inv(Kp) @ uv
    q = p[:, :2] / p[:, 2:].clamp_min(1e-6)
    coords = (q.transpose(1, 2) * q.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1).view(b, h, w, 2)
    z = F.grid_sample(depth[:, None], coords, mode="nearest", align_corners=True)
    mask = (p[:, 2:].view(b, 1, h, w) > 0) & torch.isfinite(z) & (z > 0)
    return F.grid_sample(x, coords, align_corners=True) * mask


class OnlineAug:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fractals = images(cfg.fractals)
        self.jitter = ColorJitter(cfg.color_jitter, cfg.color_jitter, cfg.color_jitter)

    def __call__(self, x, depth, K):
        b, _, h, w = x.shape
        noise = torch.stack([rgb(random.choice(self.fractals), (h, w)) for _ in range(b)]).to(x)
        mix = torch.empty((b, 1, 1, 1), device=x.device).uniform_(self.cfg.mix_min, self.cfg.mix_max)
        x = mix * torch.stack([self.jitter(im) for im in x]) + (1 - mix) * noise
        angle, delta = self.cfg.angle_rad, self.cfg.intrinsic_delta
        R = rotation(torch.empty(b, 3, device=x.device).uniform_(-angle, angle))
        Kp = K.clone()
        Kp[:, [0, 1, 0, 1], [0, 1, 2, 2]] *= torch.empty(b, 4, device=x.device).uniform_(
            1 - delta, 1 + delta
        )
        return warp(x, depth, K, R, Kp)
