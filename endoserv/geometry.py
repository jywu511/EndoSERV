"""Camera-to-model geometry."""

from dataclasses import dataclass
import math
import numpy as np
import torch


def grid(h, w, device="cpu"):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2).float() * 8 + 4


def sample(mask, count):
    # Sample the centre of each stride-8 cell.
    weights = mask[4::8, 4::8].flatten().float()
    if not weights.any():
        raise ValueError("No valid stride-eight centres")
    return torch.multinomial(weights, count, replacement=True)


def reprojection(points, pixels, K, c2w, progress, dmin=0.01, dmax=10000.0, proxy=10.0, hard=1000.0):
    points = points.float()
    camera = (c2w[..., :3, :3].transpose(-1, -2) @ (points - c2w[..., :3, 3]).unsqueeze(-1)).squeeze(-1)
    q = (K @ camera.unsqueeze(-1)).squeeze(-1)
    e = (q[..., :2] / q[..., 2:].clamp_min(dmin) - pixels).abs().sum(-1)
    valid = (camera[..., 2] >= dmin) & (camera[..., 2] <= dmax) & (e <= hard)
    uv1 = torch.cat([pixels, torch.ones_like(pixels[..., :1])], -1)
    rays = (torch.linalg.inv(K) @ uv1.unsqueeze(-1)).squeeze(-1)
    fallback = (camera - proxy * rays).abs().sum(-1)
    tau = 1 + 49 * math.sqrt(max(0, 1 - progress**2))
    return torch.where(valid, tau * torch.tanh(e / tau), fallback).mean()


@dataclass
class Estimate:
    pose: object
    count: int
    total: int
    native: object = None


def residuals(xyz, uv, K, pose):
    q = ((xyz - pose[:3, 3]) @ pose[:3, :3]) @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(q[:, :2] / q[:, 2:] - uv, axis=1)


def consensus(xyz, uv, K, cfg):
    import cv2

    # Accept refinement only if consensus improves.
    rng = np.random.default_rng(cfg.seed)
    best = None
    nbest = -1
    for _ in range(cfg.hypotheses):
        idx = rng.choice(len(xyz), 4, replace=False)
        try:
            ok, r, t = cv2.solvePnP(xyz[idx], uv[idx], K, None, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            continue
        if not ok or not np.isfinite(r).all() or not np.isfinite(t).all():
            continue
        R = cv2.Rodrigues(r)[0]
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t[:, 0]
        mask = residuals(xyz, uv, K, T) < cfg.threshold
        n = int(mask.sum())
        if n > nbest:
            nbest = n
            best = (T, mask, r, t)
    if best is None or nbest < 4:
        return None
    T, mask, r, t = best
    for _ in range(10):
        try:
            ok, r, t = cv2.solvePnP(xyz[mask], uv[mask], K, None, r, t, True, cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            break
        if not ok:
            break
        R = cv2.Rodrigues(r)[0]
        cand = np.eye(4)
        cand[:3, :3] = R.T
        cand[:3, 3] = -R.T @ t[:, 0]
        updated = residuals(xyz, uv, K, cand) < cfg.threshold
        if updated.sum() <= mask.sum():
            break
        T, mask = cand, updated
    return T


def solve(coords, K, cfg):
    coords = coords.detach().float().cpu().contiguous()
    K = np.asarray(K, dtype=np.float32)
    if coords.shape != (1, 3, cfg.height // 8, cfg.width // 8):
        raise ValueError(f"Unexpected coordinate shape {coords.shape}")
    xyz = coords[0].permute(1, 2, 0).reshape(-1, 3).contiguous().numpy()
    uv = grid(*coords.shape[-2:]).numpy()
    n = len(uv)
    if not np.isfinite(xyz).all() or n < 4 or np.ptp(xyz, axis=0).max() == 0:
        return Estimate(None, 0, n)
    native = None
    if cfg.solver == "native":
        import dsacstar

        if not np.isclose(K[0, 0], K[1, 1]) or K[0, 1] != 0:
            raise ValueError("Native DSAC* requires equal focal lengths and zero skew")
        out = torch.zeros(4, 4)
        native = dsacstar.forward_rgb(
            coords,
            out,
            cfg.hypotheses,
            float(cfg.threshold),
            float(K[0, 0]),
            float(K[0, 2]),
            float(K[1, 2]),
            100.0,
            100.0,
            8,
            cfg.seed,
            1000000,
        )
        T = out.numpy()
    else:
        T = consensus(xyz, uv, K, cfg)
    if T is None or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        return Estimate(None, 0, n, native)
    count = int((residuals(xyz, uv, K, T) < cfg.threshold).sum())
    return Estimate(T if count >= 4 else None, count, n, native)
