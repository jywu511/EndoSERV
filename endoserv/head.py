import random
import math
import torch
import torch.nn.functional as F
from .models import gray
from .geometry import grid, sample, reprojection


@torch.no_grad()
def fill(cfg, net, gallery, ids, aligned):
    device = cfg.device
    amp = cfg.amp and str(device).startswith("cuda")
    n = cfg.capacity
    features = torch.empty(n, 512, device=device, dtype=torch.float16 if amp else torch.float32)
    pixels = torch.empty(n, 2, device=device)
    group = torch.empty(n, dtype=torch.long, device=device)
    poses, calib = [], []
    h, w = cfg.height, cfg.width
    centres = grid(h // 8, w // 8, device)
    order = []
    cached = {i: gallery[i] for i in ids} if len(ids) <= 1000 else {}
    start = 0
    while start < n:
        if not order:
            order = random.sample(list(ids), len(ids))
        i = order.pop()
        frame = cached[i] if cached else gallery[i]
        x = aligned[i].to(device) if aligned is not None else gray(frame.image[None].to(device))
        # Fold the image warp into K to preserve the camera pose.
        angle = random.uniform(-15, 15) * 3.14159265 / 180
        scale = random.uniform(1 / 1.5, 1.5)
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        K = frame.K.to(device)
        A = K.new_tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        A[:2, 2] = K[:2, 2] - A[:2, :2] @ K[:2, 2]
        norm = K.new_tensor([[2 / (w - 1), 0, -1], [0, 2 / (h - 1), -1], [0, 0, 1]])
        theta = norm @ torch.linalg.inv(A) @ torch.linalg.inv(norm)
        loc = F.affine_grid(theta[:2][None], x.shape, align_corners=True)
        valid = (loc[0].abs() <= 1).all(-1)
        x = F.grid_sample(x, loc, align_corners=True, padding_mode="reflection")
        with torch.cuda.amp.autocast(enabled=amp):
            f = net.encoder(x)[0].flatten(1).T
        end = min(start + cfg.samples, n)
        idx = sample(valid, end - start)
        features[start:end] = f[idx]
        pixels[start:end] = centres[idx]
        group[start:end] = len(poses)
        poses.append(gallery.poses[i])
        calib.append(A @ K)
        start = end
    return features, pixels, group, torch.stack(poses).to(device), torch.stack(calib)


def tune_head(cfg, net, gallery, ids, publish, aligned=None):
    feats, px, group, poses, K = fill(cfg, net, gallery, ids, aligned)
    print("head buffer", len(feats), "descriptors", flush=True)
    opt = torch.optim.AdamW(net.heads.parameters(), lr=0.0005)
    steps = max(1, cfg.capacity // cfg.batch)
    total = steps * cfg.head_epochs
    schedule = (
        torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.005, total_steps=total, cycle_momentum=False)
        if total > 3
        else None
    )
    net.heads.train()
    for epoch in range(cfg.head_epochs):
        perm = torch.randperm(cfg.capacity, device=cfg.device)
        for j in range(steps):
            idx = perm[j * cfg.batch : (j + 1) * cfg.batch]
            g = group[idx]
            desc = feats[idx].float().T[None, :, :, None]
            xyz = net.heads(desc)[0, :, :, 0].T
            loss = reprojection(xyz, px[idx], K[g], poses[g], (epoch * steps + j) / max(1, total - 1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite head loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if schedule:
                schedule.step()
            publish("head")
        print("head epoch", epoch + 1, "loss", loss.item(), flush=True)
    return loss.item()
