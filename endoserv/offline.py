from pathlib import Path
import random
import torch
import torch.nn.functional as F
from .models import gray, regressor
from .geometry import grid, reprojection
from .data import rgb

from .textures import resolve


def cosine_distance(f, g):
    return (1 - F.cosine_similarity(f, g, dim=1)).mean()


def train_step(net, frame, pose, variants, negative, cfg, progress):
    # Accumulate gradients one variant at a time.
    K, T = frame.K.to(cfg.device), pose.to(cfg.device)
    uv = grid(cfg.height // 8, cfg.width // 8, cfg.device)

    def project(f):
        idx = torch.randint(len(uv), (cfg.samples,), device=cfg.device)
        desc = f.flatten(2)[:, :, idx, None]
        xyz = net.heads(desc)[0, :, :, 0].T
        return reprojection(xyz, uv[idx], K, T, progress)

    anchor = net.encoder(gray(frame.image[None].to(cfg.device)))
    if not variants:
        loss = project(anchor)
        loss.backward()
        return loss.detach().item()
    neg = net.encoder(gray(negative.image[None].to(cfg.device)))
    a = anchor.detach().requires_grad_()
    n = neg.detach().requires_grad_()
    loss = project(a)
    loss.backward()
    total = loss.detach()
    for path in variants:
        aug = rgb(path, frame.image.shape[-2:])[None].to(cfg.device)
        if aug.max() == 0:
            raise ValueError(f"Blank texture {path}. Refusing to train with a blank target.")
        pos = net.encoder(gray(aug))
        sim = cosine_distance(a, pos)
        triplet = F.relu(sim - cosine_distance(a, n) + cfg.margin)
        term = (sim + triplet + project(pos)) / len(variants)
        term.backward()
        total = total + term.detach()
    torch.autograd.backward([anchor, neg], [a.grad, n.grad])
    return total.item()


def train(cfg, gallery, folder, out, every=1000, resume=None):
    if folder and len(gallery) < 2:
        raise ValueError("Triplet training needs two or more distinct views")
    target = Path(out)
    target.mkdir(exist_ok=True, parents=True)
    cfg.save(target / "offline.settings.json")
    textures = resolve(gallery, folder, target, cfg) if folder else None
    net = regressor(cfg, gallery.poses[:, :3, 3].mean(0)).to(cfg.device).train()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.offline_lr)
    start = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["random_rng"])
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    for step in range(start, cfg.offline_steps):
        i = random.randrange(len(gallery))
        variants = textures[i] if textures else []
        j = (i + random.randrange(1, len(gallery))) % len(gallery) if variants else i
        opt.zero_grad(set_to_none=True)
        loss = train_step(
            net,
            gallery[i],
            gallery.poses[i],
            variants,
            gallery[j],
            cfg,
            step / max(1, cfg.offline_steps - 1),
        )
        if not torch.isfinite(torch.tensor(loss)):
            raise FloatingPointError("Nonfinite offline loss")
        opt.step()
        if step % 100 == 0:
            print("offline", step + 1, loss, flush=True)
        if (step + 1) % every == 0 or step + 1 == cfg.offline_steps:
            torch.save(
                dict(
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step + 1,
                    random_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                ),
                target / "offline.tmp",
            )
            (target / "offline.tmp").replace(target / "offline.pt")
            torch.save(net.encoder.state_dict(), target / "encoder.pt")
            torch.save(net.heads.state_dict(), target / "head.pt")
