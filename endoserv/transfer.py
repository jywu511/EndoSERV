"""CycleGAN domains A (real) and B (virtual)."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
import random
import torch
from torch import nn
import torch.nn.functional as F
from .vendor.cyclegan import get_norm_layer, ResnetGenerator, NLayerDiscriminator
from .models import read_weights, resize, gray
from .augment import OnlineAug


class Pool:
    def __init__(self):
        self.items = []

    def query(self, image):
        image = image.detach()
        if len(self.items) < 50:
            self.items.append(image)
        elif random.random() > 0.5:
            i = random.randrange(50)
            image, self.items[i] = self.items[i], image
        return image


def crop(x, n):
    m = round(n * 286 / 256)
    x = resize(x[None], m)
    i, j = random.randint(0, m - n), random.randint(0, m - n)
    x = x[:, :, i : i + n, j : j + n]
    return (x.flip(-1) if random.random() > 0.5 else x) * 2 - 1


class Cycle(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        norm = get_norm_layer("instance")
        for key in ["G_A", "G_B", "D_A", "D_B"]:
            mod = (
                ResnetGenerator(3, 3, norm_layer=norm, n_blocks=9)
                if key.startswith("G")
                else NLayerDiscriminator(3, norm_layer=norm)
            )
            mod.load_state_dict(read_weights(Path(cfg.cycle_dir) / f"{cfg.cycle_epoch}_net_{key}.pth"))
            setattr(self, key, mod)
        self.to(cfg.transfer_device)

    def adapt(self, frames, gallery, ids, push):
        if not self.cfg.adapt_transfer:
            push({k: v.detach().cpu().clone() for k, v in self.G_B.state_dict().items()})
            return None
        self.train()
        da, db = self.D_A, self.D_B
        ga, gb = self.G_A, self.G_B

        def optimizer(a, b):
            return torch.optim.Adam(
                list(a.parameters()) + list(b.parameters()), lr=self.cfg.cycle_lr, betas=(0.5, 0.999)
            )

        g, d = optimizer(ga, gb), optimizer(da, db)
        pool_a, pool_b = Pool(), Pool()
        device = self.cfg.transfer_device
        cached = {i: gallery[i].image for i in ids} if len(ids) <= 1000 else {}
        rng = random.Random(self.cfg.seed)
        for epoch in range(self.cfg.cycle_epochs):
            order = rng.sample(list(ids), len(ids))
            for i in order:
                a = crop(rng.choice(frames).image, self.cfg.cycle_size).to(device)
                b = crop(cached[i] if cached else gallery[i].image, self.cfg.cycle_size).to(device)
                da.requires_grad_(False)
                db.requires_grad_(False)
                g.zero_grad(set_to_none=True)
                fake_b, fake_a = ga(a), gb(b)
                gen = (da(fake_b) - 1).square().mean() + (db(fake_a) - 1).square().mean()
                cyc = F.l1_loss(gb(fake_b), a) + F.l1_loss(ga(fake_a), b)
                identity = F.l1_loss(ga(b), b) + F.l1_loss(gb(a), a)
                loss = (
                    gen
                    + self.cfg.cycle_weight * cyc
                    + (self.cfg.cycle_weight * self.cfg.identity_ratio) * identity
                )
                loss.backward()
                g.step()
                da.requires_grad_(True)
                db.requires_grad_(True)
                d.zero_grad(set_to_none=True)
                disc = 0.5 * (
                    (da(b) - 1).square().mean()
                    + da(pool_b.query(fake_b)).square().mean()
                    + (db(a) - 1).square().mean()
                    + db(pool_a.query(fake_a)).square().mean()
                )
                disc.backward()
                d.step()
                if not torch.isfinite(loss + disc):
                    raise FloatingPointError("Nonfinite CycleGAN loss")
            push({k: v.detach().cpu().clone() for k, v in self.G_B.state_dict().items()})
            print("cycle epoch", epoch + 1, "loss", loss.item(), flush=True)
        return loss.item(), disc.item()

    def snapshots(self, frames, gallery, ids):
        queue = SimpleQueue()

        def produce():
            try:
                return self.adapt(frames, gallery, ids, queue.put)
            finally:
                queue.put(None)

        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(produce)
            for state in iter(queue.get, None):
                yield state
            self.last_loss = job.result()


@torch.no_grad()
def synthesize(cfg, generator, pairs):
    cache = {}
    keys = list(pairs)
    for j in range(0, len(keys), 4):
        indices = keys[j : j + 4]
        x = torch.stack([pairs[i].image for i in indices]).to(cfg.device)
        y = generator(resize(x, cfg.cycle_size) * 2 - 1).add(1).mul(0.5)
        cache.update(zip(indices, resize(y, x.shape[-2:]).cpu()))
    return cache


def tune_decoder(cfg, model, snapshots, gallery, ids, publish):
    aug = OnlineAug(cfg) if cfg.online_aug else None
    model.decoder.train()
    opt = torch.optim.Adam(model.decoder.parameters(), lr=cfg.refine_lr)
    generator = (
        ResnetGenerator(3, 3, norm_layer=get_norm_layer(), n_blocks=9)
        .eval()
        .requires_grad_(False)
        .to(cfg.device)
    )
    pairs = {}
    depths = {}
    for i in ids:
        pairs[i] = gallery[i]
        if aug:
            depths[i] = gallery.depth(i)

    def batches():
        count = cfg.cycle_epochs if cfg.adapt_transfer else 1
        begin = 0
        for i, state in enumerate(snapshots, 1):
            end = i * cfg.refine_epochs // count
            if end > begin:
                generator.load_state_dict(state)
                generated = synthesize(cfg, generator, pairs)
                for j in range(begin, end):
                    yield j, generated
                begin = end

    for epoch, cache in batches():
        order = random.sample(list(ids), len(ids))
        for start in range(0, len(ids), cfg.refine_batch):
            indices = order[start : start + cfg.refine_batch]
            frames = [pairs[i] for i in indices]
            virtual = torch.stack([f.image for f in frames]).to(cfg.device)
            synth = torch.stack([cache[i] for i in indices]).to(cfg.device)
            if aug:
                K = torch.stack([f.K for f in frames]).to(cfg.device)
                depth = torch.stack([depths[i] for i in indices]).to(cfg.device)
                synth = aug(synth, depth, K)
            pred = model.reconstruct(synth)
            target = gray(virtual) if cfg.refinement == "ace" else resize(virtual, pred.shape[-2:])
            loss = torch.linalg.vector_norm((pred - target).flatten(1), dim=1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite reconstruction loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            publish("decoder")
        print("decoder epoch", epoch + 1, "loss", loss.item(), flush=True)
    model.decoder.eval()
    # Keep each render’s camera labels.
    aligned = {}
    with torch.no_grad():
        for i in ids:
            x = model.reconstruct(cache[i][None].to(cfg.device))
            if cfg.refinement == "unet":
                x = gray(resize(x, (cfg.height, cfg.width)).clamp(0, 1))
            aligned[i] = x.cpu()
    return loss.item(), aligned
