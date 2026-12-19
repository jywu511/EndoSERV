from pathlib import Path
from dataclasses import replace
import torch
from endoserv.config import Settings
from endoserv.data import Gallery
from endoserv.models import read_weights
from endoserv.offline import train


def main():
    cfg = replace(Settings.load("configs/offline.json"), offline_steps=1)
    cfg.seed_all()
    gallery = Gallery("scratch/offline", cfg)
    folder = Path("../dsacstar-master/data/endoslam2_aug/train")
    out = Path("scratch/offline-test")
    train(cfg, gallery, folder, out)
    a = read_weights(out / "encoder.pt")
    b = read_weights(cfg.encoder)
    delta = max((a[k] - v).abs().max().item() for k, v in b.items())
    print("first step encoder delta", delta)
    assert 0 < delta < 0.001
    train(replace(cfg, offline_steps=2), gallery, folder, out, resume=out / "offline.pt")
    c = read_weights(out / "encoder.pt")
    assert any(not torch.equal(c[k], v) for k, v in a.items())
    print("PASS offline gradients and resume")


if __name__ == "__main__":
    main()
