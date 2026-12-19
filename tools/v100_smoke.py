from dataclasses import replace
from pathlib import Path
import torch
from endoserv.config import Settings
from endoserv.data import Gallery, Stream
from endoserv.online import Session
from endoserv.models import Localizer, regressor


def main():
    cfg = Settings.load("configs/smoke.json")
    cfg.seed_all()
    base = Path("scratch/c3vd")
    gallery = Gallery(base / "train", cfg)
    stream = Stream(base / "test", cfg)
    assert len(gallery) >= 4
    with Session(cfg, gallery) as sess:
        print("retrieval", sess.retriever.database.shape, flush=True)
        original = sess.cycle.G_B.model[1].weight.detach().clone()
        sess.initialize([stream[0], stream[1]], 1)
        assert not torch.equal(original, sess.cycle.G_B.model[1].weight)
        assert sess.version == 3
        print("init", sess.version, sess.last_losses, flush=True)
        print("candidates", sess.candidates(), flush=True)
        # Force a threshold crossing.
        sess.gate.good.extend([4800, 4800])
        sess.gate.bad = cfg.trigger
        row = sess.step(stream[2])
        assert row["triggered"] and row["alert"] and row["pairs"] == 4800
        concurrent = sess.step(stream[3])
        sess.wait()
        print(
            "background",
            concurrent["version"],
            sess.version,
            sess.selected,
            sess.last_losses,
            flush=True,
        )
        assert sess.version == 6 and len(sess.selected) == cfg.window
        seed = sess.restart(3)
        assert (seed == gallery.poses[3].numpy()).all()
        sess.wait()
        assert sess.version == 9 and sess.selected == [2, 3]
        for live, trained in zip(sess.live.parameters(), sess.trainer.parameters()):
            assert torch.equal(live, trained)
        print("restart", sess.version, sess.selected, flush=True)
    compat = replace(
        cfg,
        refinement="unet",
        decoder="../C3VD_pose_estimation/tmp/1111_0_16_44_to_0_18_25_crop_new_0_400/models/weights_79/unet_recon.pth",
        encoder="../ace/ace_encoder_pretrained.pt",
        head="../ace/1111_0_16_44_to_0_18_25_crop_new_0_4009_epoch.pt",
    )
    model = Localizer(compat, regressor(compat, torch.zeros(3))).to(cfg.device).eval()
    with torch.no_grad():
        x = model(stream[0].image[None].to(cfg.device))
        assert x.shape == (1, 3, 60, 80) and torch.isfinite(x).all()
    print("archived unet + head", tuple(x.shape), "PASS", flush=True)


if __name__ == "__main__":
    main()
