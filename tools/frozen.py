from pathlib import Path
import argparse
import json
import torch
from endoserv.config import Settings
from endoserv.data import Stream
from endoserv.models import Localizer
from endoserv.vendor.ace_network import Regressor
from endoserv.geometry import solve


def load(cfg, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = Regressor.create_from_split_state_dict(state["encoder"], state["head"])
    from dataclasses import replace

    model = Localizer(replace(cfg, decoder="fresh"), net)
    model.decoder.load_state_dict(state["decoder"])
    return model.eval().to(cfg.device)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--real", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()
    cfg = Settings.load(args.config)
    cfg.seed_all()
    model = load(cfg, args.model)
    stream = Stream(args.real, cfg)
    if not 0 <= args.start < len(stream):
        p.error("start must be a valid frame")
    with args.out.open("x", encoding="utf-8") as f:
        for i in range(args.start, len(stream)):
            frame = stream[i]
            with torch.cuda.amp.autocast(enabled=cfg.device.startswith("cuda") and cfg.amp):
                y = model(frame.image[None].to(cfg.device))
            est = solve(y, frame.K, cfg)
            print(
                json.dumps(
                    dict(
                        id=frame.id,
                        sequence_index=i,
                        inliers=est.count,
                        pairs=est.total,
                        pose=est.pose.tolist() if est.pose is not None else None,
                    )
                ),
                file=f,
            )


if __name__ == "__main__":
    main()
