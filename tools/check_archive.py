from pathlib import Path
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import csv
import torch
import dsacstar  # noqa: F401 - Load native OpenCV first.
import numpy as np
from PIL import Image
from torchvision.transforms.functional import to_tensor
from endoserv.config import Settings
from endoserv.models import regressor
from endoserv.geometry import solve
from endoserv.data import Stream


def replay(y, k, hypotheses, threshold):
    torch.set_num_threads(4)
    return solve(
        torch.from_numpy(y), k, Settings(solver="native", hypotheses=hypotheses, threshold=threshold)
    )


def main(pool):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data/jywu/code"))
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--legacy", action="store_true", help="Recheck the earlier 100/5 audit instead of 64/10"
    )
    opt = parser.parse_args()
    base = opt.root / "ace"
    audit = base / "revision_r32_20261107"
    hypotheses, threshold = (100, 5) if opt.legacy else (64, 10)
    with (audit / f"ace_audit/solver_h{hypotheses}_t{threshold}_s42.csv").open() as f:
        rows = list(csv.DictReader(f))[: opt.limit]
    matched = 0
    last = ""
    errors = []
    torch.set_num_threads(4)
    for row in rows:
        scene = row["scene"]
        if scene != last:
            cfg = Settings(
                device=opt.device,
                encoder=str(base / "0526_grayencoder.pt"),
                head=str(base / f"0703_{scene}_ours.pt"),
                solver="native",
            )
            net = regressor(cfg, torch.zeros(3)).to(cfg.device).eval()
            stream = Stream(opt.root / "ace_old/data" / scene / "test", cfg)
            with np.load(audit / "arrays" / (scene + ".npz")) as stored:
                coords = stored["coords"]
            last = scene
        i = int(row["frame"])
        with Image.open(stream.files[i]) as im:
            x = (to_tensor(im.convert("RGB").resize((640, 480)).convert("L")) - 0.4) / 0.25
        with torch.no_grad(), torch.cuda.amp.autocast():
            y = net(x[None].to(cfg.device)).float().cpu()
        err = np.abs(y[0].numpy() - coords[i]).max()
        errors.append(err)
        est = pool.submit(replay, y.numpy(), stream[i].K.numpy(), hypotheses, threshold).result()
        matched += int(est.count == int(row["final_inliers"]))
        print(
            scene,
            i,
            "max_coord_delta",
            err,
            "final",
            est.count,
            "reference",
            row["final_inliers"],
            flush=True,
        )
    print(
        "checked",
        len(rows),
        "max_abs_coordinate_delta",
        max(errors),
        "matching_counts",
        matched,
        flush=True,
    )
    if max(errors) > 1e-5 or matched != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        main(pool)
