import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
from .config import Settings
from .data import Gallery, Stream


def replay(args, cfg, gallery):
    from .online import Session, timed_stream

    stream = Stream(args.real, cfg)
    if len(stream) <= cfg.window:
        raise ValueError("Need frames beyond the initialization window")
    decisions = json.loads(Path(args.restart).read_text()) if args.restart else {}
    first = [stream[i] for i in range(cfg.window)]
    with Session(cfg, gallery) as sess, open(args.out, "x", encoding="utf-8") as f:
        cfg.save(args.out + ".settings.json")
        sess.initialize(first, args.initial)
        print("initialized", sess.version, sess.last_losses, flush=True)
        sequence = (
            timed_stream(stream, first, args.live_fps)
            if args.live_fps is not None
            else ((i, stream[i], None) for i in range(cfg.window, len(stream)))
        )
        for i, frame, acquired in sequence:
            row = sess.step(frame, acquired)
            row["sequence_index"] = i
            if row["id"] in decisions:
                row["candidates"] = sess.candidates()
                chosen = int(decisions[row["id"]])
                row["restart_index"] = chosen
                row["restart_pose"] = sess.restart(chosen).tolist()
            if args.interactive and row["alert"]:
                candidates = sess.candidates()
                print("low confidence", row["id"], [(j, str(gallery.files[j])) for j in candidates])
                choice = input("Confirmed gallery index (Enter to continue): ").strip()
                if choice:
                    row["restart_index"] = int(choice)
                    row["restart_pose"] = sess.restart(int(choice)).tolist()
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
        if args.save:
            sess.save(args.save)


def main():
    parser = argparse.ArgumentParser(description="EndoSERV")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("textures", "offline", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--gallery", required=True)
        p.add_argument("--out", required=True)
        if name == "textures":
            p.add_argument("--model", help="Override the configured InstructPix2Pix model")
        if name == "offline":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--textures")
            g.add_argument("--no-textures", action="store_true", help="ablation only")
            p.add_argument("--resume")
            p.add_argument("--save-every", type=int, default=1000)
        if name == "run":
            p.add_argument("--real", required=True)
            p.add_argument("--initial", type=int, help="Confirmed zero-based gallery index")
            p.add_argument("--save", help="Final adapted checkpoint")
            p.add_argument(
                "--live-fps",
                type=float,
                help="Replay at acquisition cadence, dropping stale pending frames",
            )
            g = p.add_mutually_exclusive_group()
            g.add_argument("--restart", help="JSON frame ID to confirmed index")
            g.add_argument("--interactive", action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--truth", required=True)
    ev.add_argument("--mm-per-unit", type=float, required=True)
    args = parser.parse_args()
    if args.cmd == "evaluate":
        from .evaluate import evaluate

        print(json.dumps(evaluate(args.predictions, args.truth, args.mm_per_unit), indent=2))
        return
    cfg = Settings.load(args.config)
    cfg.seed_all()
    torch.set_num_threads(4)
    gallery = Gallery(args.gallery, cfg)
    if args.cmd == "textures":
        from .textures import generate

        if args.model:
            cfg = replace(cfg, diffusion_model=args.model)
        cfg.save(Path(args.out) / "textures.settings.json")
        generate(gallery, args.out, cfg.diffusion_model, cfg)
    elif args.cmd == "offline":
        from .offline import train

        train(cfg, gallery, args.textures, args.out, args.save_every, args.resume)
    else:
        replay(args, cfg, gallery)


if __name__ == "__main__":
    main()
