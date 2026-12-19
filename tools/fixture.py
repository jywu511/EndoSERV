from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data/jywu/code"))
    parser.add_argument("--out", type=Path, default=Path("scratch/c3vd"))
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    base = args.root / "ace_old/data/sample_dir7"
    depth = args.root.parent / "dataset/C3VD_origin/SAMPLE_DIR7/depth"

    def link(dst, src):
        src = src.resolve(strict=True)
        dst.parent.mkdir(exist_ok=True, parents=True)
        if dst.is_symlink() and dst.resolve() == src:
            return
        dst.symlink_to(src)

    for i in range(args.count):
        for name in ("train", "test"):
            for branch in (
                ["calibration", "rgb", "poses"] if name == "train" else ["calibration", "rgb"]
            ):
                file = f"{i:04}_color.png" if branch == "rgb" else f"{i:04}.txt"
                path = Path(name) / branch / file
                link(args.out / path, base / path)
        link(args.out / "train/depth" / f"{i:04}.png", depth / f"{i}.png")
        archive = args.root / "dsacstar-master/data/endoslam2_aug/train"
        for folder in ("poses", "calibration", "virtual"):
            file = f"{i:04}.png" if folder == "virtual" else f"{i:04}.txt"
            target = "rgb" if folder == "virtual" else folder
            link(args.out.parent / "offline" / target / file, archive / folder / file)


if __name__ == "__main__":
    main()
