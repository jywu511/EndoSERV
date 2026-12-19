import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

SOURCE = {
    "ace": """LICENSE ace_network.py ace_trainer.py ace_loss.py ace_util.py dataset.py train_ace.py test_ace.py
ace_trainer_recon_augment.py train_ace_recon_augment.py recon_network.py layers.py
ace_trainer_for_uncertainty.py train_ace_uncertainty.py test_ace_until_uncertain.py
0825_run_endoserv_animal_trial*.py 0829_run_all_refine.py 1112_run_ace_ours_all.py
1017_test_retrieval_from_index.py 1023_retrieval_as_tta.py dsacstar/*.cpp dsacstar/*.h dsacstar/setup.py
revision_r32_20261107/export_correspondences.py revision_r32_20261107/ace_audit/probe_solver_config.py""",
    "dsacstar-master": """LICENSE 0526_gray.py 1023_gray_human.py 0605_finetune_recon_endoslam2_real2.py
ace_network.py layers.py recon_network.py dataset_9_contrast_negative.py dataset_human_contrast.py
dataset_for_tune_gray_aug.py dsacstar/*.cpp dsacstar/*.h dsacstar/setup.py""",
    "pytorch-CycleGAN-and-pix2pix": """LICENSE models/networks.py models/cycle_gan_model.py models/base_model.py
data/unaligned_dataset.py data/base_dataset.py util/image_pool.py options/*.py train.py test.py
0825_run_endoserv_animal_trial.py init_cyclegan.py""",
    "C3VD_pose_estimation": """model_unet.py 1103_train_unet_recon3.py 1103_train_unet_recon4.py
1103_test_unet_recon.py 1103_test_unet_recon_for_gt.py datasets/c3vd_dataset_aug3.py datasets/nerf_mono_dataset_aug.py""",
    "diffuseMix": "main.py main2.py augment/handler.py augment/diffuseMix.py",
    "R2Former": "LICENSE model/network.py model/Deit.py model/normalization.py model/pos_embed.py",
    "monodepth2-master": "LICENSE",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("recovery"))
    args = parser.parse_args()
    base = Path("..")
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    hashes = {}
    with zipfile.ZipFile(out / "legacy_source.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for folder, patterns in SOURCE.items():
            for pattern in patterns.split():
                matches = sorted((base / folder).glob(pattern))
                if not matches:
                    raise FileNotFoundError(pattern)
                for src in matches:
                    key = str(src.relative_to(base))
                    z.write(src, key)
                    hashes[key] = sha(src)
    (out / "legacy_sha256.json").write_text(json.dumps(hashes, indent=2))
    print("Source files", len(hashes))
    manifest = {}

    def snapshot(src, dst):
        if dst not in manifest:
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            digest = sha(src)
            if sha(dst) != digest:
                raise IOError(dst)
            manifest[dst] = digest
        return str(dst)

    for name in ("route", "phantom", "offline", "smoke"):
        cfg = json.loads(Path(f"configs/{name}.json").read_text())
        for part in ("encoder", "decoder", "retrieval"):
            if cfg.get(part):
                src = Path(cfg[part])
                cfg[part] = snapshot(src, out / "weights" / src.name)
        if "cycle_dir" in cfg:
            root = Path(cfg["cycle_dir"])
            dest = out / "weights" / root.name
            for net in ("G_A", "G_B", "D_A", "D_B"):
                filename = cfg.get("cycle_epoch", "latest") + "_net_" + net + ".pth"
                snapshot(root / filename, dest / filename)
            cfg["cycle_dir"] = str(dest)
            fractals = out / "fractals"
            for src in sorted(Path(cfg["fractals"]).glob("*.png")):
                snapshot(src, fractals / src.name)
            cfg["fractals"] = str(fractals)
        (out / (name + ".json")).write_text(json.dumps(cfg, indent=2))
    for filename in [
        "ace/0703_" + scene + "_ours.pt"
        for scene in ("sample_dir", "sample_dir3", "sample_dir6", "sample_dir7")
    ] + [
        "dsacstar-master/0526_grayencoder.pt",
        "C3VD_pose_estimation/tmp/1111_0_16_44_to_0_18_25_crop_new_0_400/models/weights_79/unet_recon.pth",
        "ace/1111_0_16_44_to_0_18_25_crop_new_0_4009_epoch.pt",
    ]:
        snapshot(base / filename, out / "weights" / "archived" / filename)
    for path in [out / "legacy_source.zip", *out.glob("*.json")]:
        manifest[path] = sha(path)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in manifest.items()))
    print("verified files", len(manifest))


if __name__ == "__main__":
    main()
