import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps

PROMPTS = (
    "bleed",
    "inflamed red",
    "pale yellow and orange areas",
    "Pinkish hue",
    "ulcerated regions",
    "a sketch with crayon",
    "mosaic",
    "slightly reddish",
)


def legacy_layout(folder):
    return any((folder / f"real{i}").is_dir() for i in range(1, 9))


def texture_paths(folder, filename, legacy=None):
    folder = Path(folder)
    if legacy is None:
        legacy = legacy_layout(folder)
    if legacy:
        return [folder / f"real{i}" / filename for i in range(1, 9)]
    return [folder / f"{filename}_generated_{prompt}_0.jpg" for prompt in PROMPTS]


def valid_image(path):
    try:
        with Image.open(path) as im:
            return im.convert("RGB").getbbox() is not None
    except (OSError, ValueError):
        return False


def source_augmentation(source, index, seed):
    rng = np.random.default_rng(seed)
    x = np.asarray(source, dtype=np.float32) / 255
    if index == 5:
        edges = ImageOps.grayscale(source).filter(ImageFilter.FIND_EDGES)
        return Image.blend(source, ImageOps.invert(edges).convert("RGB"), 0.55)
    if index == 6:
        coarse = source.resize((32, 32), Image.Resampling.BOX).resize(
            source.size, Image.Resampling.NEAREST
        )
        return Image.blend(source, coarse, 0.6)
    scales = {
        0: (1.25, 0.78, 0.70),
        1: (1.22, 0.91, 0.85),
        2: (1.15, 1.08, 0.75),
        3: (1.13, 0.91, 1.07),
        4: (1.20, 1.06, 1.05),
        7: (1.08, 0.96, 0.93),
    }
    field = Image.fromarray(rng.random((12, 12)).astype("float32")).resize(
        source.size, Image.Resampling.BICUBIC
    )
    alpha = np.clip(np.asarray(field)[..., None], 0, 1)
    if index in (0, 4):
        alpha = np.clip((alpha - 0.45) * 3, 0, 1)
    else:
        alpha = 0.65 + 0.35 * alpha
    tint = np.array(scales[index], np.float32)
    y = x * (1 + alpha * (tint - 1))
    if index == 4:
        y += alpha * 0.12
    return Image.fromarray((np.clip(y, 0, 1) * 255).round().astype("uint8"))


def resolve(gallery, folder, output, cfg, generate_one=None):
    """Index eight texture variants per view."""
    folder, output = Path(folder), Path(output)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    legacy = legacy_layout(folder)
    if generate_one is not None and legacy:
        raise ValueError("Use a new folder for diffusion generation, not a legacy real1 cache")
    output.mkdir(parents=True, exist_ok=True)
    total = 0
    table = []
    tmp = output / "texture_sources.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as log:
        for i, filename in enumerate(gallery.files):
            source = None
            files = []
            for j, (prompt, path) in enumerate(
                zip(PROMPTS, texture_paths(folder, filename.name, legacy))
            ):
                seed = cfg.seed + 8 * i + j
                kind = "cache"
                if not valid_image(path):
                    if source is None:
                        with Image.open(filename) as im:
                            source = im.convert("RGB").resize((512, 512))
                        if source.getbbox() is None:
                            raise ValueError(f"Blank source render {filename}")
                    generated = None
                    if generate_one is not None and not path.exists():
                        generated = generate_one(source, prompt, seed)
                    if generated is not None and generated.getbbox():
                        generated.save(path)
                        kind = "instruct_pix2pix"
                    else:
                        if cfg.texture_policy == "strict":
                            raise ValueError(f"Missing, filtered or blank texture {path}")
                        kind = "source_aug"
                        total += 1
                        path = output / "source_aug" / f"{filename.name}.{j + 1}.png"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        source_augmentation(source, j, seed).save(path)
                    if not valid_image(path):
                        raise ValueError(f"No usable texture at {path}")
                files.append(path)
                row = dict(frame=filename.name, slot=j + 1, source=kind, path=str(path))
                if kind != "cache":
                    row["seed"] = seed
                if not legacy or kind == "source_aug":
                    row["prompt"] = prompt
                print(json.dumps(row, ensure_ascii=False), file=log)
            table.append(files)
    tmp.replace(output / "texture_sources.jsonl")
    print(f"Texture slots {8 * len(table)}, source augmentations {total}", flush=True)
    return table


def generate(gallery, folder, model, cfg):
    from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
    import torch

    Path(folder).mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model,
        torch_dtype=torch.float16 if cfg.device.startswith("cuda") else torch.float32,
        use_safetensors=True,
    ).to(cfg.device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    def generate_one(src, prompt, seed):
        rng = torch.Generator(device=cfg.device).manual_seed(seed)
        result = pipe(
            prompt,
            image=src,
            generator=rng,
            num_images_per_prompt=1,
            num_inference_steps=cfg.diffusion_steps,
            guidance_scale=cfg.guidance_scale,
            image_guidance_scale=cfg.image_guidance_scale,
        )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            return None
        return result.images[0]

    return resolve(gallery, folder, folder, cfg, generate_one)
