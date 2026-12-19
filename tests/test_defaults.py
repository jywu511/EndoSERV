import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
from endoserv.config import Settings
from endoserv.textures import resolve, texture_paths, valid_image


class DefaultTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "view.png"
        Image.new("RGB", (48, 48), (80, 95, 120)).save(self.src)
        self.gallery = SimpleNamespace(files=[self.src])
        self.folder = self.root / "cache"
        self.folder.mkdir()
        self.cfg = Settings()
        self.out = self.root / "out"

    def rows(self):
        return [
            json.loads(line) for line in (self.out / "texture_sources.jsonl").read_text().splitlines()
        ]

    def test_explicit_settings(self):
        for name in ("route", "smoke", "offline", "offline_strict", "phantom", "animal_unet"):
            cfg = Settings.load(Path(__file__).resolve().parents[1] / "configs" / (name + ".json"))
            self.assertEqual(cfg.head, "new_case")
            self.assertEqual(cfg.guidance_scale, 4.0)
            if name == "offline_strict":
                self.assertEqual(cfg.texture_policy, "strict")
            self.assertNotIn("", asdict(cfg).values())
            cfg.save(self.out / "settings.json")
            self.assertEqual(cfg, Settings.load(self.out / "settings.json"))
        self.assertEqual(cfg.refinement, "unet")
        self.assertTrue(cfg.decoder.endswith("unet_recon.pth"))

    def test_bad_cache_no_mutation(self):
        paths = texture_paths(self.folder, self.src.name)
        Image.new("RGB", (32, 32), "black").save(paths[0])
        paths[1].write_bytes(b"bad")
        Image.new("RGB", (32, 32), "green").save(paths[2])
        original = {p: p.read_bytes() for p in self.folder.iterdir()}
        first = resolve(self.gallery, self.folder, self.out, self.cfg)[0]
        self.assertEqual(len(first), 8)
        self.assertTrue(all(map(valid_image, first)))
        self.assertEqual(self.rows()[2]["source"], "cache")
        self.assertNotIn("seed", self.rows()[2])
        self.assertEqual(sum(r["source"] == "source_aug" for r in self.rows()), 7)
        again = resolve(self.gallery, self.folder, self.root / "second", self.cfg)[0]
        self.assertEqual([p.read_bytes() for p in first], [p.read_bytes() for p in again])
        self.assertEqual({p: p.read_bytes() for p in self.folder.iterdir()}, original)

    def test_filtered_generation(self):
        def generate(source, prompt, seed):
            if seed == 42:
                return None
            if seed == 43:
                return Image.new("RGB", source.size, "black")
            return source

        paths = resolve(self.gallery, self.folder, self.out, self.cfg, generate)[0]
        self.assertTrue(all(map(valid_image, paths)))
        self.assertEqual(
            [r["source"] for r in self.rows()], ["source_aug"] * 2 + ["instruct_pix2pix"] * 6
        )
        self.assertEqual([r["seed"] for r in self.rows()], list(range(42, 50)))

    def test_legacy_slots(self):
        for i in range(1, 9):
            directory = self.folder / f"real{i}"
            directory.mkdir()
            (directory / self.src.name).write_bytes(self.src.read_bytes())
        resolve(self.gallery, self.folder, self.out, replace(self.cfg, texture_policy="strict"))
        self.assertTrue(all("prompt" not in r and r["source"] == "cache" for r in self.rows()))

    def test_missing_first_legacy_directory(self):
        second = self.folder / "real2"
        second.mkdir()
        (second / self.src.name).write_bytes(self.src.read_bytes())
        resolve(self.gallery, self.folder, self.out, self.cfg)
        self.assertEqual(self.rows()[1]["source"], "cache")
        self.assertNotIn("prompt", self.rows()[1])
        self.assertEqual(sum(r["source"] == "source_aug" for r in self.rows()), 7)

    def test_strict_policy(self):
        with self.assertRaisesRegex(ValueError, "blank texture"):
            resolve(self.gallery, self.folder, self.out, replace(self.cfg, texture_policy="strict"))
        self.assertFalse((self.out / "texture_sources.jsonl").exists())
        self.assertFalse((self.out / "source_aug").exists())
