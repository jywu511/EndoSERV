import unittest
import tempfile
from pathlib import Path
import json
import torch
import numpy as np
from endoserv.augment import rotation, warp
from endoserv.geometry import grid, reprojection, solve, sample
from endoserv.config import Settings
from endoserv.retrieval import around, window
from endoserv.online import Confidence, Latest, timed_stream
from endoserv.data import Stream
from endoserv.evaluate import evaluate, rpe
from endoserv.offline import cosine_distance
from endoserv.models import Decoder
from endoserv.vendor.recon import ReconDecoder
from tools.render import route, perturb


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = torch.tensor([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])
        self.uv = grid(60, 80)
        self.rays = torch.cat([self.uv, torch.ones(4800, 1)], 1) @ self.K.inverse().T

    def test_grid(self):
        self.assertEqual(self.uv.shape, (4800, 2))
        self.assertEqual(self.uv[0].tolist(), [4, 4])
        self.assertEqual(self.uv[-1].tolist(), [636, 476])

    def test_mask(self):
        mask = torch.zeros(480, 640, dtype=torch.bool)
        mask[12, 20] = True
        self.assertEqual(sample(mask, 1024).unique().item(), 82)

    def test_proj(self):
        p = self.rays[0:1] * 2
        loss = reprojection(p, self.uv[:1], self.K, torch.eye(4), 0.6)
        self.assertLess(float(loss), 0.001)
        p = torch.tensor([[0.0, 0.0, -1.0]], requires_grad=True)
        loss = reprojection(p, torch.tensor([[320.0, 240.0]]), self.K, torch.eye(4), 0)
        self.assertEqual(float(loss), 11)
        loss.backward()
        self.assertEqual(p.grad[0, 2].item(), -1)

    def test_robust_endpoints(self):
        p = torch.tensor([[0.0, 0.0, 1.0]])
        uv = torch.tensor([[323.0, 244.0]])
        for progress, tau in [(0, 50), (1, 1)]:
            loss = reprojection(p, uv, self.K, torch.eye(4), progress)
            self.assertAlmostEqual(loss.item(), tau * np.tanh(7 / tau), places=5)

    def test_absolute_pnp(self):
        torch.manual_seed(7)
        R = rotation(torch.tensor([[0.2, -0.25, 0.1]]))[0]
        t = torch.tensor([0.5, -1.0, 2.0])
        xyz = (self.rays * (1 + torch.rand(4800, 1) * 5)) @ R.T + t
        xyz[::5] = torch.randn_like(xyz[::5]) * 10
        result = solve(xyz.T.reshape(1, 3, 60, 80), self.K, Settings())
        self.assertEqual(result.total, 4800)
        self.assertGreaterEqual(result.count, 3840)
        np.testing.assert_allclose(result.pose[:3, :3], R.numpy(), atol=1e-3)
        np.testing.assert_allclose(result.pose[:3, 3], t.numpy(), atol=0.005)

    def test_invalid_map(self):
        self.assertIsNone(solve(torch.zeros(1, 3, 60, 80), self.K, Settings()).pose)

    def test_warp(self):
        K = torch.tensor([[[10.0, 0.0, 3.0], [0.0, 10.0, 3.0], [0.0, 0.0, 1.0]]])
        x = torch.rand(1, 3, 8, 8)
        d = torch.ones(1, 8, 8)
        R = rotation(torch.zeros(1, 3))
        torch.testing.assert_close(warp(x, d, K, R, K), x, atol=2e-6, rtol=0)
        K2 = K.clone()
        K2[0, 0, 2] += 1
        actual = warp(x, d, K, R, K2)
        torch.testing.assert_close(actual[:, :, :, 1:], x[:, :, :, :-1], atol=2e-6, rtol=0)
        d[:, 3, 3] = 0
        self.assertEqual(warp(x, d, K, R, K)[0, :, 3, 3].sum(), 0)

    def test_route(self):
        poses = list(perturb(route([[0, 0, 0], [0, 0, 100]]), 1))
        self.assertEqual(len(poses), 1000)
        for i, T in enumerate(poses):
            self.assertLessEqual(np.linalg.norm(T[:3, 3] - [0, 0, (i // 5) * 100 / 199]), 4)
            self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1)


class ProtocolTests(unittest.TestCase):
    def test_timed_ingestion(self):
        stream = list(range(150))
        observed = list(timed_stream(stream, stream[:100], 10000))
        self.assertEqual(observed[-1], (149, 149, list(range(50, 150))))
        for i, frame, snapshot in observed:
            self.assertEqual(i, frame)
            self.assertEqual(snapshot, list(range(i - 99, i + 1)))

    def test_unlabeled_stream(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for name in ("poses", "calibration", "rgb"):
                (base / name).mkdir()
            for k in ("10", "1", "2"):
                (base / "poses" / (k + ".txt")).write_text("MUST NEVER READ")
                (base / "calibration" / (k + ".txt")).write_text("100")
                Image.new("RGB", (320, 240)).save(base / "rgb" / (k + "_color.png"))
            stream = Stream(base, Settings())
            self.assertEqual([x.id for x in stream], ["1", "2", "10"])
            self.assertEqual(stream[0].K[0, 0], 200)
            self.assertFalse(hasattr(stream[0], "pose"))

    def test_window(self):
        self.assertEqual(window(torch.tensor([0, 5, 7, 5, 6]), 8, 3), [5, 6, 7])
        self.assertEqual(window(torch.tensor([1, 4]), 6, 2), [0, 1])
        self.assertEqual(around(999, 1000, 100), list(range(900, 1000)))

    def test_confidence(self):
        c = Confidence(Settings())
        for i in [90, 110] * 25:
            self.assertTrue(c.observe(i).confident)
        self.assertFalse(c.observe(80).confident)
        self.assertFalse(c.alert)
        self.assertTrue(c.observe(70).alert)
        for _ in range(18):
            self.assertFalse(c.observe(76).trigger)
        self.assertEqual(list(c.good), [90, 110] * 25)
        self.assertTrue(c.observe(75).trigger)
        self.assertTrue(c.observe(110).confident)
        self.assertFalse(c.alert)

    def test_latest(self):
        queue = Latest()
        queue.put(1)
        queue.put(2)
        queue.close()
        self.assertEqual(list(queue), [2])
        self.assertEqual(queue.dropped, 1)

    def test_cosine(self):
        x = torch.ones(1, 3, 2, 2)
        self.assertAlmostEqual(cosine_distance(x, -x).item(), 2, places=5)

    def test_archived_decoder(self):
        m = Decoder().eval()
        x = torch.randn(1, 512, 3, 4)
        with torch.no_grad():
            torch.testing.assert_close(m(x), ReconDecoder.forward(m, x)[("disp", 2)], rtol=0, atol=0)

    def test_metrics_and_gaps(self):
        eye = np.eye(4)
        turn = eye.copy()
        turn[:2, :2] = [[0, -1], [1, 0]]
        self.assertAlmostEqual(rpe(eye, turn, eye, eye), 90)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for i in range(4):
                np.savetxt(root / f"{i}.txt", eye)
                T = eye.copy()
                T[0, 3] = 0.1
                rows.append(dict(id=str(i), pose=T.tolist() if i != 2 else None))
            p = root / "out.jsonl"
            p.write_text("".join(json.dumps(x) + "\n" for x in rows))
            result = evaluate(p, root, 100)
            self.assertEqual(result["failed"], 1)
            self.assertEqual(result["ate_mm"]["mean"], 10)
            self.assertEqual(result["rotational_rpe_deg"]["n"], 1)
