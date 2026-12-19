import json
from pathlib import Path
import numpy as np
from .data import pose


def rpe(pred_a, pred_b, gt_a, gt_b):
    p = pred_a[:3, :3].T @ pred_b[:3, :3]
    g = gt_a[:3, :3].T @ gt_b[:3, :3]
    return np.degrees(np.arccos(np.clip((np.trace(p.T @ g) - 1) / 2, -1, 1)))


def evaluate(path, truth, mm_per_unit):
    if mm_per_unit <= 0:
        raise ValueError("Provide the calibrated model-unit to mm conversion")
    used = set()
    previous = None
    errors, angles = [], []
    failed = missing = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = row["id"]
            if key in used or Path(key).name != key:
                raise ValueError(f"Duplicate or invalid ID {key}")
            used.add(key)
            gtfile = Path(truth) / (key + ".txt")
            if row["pose"] is None:
                failed += 1
                previous = None
                continue
            if not gtfile.exists():
                missing += 1
                previous = None
                continue
            T = np.array(row["pose"], dtype=float)
            G = pose(gtfile).numpy().astype(float)
            if T.shape != (4, 4) or not np.isfinite(T).all():
                raise ValueError(f"Invalid prediction {key}")
            errors.append(np.linalg.norm(T[:3, 3] - G[:3, 3]) * mm_per_unit)
            if previous is not None and row.get("sequence_index", len(used)) == previous[2] + 1:
                angles.append(rpe(previous[0], T, previous[1], G))
            previous = (T, G, row.get("sequence_index", len(used)))

    def stats(x):
        return dict(n=len(x), mean=float(np.mean(x)) if x else None, sd=float(np.std(x)) if x else None)

    return dict(
        frames=len(used),
        failed=failed,
        missing_reference=missing,
        ate_mm=stats(errors),
        rotational_rpe_deg=stats(angles),
    )
