import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def unit(x):
    length = np.linalg.norm(x)
    if length < 1e-10:
        raise ValueError("Degenerate direction")
    return x / length


def route(points, n=200):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or n < 2:
        raise ValueError("Need at least two 3D points and two samples")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if np.any(np.diff(s) <= 0):
        raise ValueError("Remove repeated centreline points")
    centers = np.stack([np.interp(np.linspace(0, s[-1], n), s, x) for x in points.T], 1)
    right = None
    for i, origin in enumerate(centers):
        z = unit(centers[min(i + 1, n - 1)] - centers[min(i, n - 2)])
        if right is None or abs(right @ z) > 0.999:
            axis = np.eye(3)[np.argmin(np.abs(z))]
            right = unit(np.cross(axis, z))
        right = unit(right - (right @ z) * z)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([right, np.cross(z, right), z])
        T[:3, 3] = origin
        yield T


def perturb(poses, mm_per_unit, seed=42, views=5):
    if mm_per_unit <= 0 or views < 1:
        raise ValueError("Validate distance units and view count")
    r = np.random.default_rng(seed)
    for base in poses:
        for _ in range(views):
            T = base.copy()
            T[:3, 3] += unit(r.normal(size=3)) * r.random() ** (1 / 3) * 4 / mm_per_unit
            T[:3, :3] = (
                T[:3, :3] @ Rotation.from_euler("xyz", r.uniform(-10, 10, 3), degrees=True).as_matrix()
            )
            yield T


class Renderer:
    def __init__(self, mesh, K, width, height):
        import open3d as o3d

        m = o3d.io.read_triangle_mesh(str(mesh))
        if not m.has_triangles():
            raise ValueError(f"No triangles in {mesh}")
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
        v, u = np.mgrid[:height, :width]
        self.rays = (np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T).astype(np.float32)

    def __call__(self, T):
        dirs = self.rays @ T[:3, :3].T
        origin = np.broadcast_to(T[:3, 3], dirs.shape)
        rays = np.concatenate([origin, dirs], -1).astype(np.float32)
        result = self.scene.cast_rays(rays)
        depth = result["t_hit"].numpy()
        ok = np.isfinite(depth) & (depth > 0)
        if not ok.any():
            raise ValueError("Camera has no valid intersections. Check mesh coordinates and scale")
        normals = result["primitive_normals"].numpy()
        light = np.abs((normals * dirs).sum(-1)) / np.linalg.norm(dirs, axis=2)
        falloff = 1 / (1 + (depth / np.median(depth[ok])) ** 2)
        rgb = (0.15 + 1.6 * light * falloff)[..., None] * np.array([231, 152, 138])
        rgb[~ok] = 0
        return np.clip(rgb, 0, 255).astype(np.uint8), np.where(ok, depth, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--K", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--centerline", type=Path, help="Nx3 whitespace-delimited model coordinates")
    g.add_argument("--poses", type=Path, help="Ordered [N,4,4] virtual camera-to-model poses (.npy)")
    parser.add_argument("--mm-per-unit", type=float, required=True)
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--views", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    K = np.loadtxt(args.K)
    render = Renderer(args.mesh, K, args.width, args.height)
    if args.centerline:
        poses = route(np.loadtxt(args.centerline), args.positions)
        poses = perturb(poses, args.mm_per_unit, args.seed, args.views)
    else:
        poses = np.load(args.poses, allow_pickle=False)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Expected N x 4 x 4")
    args.out.mkdir(parents=True, exist_ok=False)
    for folder in ["rgb", "calibration", "poses", "depth"]:
        (args.out / folder).mkdir()
    for i, T in enumerate(poses):
        color, d = render(T)
        name = f"{i:06}"
        Image.fromarray(color).save(args.out / "rgb" / (name + ".png"))
        np.save(args.out / "depth" / (name + ".npy"), d)
        np.savetxt(args.out / "calibration" / (name + ".txt"), K)
        np.savetxt(args.out / "poses" / (name + ".txt"), T)


if __name__ == "__main__":
    main()
