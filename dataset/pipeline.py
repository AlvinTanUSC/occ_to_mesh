"""
Per-shape processing: mesh -> normalised mesh, Legendre moments, occupancy grids, surface samples.
"""

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import trimesh

from .mesh_io import MeshRejected, prepare_mesh
from .moments import legendre_volume_moments, legendre_volume_moments_torch
from .occupancy import occupancy_from_moments, truncation_error_sq
from .voxelize import overlap_volume, ray_integrate


@dataclass
class BuildConfig:
    order: int = 63
    input_order: int = 63
    resolutions: List[int] = field(default_factory=lambda: [16, 32, 64])
    n_rays: int = 1024
    moment_rays: int = 512
    method: str = "exact"
    device: str = "cpu"
    float32: bool = False
    moment_chunk_points: int = 1 << 16
    bound: float = 0.9375
    max_faces: Optional[int] = 20_000
    n_surface: int = 100_000
    vol_tol: Optional[float] = None
    max_overlap: Optional[float] = 1e-4


def shape_id_from_path(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def process_shape(path: str, out_dir: str, cfg: BuildConfig) -> dict:
    """Process one mesh file; returns its record (also written to out_dir/records/<id>.json)."""
    sid = shape_id_from_path(path)
    rec_path = os.path.join(out_dir, "records", sid + ".json")
    npz_path = os.path.join(out_dir, "shapes", sid + ".npz")
    record = {"id": sid, "source": os.path.abspath(path)}
    t0 = time.time()
    try:
        pm = prepare_mesh(path, bound=cfg.bound, max_faces=cfg.max_faces)
        mesh = trimesh.Trimesh(pm.vertices, pm.faces, process=False)
        volume = float(mesh.volume)
        # Interpenetrating or nested shells are counted twice by occupancy and moments.
        overlap = overlap_volume(pm.vertices, pm.faces, cfg.n_rays) / volume
        if cfg.max_overlap is not None and overlap > cfg.max_overlap:
            raise MeshRejected(f"overlapping shells ({overlap:.2e} of volume counted twice)")

        occ, _ = ray_integrate(pm.vertices, pm.faces, cfg.n_rays, cfg.resolutions)
        if cfg.method == "rays":
            _, lam = ray_integrate(pm.vertices, pm.faces, cfg.moment_rays, (), cfg.order)
        t_rays = time.time() - t0
        if cfg.method == "exact":
            if cfg.device == "cpu":
                lam = legendre_volume_moments(pm.vertices, pm.faces, cfg.order,
                                              dtype=np.float32 if cfg.float32 else np.float64)
            else:
                import torch
                cuda = torch.device(cfg.device).type == "cuda"
                if cuda:
                    with torch.cuda.device(cfg.device):
                        torch.cuda.reset_peak_memory_stats()
                lam = legendre_volume_moments_torch(
                    pm.vertices, pm.faces, cfg.order, device=cfg.device,
                    dtype=torch.float32 if cfg.float32 else torch.float64,
                    chunk_points=cfg.moment_chunk_points)
                if cuda:
                    record["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated(cfg.device) / 1e9
                    record["gpu_peak_reserved_gb"] = torch.cuda.max_memory_reserved(cfg.device) / 1e9
        elif cfg.method != "rays":
            raise ValueError(f"unknown method {cfg.method!r}")
        t_mom = time.time() - t0 - t_rays

        vol_err = abs(lam[0, 0, 0] - volume) / volume
        if cfg.method == "exact":
            # Rays: the quadrature error is recorded, not rejected (it is largest on thin axis-aligned walls).
            tol = cfg.vol_tol if cfg.vol_tol is not None else (1e-4 if cfg.float32 else 1e-7)
            if vol_err > tol:
                raise MeshRejected(f"moment volume mismatch {vol_err:.2e}")
        occ_vol_err = {R: abs(o.sum() * (2.0 / R) ** 3 - volume) / volume for R, o in occ.items()}

        arrays = {
            "vertices": pm.vertices.astype(np.float32),
            "faces": pm.faces.astype(np.int32),
            "moments": lam.astype(np.float32),
        }
        for R, o in occ.items():
            arrays[f"occ_exact_{R}"] = o.astype(np.float32)
            arrays[f"occ_moment_{R}"] = occupancy_from_moments(
                lam, R, order=min(cfg.input_order, cfg.order)).astype(np.float32)
        if cfg.n_surface > 0:
            seed = int(hashlib.md5(sid.encode()).hexdigest()[:8], 16)
            pts, fidx = trimesh.sample.sample_surface(mesh, cfg.n_surface, seed=seed)
            arrays["surface_points"] = pts.astype(np.float32)
            arrays["surface_normals"] = mesh.face_normals[fidx].astype(np.float32)

        tmp = npz_path[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, npz_path)

        record.update({
            "status": "ok",
            "n_vertices": int(len(pm.vertices)),
            "n_faces": int(len(pm.faces)),
            "n_faces_raw": int(pm.n_faces_raw),
            "decimated": bool(pm.decimated),
            "center": pm.center.tolist(),
            "scale": float(pm.scale),
            "volume": volume,
            "area": float(mesh.area),
            "overlap_rel": float(overlap),
            "moment_volume_rel_err": float(vol_err),
            "occ_volume_rel_err": {str(R): float(e) for R, e in occ_vol_err.items()},
            "truncation_eps2": {str(N): truncation_error_sq(lam, N)
                                for N in (8, 16, 24, 32, 48, 63, 64) if N <= cfg.order},
            "time_rays_s": round(t_rays, 3),
            "time_moments_s": round(t_mom, 3),
        })
    except MeshRejected as e:
        record.update({"status": "rejected", "reason": str(e)})
    except Exception as e:
        record.update({"status": "error", "reason": f"{type(e).__name__}: {e}"})
    record["time_total_s"] = round(time.time() - t0, 3)
    record["config"] = asdict(cfg)
    _write_json(rec_path, record)
    return record
