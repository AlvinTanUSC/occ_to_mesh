"""Mesh loading, validation, decimation and normalisation to [-1, 1]^3."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh


@dataclass
class PreparedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    center: np.ndarray
    scale: float
    n_faces_raw: int
    decimated: bool


class MeshRejected(Exception):
    pass


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def _decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    import fast_simplification

    v, f = fast_simplification.simplify(
        mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32),
        target_count=target_faces,
    )
    return _clean(trimesh.Trimesh(v.astype(np.float64), f, process=True))


def prepare_mesh(
    path: str,
    bound: float = 0.9375,
    max_faces: Optional[int] = 50_000,
    min_faces: int = 4,
) -> PreparedMesh:
    """Load, clean, validate, decimate and normalise a mesh for divergence-theorem moments."""
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) < min_faces:
        raise MeshRejected("empty or not a triangle mesh")
    mesh = _clean(mesh)
    n_raw = len(mesh.faces)
    if not mesh.is_volume:
        raise MeshRejected("not a closed, consistently oriented volume")

    decimated = False
    if max_faces is not None and n_raw > max_faces:
        mesh = _decimate(mesh, max_faces)
        decimated = True
        if not mesh.is_volume:
            raise MeshRejected("decimation broke watertightness")

    if mesh.volume < 0:
        mesh.invert()

    lo, hi = mesh.bounds
    center = 0.5 * (lo + hi)
    extent = float((hi - lo).max())
    if extent <= 0:
        raise MeshRejected("zero extent")
    scale = 2.0 * bound / extent
    verts = (mesh.vertices - center) * scale
    return PreparedMesh(verts, np.asarray(mesh.faces, dtype=np.int64), center, scale, n_raw, decimated)
