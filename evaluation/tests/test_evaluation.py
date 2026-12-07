"""Tests for surface metrics and validity."""

import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluation.metrics import mesh_metrics, nmc_metrics, sample_surface
from evaluation.validity import self_intersecting_faces, validity_metrics


def test_identical_meshes():
    s = trimesh.creation.icosphere(4, 0.8)
    gp, gn = sample_surface(s.vertices, s.faces, 100_000, seed=1)
    m = mesh_metrics(s.vertices, s.faces, s.vertices, s.faces, gp, gn, bound=0.9375)
    assert m["fscore"] > 0.9999 and m["normal_consistency"] > 0.9999 and m["chamfer_l1"] < 1e-9


def test_offset_sphere_chamfer():
    """Concentric spheres r and r + delta: every distance is ~delta."""
    a = trimesh.creation.icosphere(5, 0.8)
    b = trimesh.creation.icosphere(5, 0.83)
    gp, gn = sample_surface(a.vertices, a.faces, 50_000, seed=1)
    m = mesh_metrics(b.vertices, b.faces, a.vertices, a.faces, gp, gn, n_samples=50_000, bound=0.5)
    assert abs(m["chamfer_l1"] - 0.03) < 3e-3
    assert m["fscore"] < 0.05
    assert m["normal_consistency"] > 0.99


def test_nmc_protocol():
    """
    Point-to-point distances leave a sampling floor (a cube's samples are spaced ~0.0045
    diagonal at 100k, wider than 0.003), so identical meshes don't reach F1 = 1.
    """
    c = trimesh.creation.box((1.0, 1.0, 1.0)).subdivide().subdivide()
    same = nmc_metrics(c.vertices, c.faces, c.vertices, c.faces)
    assert same["nmc_f1"] > 0.7 and same["nmc_ef1"] > 0.5 and same["nmc_nc"] > 0.99
    shrunk = nmc_metrics(c.vertices * (1 - 0.02 * np.sqrt(3)), c.faces, c.vertices, c.faces)
    assert shrunk["nmc_f1"] < 0.05 and shrunk["nmc_ef1"] < 0.05
    assert shrunk["nmc_cd_l2"] > 10 * same["nmc_cd_l2"]
    s = trimesh.creation.icosphere(4, 0.8)
    m = nmc_metrics(s.vertices, s.faces, s.vertices, s.faces)
    assert m["nmc_f1"] > 0.9 and m["nmc_ecd"] == 0.0 and m["nmc_ef1"] == 1.0
    m = nmc_metrics(np.zeros((0, 3)), np.zeros((0, 3), int), c.vertices, c.faces)
    assert m["nmc_f1"] == 0.0 and np.isnan(m["nmc_cd_l2"])


def test_self_intersections():
    s = trimesh.creation.icosphere(3, 0.5)
    assert not self_intersecting_faces(s.vertices, s.faces).any()
    t = s.copy()
    t.apply_translation([0.4123, 0.0311, 0.0177])
    both = trimesh.util.concatenate([s, t])
    mask = self_intersecting_faces(both.vertices, both.faces)
    assert 0 < mask.mean() < 0.5
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]], float)
    assert self_intersecting_faces(v, np.array([[0, 1, 2], [3, 4, 5]])).all()


def test_validity_sphere_and_open():
    s = trimesh.creation.icosphere(2)
    r = validity_metrics(s.vertices, s.faces)
    assert r["watertight"] == 1.0 and r["self_intersect_frac"] == 0.0 and r["n_components"] == 1
    r = validity_metrics(s.vertices, s.faces[:-3])
    assert r["watertight"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
