"""Tests for the marching-cubes table and the baselines."""

import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from baseline.marching_cubes import marching_cubes, triangle_table
from baseline.methods import mc_field, upsample_trilinear
from dataset.moments import box_legendre_moments


def _sphere_field(n=65, r=0.6):
    x = np.linspace(-1, 1, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return x, r - np.sqrt(X ** 2 + Y ** 2 + Z ** 2)


def test_table_shape():
    for amb in ("separate", "join"):
        T = triangle_table(amb)
        assert T.shape == (256, 5, 3)
        assert (T[0] < 0).all() and (T[255] < 0).all()
        assert (T[1:255, 0, 0] >= 0).all()


def test_sphere_matches_skimage():
    x, f = _sphere_field()
    v, fc = marching_cubes(f, 0.0, spacing=x[1] - x[0], origin=(-1, -1, -1))
    m = trimesh.Trimesh(v, fc, process=False)
    assert m.is_watertight and m.is_winding_consistent and m.euler_number == 2
    assert abs(m.volume - 4 / 3 * np.pi * 0.6 ** 3) / m.volume < 3e-3
    try:
        from skimage.measure import marching_cubes as skmc
    except ImportError:
        return
    vs, fs, _, _ = skmc(f, 0.0, spacing=(x[1] - x[0],) * 3)
    ms = trimesh.Trimesh(vs, fs, process=False)
    assert len(fs) == len(fc)
    assert abs(abs(ms.volume) - m.volume) / m.volume < 1e-4


def test_random_fields_watertight():
    rng = np.random.default_rng(0)
    for amb in ("separate", "join"):
        for _ in range(20):
            v, f = marching_cubes(rng.random((10, 10, 10)), 0.5, ambiguity=amb)
            m = trimesh.Trimesh(v, f, process=False)
            assert m.is_watertight and m.is_winding_consistent and m.volume > 0


def test_torus_genus():
    x = np.linspace(-1, 1, 64)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    f = 0.25 - np.sqrt((np.sqrt(X ** 2 + Y ** 2) - 0.55) ** 2 + Z ** 2)
    v, fc = marching_cubes(f, 0.0, spacing=x[1] - x[0], origin=(-1, -1, -1))
    m = trimesh.Trimesh(v, fc, process=False)
    assert m.is_watertight and m.euler_number == 0


def test_upsample_identity_and_constant():
    occ = np.random.default_rng(1).random((8, 8, 8))
    assert np.allclose(upsample_trilinear(occ, 1), occ)
    assert np.allclose(upsample_trilinear(np.full((4, 4, 4), 0.3), 4), 0.3)


def test_box_baselines_recover_box():
    lo, hi = np.array([-0.5, -0.4, -0.3]), np.array([0.45, 0.5, 0.6])
    lam = box_legendre_moments(lo, hi, 48)
    for v, f in (mc_field(lam, 48, 64),):
        m = trimesh.Trimesh(v, f, process=False)
        assert m.is_watertight
        assert np.allclose(m.bounds, [lo, hi], atol=0.05)
        assert abs(m.volume - np.prod(hi - lo)) / np.prod(hi - lo) < 0.03


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
