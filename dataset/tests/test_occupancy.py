"""Tests for the reference voxeliser and the moment -> occupancy reconstruction."""

import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataset.moments import box_legendre_moments, legendre_volume_moments
from dataset.occupancy import occupancy_from_moments, truncation_error_sq, voxel_rmse_bound
from dataset.voxelize import occupancy_fraction, overlap_volume, ray_integrate

LO = np.array([-0.61, -0.2, 0.05])
HI = np.array([0.33, 0.9, 0.71])


def box_mesh(lo, hi):
    box = trimesh.creation.box(extents=hi - lo)
    box.apply_translation(0.5 * (lo + hi))
    return box


def box_fraction(lo, hi, res):
    """Analytic voxel fractions of an axis-aligned box (separable)."""
    t = np.linspace(-1, 1, res + 1)
    h = 2.0 / res
    f = [np.clip(np.minimum(t[1:], hi[a]) - np.maximum(t[:-1], lo[a]), 0, None) / h for a in range(3)]
    return np.einsum("i,j,k->ijk", *f)


def test_voxelizer_box_exact():
    res = 32
    occ = occupancy_fraction(*(lambda b: (b.vertices, b.faces))(box_mesh(LO, HI)), res=res, supersample=8)
    ref = box_fraction(LO, HI, res)
    assert np.abs(occ - ref).max() < 0.13
    assert abs(occ.sum() * (2 / res) ** 3 - np.prod(HI - LO)) < 2e-3


def test_voxelizer_sphere_volume():
    s = trimesh.creation.icosphere(subdivisions=4, radius=0.8)
    occ = occupancy_fraction(s.vertices, s.faces, res=32, supersample=16)
    assert occ.min() > -1e-9 and occ.max() < 1 + 1e-9
    assert abs(occ.sum() * (2 / 32) ** 3 - s.volume) / s.volume < 1e-3


def test_volume_preserved_any_order():
    lam = box_legendre_moments(LO, HI, 24)
    vol = np.prod(HI - LO)
    for N in (0, 3, 10, 24):
        occ = occupancy_from_moments(lam, res=32, order=N, clip=False)
        assert abs(occ.sum() * (2 / 32) ** 3 - vol) < 1e-12


def test_parseval_and_rmse_bound():
    res = 32
    ref = box_fraction(LO, HI, res)
    prev = np.inf
    lam = box_legendre_moments(LO, HI, 48)
    for N in (4, 8, 16, 32, 48):
        occ = occupancy_from_moments(lam, res=res, order=N, clip=False)
        rmse = np.sqrt(np.mean((occ - ref) ** 2))
        bound = voxel_rmse_bound(lam, N)
        assert rmse <= bound + 1e-12, (N, rmse, bound)
        occ_c = occupancy_from_moments(lam, res=res, order=N, clip=True)
        assert np.sqrt(np.mean((occ_c - ref) ** 2)) <= rmse + 1e-12
        assert truncation_error_sq(lam, N) < prev
        prev = truncation_error_sq(lam, N)


def test_square_K_is_invertible():
    """N + 1 = R: moments <-> rebuilt occupancy is a bijection (histopolation)."""
    from dataset.occupancy import cell_average_matrix
    K = cell_average_matrix(15, 16)
    assert np.linalg.cond(K) < 1e6


def test_mesh_pipeline_box():
    """Mesh -> moments -> occupancy agrees with the closed-form box pipeline."""
    b = box_mesh(LO, HI)
    lam = legendre_volume_moments(b.vertices, b.faces, 16)
    a = occupancy_from_moments(lam, res=32)
    c = occupancy_from_moments(box_legendre_moments(LO, HI, 16), res=32)
    assert np.abs(a - c).max() < 1e-12


def test_ray_moments_close_to_exact():
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.75)
    exact = legendre_volume_moments(s.vertices, s.faces, 16)
    _, lam = ray_integrate(s.vertices, s.faces, 256, (32,), 16)
    assert np.linalg.norm(lam - exact) / np.linalg.norm(exact) < 1e-3


def test_multires_occupancy_consistent():
    """All resolutions come from the same rays, so coarse = block average of fine."""
    s = trimesh.creation.torus(0.55, 0.25)
    occ, _ = ray_integrate(s.vertices, s.faces, 256, (16, 64))
    coarse = occ[64].reshape(16, 4, 16, 4, 16, 4).mean(axis=(1, 3, 5))
    assert np.abs(coarse - occ[16]).max() < 1e-12


def test_overlap_volume():
    """Interpenetrating and nested shells are measured; touching shells are not."""
    a = box_mesh(np.array([-0.5, -0.5, -0.5]), np.array([0.3, 0.5, 0.5]))
    for lo, hi, want in (([-0.1, -0.5, -0.5], [0.7, 0.5, 0.5], 0.4),
                         ([0.3, -0.5, -0.5], [0.7, 0.5, 0.5], 0.0),
                         ([-0.2, -0.2, -0.2], [0.1, 0.2, 0.2], 0.048)):
        m = trimesh.util.concatenate([a, box_mesh(np.array(lo), np.array(hi))])
        assert abs(overlap_volume(m.vertices, m.faces, 256) - want) < 5e-3
    assert overlap_volume(a.vertices, a.faces, 256) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
