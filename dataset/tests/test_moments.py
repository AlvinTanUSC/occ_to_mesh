"""Tests for Legendre tables, triangle quadrature and mesh moments."""

import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataset.legendre import legendre_antiderivative_table, legendre_table
from dataset.moments import box_legendre_moments, legendre_volume_moments, triangle_quadrature


def test_legendre_tables():
    x = np.linspace(-1, 1, 101)
    P = legendre_table(x, 12)
    Q = legendre_antiderivative_table(x, 12)
    for k in range(13):
        ref = np.polynomial.legendre.Legendre.basis(k)
        assert np.allclose(P[:, k], ref(x), atol=1e-12)
        integ = ref.integ(lbnd=-1)
        assert np.allclose(Q[:, k], integ(x), atol=1e-12)


def test_triangle_quadrature_exact():
    for D in (1, 7, 20, 49):
        st, w = triangle_quadrature(D)
        for i in range(D + 1):
            j = D - i
            val = np.sum(w * st[:, 0] ** i * st[:, 1] ** j)
            ref = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            assert abs(val - ref) < 1e-13 * max(1.0, ref) + 1e-16, (D, i, j, val, ref)


def test_box_closed_form_high_order():
    lo, hi = np.array([-0.61, -0.2, 0.05]), np.array([0.33, 0.9, 0.71])
    box = trimesh.creation.box(extents=hi - lo)
    box.apply_translation(0.5 * (lo + hi))
    N = 32
    fast = legendre_volume_moments(box.vertices, box.faces, N)
    ref = box_legendre_moments(lo, hi, N)
    assert np.max(np.abs(fast - ref)) < 1e-12, np.max(np.abs(fast - ref))


def test_volume_and_symmetry_torus():
    """Zeroth moment is the volume; x -> -x symmetry kills odd-m moments."""
    mesh = trimesh.creation.torus(0.5, 0.2)
    N = 6
    lam = legendre_volume_moments(mesh.vertices, mesh.faces, N)
    assert abs(lam[0, 0, 0] - mesh.volume) < 1e-10
    assert np.max(np.abs(lam[1::2])) < 1e-10


def test_torch_moments_match_and_gradcheck():
    """Differentiable torch moments == NumPy moments; autograd gradient == finite differences."""
    try:
        import torch
    except ImportError:
        print("SKIP test_torch_moments_match_and_gradcheck (no torch)")
        return
    from dataset.moments import legendre_volume_moments_torch, volume_moments_torch
    from dataset.occupancy import occupancy_from_moments, occupancy_from_moments_torch

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    mesh.apply_translation([0.1, -0.05, 0.2])
    N = 10
    ref = legendre_volume_moments(mesh.vertices, mesh.faces, N)
    V = torch.tensor(mesh.vertices, dtype=torch.float64, requires_grad=True)
    F = torch.tensor(mesh.faces)
    lam = volume_moments_torch(V, F, N, chunk_points=4096)
    assert np.max(np.abs(lam.detach().numpy() - ref)) < 1e-12
    assert np.max(np.abs(legendre_volume_moments_torch(mesh.vertices, mesh.faces, N, "cpu") - ref)) < 1e-12
    occ = occupancy_from_moments_torch(lam, 8)
    assert np.max(np.abs(occ.detach().numpy() - occupancy_from_moments(ref, 8, clip=False))) < 1e-12

    occ.square().sum().backward()
    g_ckpt = V.grad.clone()
    V.grad = None
    occupancy_from_moments_torch(volume_moments_torch(V, F, N, chunk_points=1 << 30,
                                                      checkpoint=False), 8).square().sum().backward()
    assert torch.allclose(g_ckpt, V.grad, atol=1e-12)

    tet = torch.tensor([[0.1, 0, 0], [0.8, 0.1, -0.2], [0.2, 0.7, 0.1], [0.3, 0.2, 0.9]],
                       dtype=torch.float64, requires_grad=True)
    tf = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert torch.autograd.gradcheck(
        lambda v: occupancy_from_moments_torch(volume_moments_torch(v, tf, 4, chunk_points=64), 4), (tet,))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
