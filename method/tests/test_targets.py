"""Tests for method/targets.py."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (DATA_DEV, DEV_SHAPES, E, H, K, M_CAND, RES, RHO, box_mesh, bowtie_tets,  # noqa: E402
                     canon_tri, csr_to_rings, dev_item, edge_shared_tets, icosphere, load_module,
                     ref_one_rings, rings_to_csr, run_tests, same_cycle, signed_volume, skip,
                     sphere_occupancy, subdivided_cube, torus, tri_set, voxels_crossing_sphere)

T = load_module("method.targets")


def _check_csr(ptr, idx, n):
    ptr, idx = np.asarray(ptr), np.asarray(idx)
    assert ptr.dtype == np.int64, f"ring_ptr dtype {ptr.dtype}, want int64"
    assert idx.dtype == np.int32, f"ring_idx dtype {idx.dtype}, want int32"
    assert ptr.shape == (n + 1,), f"ring_ptr shape {ptr.shape}, want {(n + 1,)}"
    assert ptr[0] == 0 and ptr[-1] == len(idx), "ring_ptr must start at 0 and end at len(ring_idx)"
    assert np.all(np.diff(ptr) >= 0), "ring_ptr not monotone"
    if len(idx):
        assert idx.min() >= 0 and idx.max() < n, "ring_idx out of range"


def _check_ring_order(F, ptr, idx, n, require_all=True):
    """Every consecutive pair (v, r_i, r_{i+1 mod m}) is an outward face of F."""
    faces = tri_set(F)
    rings = csr_to_rings(ptr, idx)
    ref = ref_one_rings(F, n)
    for v, ring in enumerate(rings):
        if require_all:
            assert len(ring) >= 3, f"vertex {v}: empty/short ring on a closed manifold mesh"
        if not ring:
            continue
        assert len(set(ring)) == len(ring), f"vertex {v}: repeated ring entries"
        assert v not in ring, f"vertex {v}: ring contains itself"
        for i in range(len(ring)):
            t = canon_tri((v, ring[i], ring[(i + 1) % len(ring)]))
            assert t in faces, f"vertex {v}: (v, r_{i}, r_{i + 1}) = {t} is not an outward face"
        assert same_cycle(ref[v], ring), f"vertex {v}: ring {ring} != reference {ref[v]} up to rotation"


def _meshes():
    V1, F1 = icosphere(2)
    V2, F2 = torus()
    V3, F3 = box_mesh((1.0, 1.5, 0.7))
    V4, F4, _ = subdivided_cube(3)
    return {"icosphere": (V1, F1), "torus": (V2, F2), "box": (V3, F3), "subdiv_cube": (V4, F4)}


def _ref_active(occ, eps=0.05, binary=False, dilate=1):
    """Literal reading of active_voxels."""
    occ = np.asarray(occ, np.float64)
    is_bin = binary or np.all((occ == 0) | (occ == 1))
    if is_bin:
        b = occ > 0.5
        act = np.zeros(occ.shape, bool)
        for ax in range(3):
            d = np.diff(b.astype(np.int8), axis=ax) != 0
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1)
            sl1[ax] = slice(1, None)
            act[tuple(sl0)] |= d
            act[tuple(sl1)] |= d
    else:
        act = (occ > eps) & (occ < 1 - eps)
        s = occ - 0.5
        for ax in range(3):
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1)
            sl1[ax] = slice(1, None)
            d = (s[tuple(sl0)] * s[tuple(sl1)]) < 0
            act[tuple(sl0)] |= d
            act[tuple(sl1)] |= d
    for _ in range(dilate):
        a2 = act.copy()
        for ax in range(3):
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1)
            sl1[ax] = slice(1, None)
            a2[tuple(sl0)] |= act[tuple(sl1)]
            a2[tuple(sl1)] |= act[tuple(sl0)]
        act = a2
    return act


def _voxel_of(P, res):
    h = 2.0 / res
    return np.clip(np.floor((np.asarray(P, np.float64) + 1) / h), 0, res - 1).astype(np.int64)


def _centre(ijk, res):
    h = 2.0 / res
    return -1 + (np.asarray(ijk, np.float64) + 0.5) * h


def test_one_rings_order_closed_meshes():
    for name, (V, F) in _meshes().items():
        ptr, idx = T.one_rings(F, len(V))
        _check_csr(ptr, idx, len(V))
        try:
            _check_ring_order(F, ptr, idx, len(V))
        except AssertionError as e:
            raise AssertionError(f"{name}: {e}")


def test_one_rings_relabelled_and_shuffled():
    """Vertex relabelling, face shuffling and cyclic rotation of face entries don't matter."""
    rng = np.random.default_rng(1)
    V, F = torus(major_sections=16, minor_sections=9)
    perm = rng.permutation(len(V))
    F2 = perm[F]
    F2 = F2[rng.permutation(len(F2))]
    rot = rng.integers(0, 3, len(F2))
    F2 = np.stack([np.roll(f, r) for f, r in zip(F2, rot)])
    ptr, idx = T.one_rings(F2.astype(np.int32), len(V))
    _check_csr(ptr, idx, len(V))
    _check_ring_order(F2, ptr, idx, len(V))


def test_one_rings_open_mesh_boundary_empty():
    V, F = icosphere(2)
    rm = np.where(V[F].mean(1)[:, 2] > 0.35)[0]
    assert 0 < len(rm) < len(F) // 4
    F_open = np.delete(F, rm, 0)
    ref = ref_one_rings(F_open, len(V))
    ptr, idx = T.one_rings(F_open, len(V))
    _check_csr(ptr, idx, len(V))
    rings = csr_to_rings(ptr, idx)
    used = np.zeros(len(V), bool)
    used[F_open.ravel()] = True
    on_boundary = used & np.array([len(r) == 0 for r in ref])
    assert on_boundary.sum() > 0, "fixture should have boundary vertices"
    for v in range(len(V)):
        if not ref[v]:
            assert rings[v] == [], f"vertex {v} (boundary/unreferenced) should get an empty ring, got {rings[v]}"
        else:
            assert same_cycle(ref[v], rings[v]), f"interior vertex {v}: {rings[v]} != {ref[v]}"


def test_one_rings_nonmanifold_and_unreferenced():
    V, F = bowtie_tets()
    ptr, idx = T.one_rings(F, len(V) + 2)
    _check_csr(ptr, idx, len(V) + 2)
    rings = csr_to_rings(ptr, idx)
    assert rings[0] == [], f"bowtie vertex (two fans) must have an empty ring, got {rings[0]}"
    assert rings[len(V)] == [] and rings[len(V) + 1] == [], "unreferenced vertices must have empty rings"
    ref = ref_one_rings(F, len(V))
    for v in range(1, len(V)):
        assert same_cycle(ref[v], rings[v]), f"vertex {v}: {rings[v]} != {ref[v]}"
    V, F = edge_shared_tets()
    ptr, idx = T.one_rings(F, len(V))
    rings = csr_to_rings(ptr, idx)
    assert rings[0] == [] and rings[1] == [], \
        f"endpoints of an edge with 4 faces must have empty rings, got {rings[0]}, {rings[1]}"


def test_rings_to_faces_roundtrip():
    for name, (V, F) in _meshes().items():
        ptr, idx = T.one_rings(F, len(V))
        Fr = np.asarray(T.rings_to_faces(ptr, idx))
        assert Fr.dtype == np.int64, f"{name}: dtype {Fr.dtype}, want int64"
        assert Fr.ndim == 2 and Fr.shape[1] == 3
        assert len(Fr) == len(F), f"{name}: {len(Fr)} faces, want {len(F)} (deduplicated)"
        assert tri_set(Fr) == tri_set(F), f"{name}: oriented triangle sets differ"


def test_rings_to_faces_dedup_and_orientation():
    """Hand-made rings: duplicates (cyclic rotations) merge, opposite orientations do not."""
    rings = [[1, 2, 3], [2, 0, 3], [], []]
    Fr = np.asarray(T.rings_to_faces(*rings_to_csr(rings)))
    assert tri_set(Fr) == {(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)}, tri_set(Fr)
    assert len(Fr) == 4, f"expected 4 deduplicated faces, got {len(Fr)}"
    rings = [[1, 2, 3], [2, 0, 3], [1, 0, 3], []]
    Fr = np.asarray(T.rings_to_faces(*rings_to_csr(rings)))
    want = {(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2), (0, 2, 1), (0, 3, 2), (1, 2, 3)}
    assert tri_set(Fr) == want and len(Fr) == 7, f"got {sorted(tri_set(Fr))} ({len(Fr)} rows)"
    Fr = np.asarray(T.rings_to_faces(*rings_to_csr([[], [], []])))
    assert Fr.reshape(-1, 3).shape[0] == 0, "no rings -> no faces"


def test_feature_flags_subdivided_cube():
    V, F, cls = subdivided_cube(4)
    fl = np.asarray(T.feature_flags(V, F))
    assert fl.dtype == np.int8 and fl.shape == (len(V),), f"{fl.dtype} {fl.shape}"
    assert (fl == 2).sum() == 8, f"{(fl == 2).sum()} corners, want 8"
    bad = np.where(fl != cls)[0]
    assert len(bad) == 0, f"{len(bad)} vertices misclassified, e.g. v{bad[0]} got {fl[bad[0]]} want {cls[bad[0]]}"


def test_feature_flags_box_12_triangles():
    """Plain 12-triangle box: diagonals have dihedral 0, every vertex has 3 feature edges."""
    V, F = box_mesh((1.0, 2.0, 0.5))
    fl = np.asarray(T.feature_flags(V, F))
    assert np.all(fl == 2), fl


def _bent_crease(beta_deg, slope=1.2, n_wedge=24, n_rest=18):
    """Closed fan mesh around vertex 0 (origin)."""
    beta = np.radians(beta_deg)
    s = slope * beta / np.pi
    th = np.concatenate([np.linspace(0, beta, n_wedge + 1)[:-1],
                         np.linspace(beta, 2 * np.pi, n_rest + 1)[:-1]])
    z = np.where(th < beta - 1e-12, s * np.sin(np.pi * th / beta), 0.0)
    ring = np.stack([np.cos(th), np.sin(th), z], 1)
    V = np.vstack([[0, 0, 0], ring, [0, 0, -1.0]])
    m, q = len(ring), len(ring) + 1
    F = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)] + [(q, 1 + (i + 1) % m, 1 + i) for i in range(m)]
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    dih = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[:m], np.roll(fn[:m], 1, 0)), -1, 1)))
    feat = np.where(dih > 30)[0]
    assert sorted(feat.tolist()) == [0, n_wedge], (beta_deg, feat, dih.round(1))
    assert np.all(dih[[0, n_wedge]] > 35) and np.all(np.delete(dih, [0, n_wedge]) < 25)
    return V, F


def test_feature_flags_thresholds():
    V, F, cls = subdivided_cube(4)
    fl = np.asarray(T.feature_flags(V, F, feature_deg=95.0))
    assert np.all(fl == 0), "with feature_deg=95 the 90-degree cube edges are not feature edges"
    fl = np.asarray(T.feature_flags(V, F, corner_deg=179.0))
    assert np.array_equal(fl, cls), "straight crease (180 deg) is not a corner for corner_deg=179"
    for beta, cdeg, want in [(90, 150.0, 2), (90, 60.0, 1), (140, 150.0, 2), (160, 150.0, 1),
                             (160, 170.0, 2), (180, 150.0, 1)]:
        V, F = _bent_crease(beta)
        fl = np.asarray(T.feature_flags(V, F, corner_deg=cdeg))
        assert fl[0] == want, f"2 feature edges at {beta} deg, corner_deg={cdeg}: flag {fl[0]}, want {want}"


def test_feature_flags_smooth_surfaces():
    V, F = icosphere(3)
    fl = np.asarray(T.feature_flags(V, F))
    assert np.all(fl == 0), f"icosphere: {(fl != 0).sum()} non-smooth vertices"
    V, F = torus(major_sections=64, minor_sections=32)
    fl = np.asarray(T.feature_flags(V, F))
    assert np.all(fl == 0), f"torus: {(fl != 0).sum()} non-smooth vertices"


def test_vertex_normals():
    V, F = icosphere(3)
    N = np.asarray(T.vertex_normals(V, F))
    assert N.shape == V.shape and N.dtype == np.float64, f"{N.shape} {N.dtype}"
    assert np.allclose(np.linalg.norm(N, axis=1), 1, atol=1e-9), "not unit"
    radial = V / np.linalg.norm(V, axis=1, keepdims=True)
    assert np.min(np.einsum("ij,ij->i", N, radial)) > 0.995, "sphere normals not radial/outward"
    V, F = box_mesh((1.0, 2.0, 3.0))
    N = np.asarray(T.vertex_normals(V, F))
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ref = np.zeros_like(V)
    for c in range(3):
        np.add.at(ref, F[:, c], cr)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    assert np.allclose(N, ref, atol=1e-6), f"not area-weighted: max err {np.abs(N - ref).max():.3g}"
    V, F, cls = subdivided_cube(4)
    N = np.asarray(T.vertex_normals(V, F))
    face_int = cls == 0
    expect = np.sign(V[face_int]) * (np.abs(np.abs(V[face_int]) - 0.5) < 1e-9)
    assert np.allclose(N[face_int], expect, atol=1e-9), "cube face-interior normals"


_VKEYS = ("ok", "watertight", "winding_consistent", "manifold", "hausdorff", "hausdorff_rel",
          "normal_consistency", "reason")


def _validate(V0, F0, V, F, h=H, **kw):
    r = T.validate_remesh(V0, F0, V, F, h, **kw)
    missing = [k for k in _VKEYS if k not in r]
    assert not missing, f"validate_remesh missing keys {missing}"
    return r


def test_validate_remesh_accepts_clean():
    V0, F0 = box_mesh((1.0, 1.0, 1.0))
    V, F, _ = subdivided_cube(6, half=0.5)
    r = _validate(V0, F0, V, F, n_samples=5000)
    assert r["ok"] is True or r["ok"] == True, f"clean remesh rejected: {r['reason']!r}"  # noqa: E712
    assert r["watertight"] and r["winding_consistent"] and r["manifold"]
    assert r["hausdorff"] < 1e-3 * H, r["hausdorff"]
    assert abs(r["hausdorff_rel"] - r["hausdorff"] / H) < 1e-9
    assert r["normal_consistency"] > 0.999, r["normal_consistency"]
    assert r["reason"] == "", r["reason"]
    V0, F0 = icosphere(5)
    V, F = icosphere(4)
    r = _validate(V0, F0, V, F, n_samples=20000)
    assert r["ok"], f"icosphere remesh rejected: {r['reason']!r}"
    assert 0 < r["hausdorff_rel"] < 0.1, r["hausdorff_rel"]


def test_validate_remesh_rejects_open():
    V, F, _ = subdivided_cube(4)
    r = _validate(V, F, V, F[1:], n_samples=3000)
    assert not r["ok"] and not r["watertight"], r
    assert isinstance(r["reason"], str) and r["reason"], "reason must be non-empty when rejected"


def test_validate_remesh_rejects_inconsistent_winding():
    V, F, _ = subdivided_cube(4)
    F2 = F.copy()
    F2[5] = F2[5][::-1]
    r = _validate(V, F, V, F2, n_samples=3000)
    assert not r["ok"] and not r["winding_consistent"], r
    assert r["reason"]


def test_validate_remesh_shift_hausdorff():
    V, F, _ = subdivided_cube(4)
    d = 0.5 * H
    r = _validate(V, F, V + [d, 0, 0], F, n_samples=20000)
    assert not r["ok"], "a mesh shifted by 0.5 h must be rejected"
    assert 0.85 * d <= r["hausdorff"] <= 1.05 * d, f"hausdorff {r['hausdorff']:.4g}, want ~{d:.4g} (absolute)"
    assert 0.42 <= r["hausdorff_rel"] <= 0.53, r["hausdorff_rel"]
    assert r["reason"]
    r = _validate(V, F, V + [0.02 * H, 0, 0], F, n_samples=20000)
    assert r["ok"], f"a 0.02 h shift is within tolerance: {r['reason']!r}"


def test_validate_remesh_deterministic():
    V0, F0 = icosphere(4)
    V, F = icosphere(3)
    r1 = _validate(V0, F0, V, F, h=0.1, n_samples=4000, seed=3)
    r2 = _validate(V0, F0, V, F, h=0.1, n_samples=4000, seed=3)
    assert r1["hausdorff"] == r2["hausdorff"] and r1["normal_consistency"] == r2["normal_consistency"]


def _active(occ, **kw):
    a = np.asarray(T.active_voxels(occ, **kw))
    assert a.dtype == np.bool_ and a.shape == occ.shape, f"{a.dtype} {a.shape}"
    return a


def test_active_voxels_single_soft_voxel_dilation():
    occ = np.zeros((16, 16, 16), np.float32)
    occ[7, 8, 9] = 0.3
    a = _active(occ, dilate=0)
    assert a.sum() == 1 and a[7, 8, 9], f"dilate=0: {a.sum()} active"
    a = _active(occ, dilate=1)
    assert a.sum() == 7, f"dilate=1 should give the 6-connected cross (7 voxels), got {a.sum()}"
    assert a[6, 8, 9] and a[8, 8, 9] and a[7, 7, 9] and a[7, 9, 9] and a[7, 8, 8] and a[7, 8, 10]
    assert not a[6, 7, 9], "dilation must be 6-connected, not 26-connected"
    a = _active(occ, dilate=2)
    assert a.sum() == 25, f"dilate=2 -> L1 ball of radius 2 (25 voxels), got {a.sum()}"
    occ = np.zeros((8, 8, 8), np.float32)
    occ[0, 0, 0] = 0.3
    a = _active(occ, dilate=1)
    assert a.sum() == 4 and not a[7, 0, 0], f"no wrap-around at the grid border, got {a.sum()}"


def test_active_voxels_eps_band():
    occ = np.zeros((10, 10, 10), np.float32)
    occ[2, 2, 2] = 0.04
    occ[5, 5, 5] = 0.06
    occ[7, 7, 7] = -0.08
    a = _active(occ, eps=0.05, dilate=0)
    assert a[5, 5, 5] and not a[2, 2, 2] and not a[7, 7, 7] and a.sum() == 1, np.argwhere(a)
    a = _active(occ, eps=0.02, dilate=0)
    assert a[2, 2, 2] and a[5, 5, 5] and a.sum() == 2
    occ = np.ones((10, 10, 10), np.float32) * 1.1
    occ[4, 4, 4] = 0.97
    assert _active(occ, dilate=1).sum() == 0, "values outside (eps, 1-eps) with no 0.5 crossing are inactive"


def test_active_voxels_sign_change_soft():
    occ = np.full((12, 12, 12), 0.03, np.float32)
    occ[:6] = 0.97
    a = _active(occ, dilate=0)
    assert a[5].all() and a[6].all() and a.sum() == 2 * 144, \
        f"both voxels of each sign-change pair must be active (got {a.sum()}, want 288)"
    a = _active(occ, dilate=1)
    assert a[4:8].all() and a.sum() == 4 * 144, a.sum()


def test_active_voxels_binary():
    occ = np.zeros((12, 12, 12), np.float32)
    occ[:6] = 1.0
    for kw in ({"binary": True}, {"binary": False}):
        a = _active(occ, dilate=0, **kw)
        assert a[5].all() and a[6].all() and a.sum() == 288, (kw, a.sum())
        a = _active(occ, dilate=1, **kw)
        assert a[4:8].all() and a.sum() == 4 * 144, (kw, a.sum())
    occ = np.zeros((12, 12, 12), np.float32)
    occ[3:5, 3:5, 3:5] = 1.0
    a = _active(occ, dilate=0, binary=True)
    assert np.array_equal(a, _ref_active(occ, binary=True, dilate=0))
    occ = np.zeros((12, 12, 12), np.float32)
    occ[5, 5, 5] = 0.3
    a = _active(occ, dilate=1, binary=True)
    assert a.sum() == 0, f"binary=True must not use the soft band, got {a.sum()} active"


def test_active_voxels_sphere():
    occ = sphere_occupancy(32, ss=5)
    assert not np.any(occ == 0.5)
    rng = np.random.default_rng(0)
    occ_r = (occ + 0.015 * rng.standard_normal(occ.shape)).astype(np.float32)
    cross = voxels_crossing_sphere(32)
    for o in (occ, occ_r):
        a = _active(o, eps=0.05, dilate=1)
        miss = cross & ~a
        assert miss.sum() == 0, f"{miss.sum()} voxels crossed by the true surface are not active"
        ref = _ref_active(o, eps=0.05, dilate=1)
        assert np.array_equal(a, ref), f"differs from the reference active-band rule in {np.sum(a != ref)} voxels"
        assert a.sum() < 0.25 * a.size
    a0 = _active(occ, dilate=0)
    a1 = _active(occ, dilate=1)
    assert np.all(a1 >= a0) and a1.sum() > a0.sum()


def _check_slot_dict(st, V, active, res, k):
    for key in ("active_idx", "slot_vid", "n_overflow", "n_uncovered"):
        assert key in st, f"missing key {key}"
    ai, sv = np.asarray(st["active_idx"]), np.asarray(st["slot_vid"])
    assert ai.dtype == np.int16 and sv.dtype == np.int32, f"{ai.dtype} {sv.dtype}"
    A = int(active.sum())
    assert ai.shape == (A, 3) and sv.shape == (A, k), f"{ai.shape} {sv.shape}"
    assert np.array_equal(ai, np.argwhere(active)), "active_idx must be lexicographic (i, j, k) order"
    vids = sv[sv >= 0]
    assert len(np.unique(vids)) == len(vids), "a vertex appears in two slots"
    assert np.all(vids < len(V))
    assert np.all((sv >= 0) | (sv == -1))
    h = 2.0 / res
    rows, cols = np.nonzero(sv >= 0)
    vox = _voxel_of(V[sv[rows, cols]], res)
    assert np.array_equal(vox, ai[rows].astype(np.int64)), "a slot vertex is not inside its voxel"
    off = (V[sv[rows, cols]] - _centre(ai[rows], res)) / h
    assert np.all(np.abs(off) <= 0.5 + 1e-6), f"offsets out of [-0.5, 0.5]: max {np.abs(off).max()}"
    n_slot = len(vids)
    assert n_slot + int(st["n_overflow"]) + int(st["n_uncovered"]) == len(V), \
        f"slots {n_slot} + overflow {st['n_overflow']} + uncovered {st['n_uncovered']} != {len(V)}"
    return ai, sv


def test_slot_targets_basic_and_uncovered():
    res, k = 16, 4
    rng = np.random.default_rng(0)
    V = rng.uniform(-0.9, 0.9, (300, 3))
    vox = _voxel_of(V, res)
    active = np.zeros((res,) * 3, bool)
    active[tuple(vox[:250].T)] = True
    unc = ~active[tuple(vox.T)]
    st = T.slot_targets(V, active, res, k)
    ai, sv = _check_slot_dict(st, V, active, res, k)
    assert int(st["n_uncovered"]) == int(unc.sum()), (st["n_uncovered"], unc.sum())
    assert not np.isin(np.where(unc)[0], sv).any(), "uncovered vertices must not be in slots"
    counts = np.zeros((res,) * 3, int)
    np.add.at(counts, tuple(vox.T), 1)
    exp_over = int(np.maximum(counts[active] - k, 0).sum())
    assert int(st["n_overflow"]) == exp_over, (st["n_overflow"], exp_over)
    for v in np.where(~unc)[0]:
        if counts[tuple(vox[v])] <= k:
            assert v in sv, f"vertex {v} missing from slots"


def test_slot_targets_overflow_keeps_closest():
    res, k = 64, 4
    h = 2.0 / res
    ijk = np.array([10, 20, 30])
    c = _centre(ijk, res)
    rng = np.random.default_rng(2)
    dirs = rng.choice([-1.0, 1.0], size=(6, 3))
    dist = np.array([0.45, 0.05, 0.3, 0.1, 0.4, 0.2])
    V = c + dirs * dist[:, None] * h
    V = np.vstack([V, _centre([11, 20, 30], res) + 0.1 * h, _centre([40, 40, 40], res)])
    active = np.zeros((res,) * 3, bool)
    active[10, 20, 30] = active[11, 20, 30] = True
    st = T.slot_targets(V, active, res, k)
    ai, sv = _check_slot_dict(st, V, active, res, k)
    row = sv[np.where((ai == ijk).all(1))[0][0]]
    eu = np.linalg.norm(V[:6] - c, axis=1)
    keep = set(np.argsort(eu)[:4].tolist())
    assert set(row.tolist()) == keep, f"kept {sorted(row.tolist())}, want the 4 closest {sorted(keep)}"
    assert int(st["n_overflow"]) == 2 and int(st["n_uncovered"]) == 1
    row2 = sv[np.where((ai == [11, 20, 30]).all(1))[0][0]]
    assert sorted(row2.tolist()) == [-1, -1, -1, 6]


def test_slot_targets_voxel_boundaries():
    """voxel_of uses floor and clips to [0, res-1]."""
    res, k = 64, 4
    h = 2.0 / res
    V = np.array([[-1 + 10 * h, -1 + 5.5 * h, -1 + 7.5 * h],
                  [1.0, 0.0, 0.0],
                  [-1.0, -1.0, -1.0]])
    active = np.ones((res,) * 3, bool)
    st = T.slot_targets(V, active, res, k)
    ai, sv = _check_slot_dict(st, V, active, res, k)
    rows = {int(sv[r, c]): tuple(int(x) for x in ai[r]) for r, c in zip(*np.nonzero(sv >= 0))}
    assert rows[0] == (10, 5, 7), rows[0]
    assert rows[1] == (63, 32, 32), rows[1]
    assert rows[2] == (0, 0, 0), rows[2]


def test_slot_targets_sphere_consistency():
    res, k = 64, 4
    from _common import fibonacci_sphere
    V, _ = fibonacci_sphere(20000, radius=0.6)
    occ = sphere_occupancy(res, center=(0, 0, 0), radius=0.6, ss=4)
    active = _ref_active(occ, dilate=1)
    st = T.slot_targets(V, active, res, k)
    _check_slot_dict(st, V, active, res, k)
    assert int(st["n_uncovered"]) == 0, st["n_uncovered"]


def test_remesh_feature_preserving_cube():
    V0, F0 = box_mesh((0.8, 0.8, 0.8))
    L = 0.08
    V, F = T.remesh_feature_preserving(V0, F0, L)
    V, F = np.asarray(V), np.asarray(F)
    assert V.dtype == np.float64 and F.dtype == np.int64, f"{V.dtype} {F.dtype}"
    assert len(F) > 200, f"only {len(F)} faces at target_len {L}"
    from _common import is_watertight_oriented
    assert is_watertight_oriented(F), "remesh not closed/manifold/consistently oriented"
    assert signed_volume(V, F) > 0, "not outward oriented"
    assert abs(signed_volume(V, F) - 0.512) < 0.005, signed_volume(V, F)
    corners = np.array([[x, y, z] for x in (-.4, .4) for y in (-.4, .4) for z in (-.4, .4)])
    dmin = np.min(np.linalg.norm(corners[:, None] - V[None], axis=2), axis=1)
    assert dmin.max() < 1e-4, f"cube corners moved by up to {dmin.max():.3g}"
    surf = np.min(0.4 - np.abs(V), axis=1)
    assert np.abs(surf).max() < 0.05 * L + 1e-6, f"vertex off the cube surface by {np.abs(surf).max():.3g}"
    el = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).ravel()
    assert 0.7 * L < np.median(el) < 1.4 * L, f"median edge {np.median(el):.4g} vs target {L}"
    fl = np.asarray(T.feature_flags(V, F))
    assert (fl == 2).sum() == 8, f"{(fl == 2).sum()} corners after remeshing"


def test_remesh_sphere_edge_length():
    V0, F0 = icosphere(4, radius=0.5)
    L = 1.0 / 32
    V, F = T.remesh_feature_preserving(V0, F0, L)
    V, F = np.asarray(V), np.asarray(F)
    from _common import is_watertight_oriented
    assert is_watertight_oriented(F) and signed_volume(V, F) > 0
    r = np.linalg.norm(V, axis=1)
    assert np.abs(r - 0.5).max() < 0.01, f"radius deviation {np.abs(r - 0.5).max():.3g}"
    el = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).ravel()
    assert 0.75 * L < np.median(el) < 1.3 * L, f"median edge {np.median(el):.4g} vs target {L}"


_ARR = {"V": np.float32, "F": np.int32, "normals": np.float32, "flags": np.int8,
        "ring_ptr": np.int64, "ring_idx": np.int32, "active_idx": np.int16, "slot_vid": np.int32}
_REC = ("n_vertices", "n_faces", "n_active", "n_overflow", "n_uncovered", "max_per_voxel", "ring_coverage")
_BUILD_CACHE = {}


def _build(sid):
    if sid not in _BUILD_CACHE:
        item = dev_item(sid)
        _BUILD_CACHE[sid] = (item, T.build_targets(item, res=RES, e_over_h=1.0, k=K, eps=0.05))
    return _BUILD_CACHE[sid]


def _ok_build():
    for sid in DEV_SHAPES:
        item, (arrays, rec) = _build(sid)
        if arrays is not None:
            return sid, item, arrays, rec
    skip("no dev shape passed validation (see test_build_targets_record)")


def test_build_targets_record():
    """Every build returns a record; rejected shapes have arrays None, ok False and a reason."""
    n_ok = 0
    for sid in DEV_SHAPES[:2]:
        item, (arrays, rec) = _build(sid)
        for k in _VKEYS:
            assert k in rec, f"{sid}: record missing {k}"
        if arrays is None:
            assert rec["ok"] is False or rec["ok"] == False, f"{sid}: arrays None but ok={rec['ok']}"  # noqa: E712
            assert rec["reason"], f"{sid}: rejected without reason"
        else:
            n_ok += 1
            assert rec["ok"], f"{sid}: arrays returned but ok False"
            for k in _REC:
                assert k in rec, f"{sid}: record missing {k}"
            assert rec["hausdorff_rel"] < 0.1 and rec["normal_consistency"] > 0.99
    assert n_ok >= 1, "none of the first two dev shapes passed validation"


def test_build_targets_arrays():
    sid, item, A, rec = _ok_build()
    for k, dt in _ARR.items():
        assert k in A, f"missing array {k}"
        assert np.asarray(A[k]).dtype == dt, f"{k}: dtype {np.asarray(A[k]).dtype}, want {np.dtype(dt)}"
    V, F = np.asarray(A["V"], np.float64), np.asarray(A["F"], np.int64)
    n = len(V)
    assert A["normals"].shape == (n, 3) and A["flags"].shape == (n,)
    assert rec["n_vertices"] == n and rec["n_faces"] == len(F)
    assert F.min() >= 0 and F.max() < n
    from _common import is_watertight_oriented
    assert is_watertight_oriented(F), "target mesh not watertight/consistently oriented"
    assert signed_volume(V, F) > 0
    assert np.abs(V).max() <= 1.0
    assert np.allclose(np.linalg.norm(A["normals"], axis=1), 1, atol=1e-4)
    assert set(np.unique(A["flags"]).tolist()) <= {0, 1, 2}
    _check_csr(A["ring_ptr"], A["ring_idx"], n)
    _check_ring_order(F, A["ring_ptr"], A["ring_idx"], n, require_all=True)
    Fr = np.asarray(T.rings_to_faces(A["ring_ptr"], A["ring_idx"]))
    assert tri_set(Fr) == tri_set(F)
    el = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).ravel()
    assert 0.6 * E < np.median(el) < 1.4 * E, f"median edge {np.median(el) / E:.2f} e"
    assert np.array_equal(A["flags"], np.asarray(T.feature_flags(V, F)))
    nn = np.asarray(T.vertex_normals(V, F))
    assert np.min(np.einsum("ij,ij->i", nn, A["normals"])) > 0.999


def test_build_targets_slots_and_coverage():
    sid, item, A, rec = _ok_build()
    V = np.asarray(A["V"], np.float64)
    active = _ref_active(item["occupancy"], eps=0.05, dilate=1)
    st = {"active_idx": A["active_idx"], "slot_vid": A["slot_vid"],
          "n_overflow": rec["n_overflow"], "n_uncovered": rec["n_uncovered"]}
    _check_slot_dict(st, V, active, RES, K)
    assert rec["n_active"] == len(A["active_idx"])
    vox = _voxel_of(V, RES)
    assert rec["n_uncovered"] == int((~active[tuple(vox.T)]).sum())
    assert rec["n_uncovered"] <= 0.02 * len(V), f"{rec['n_uncovered']} uncovered of {len(V)}"
    _, cnt = np.unique(vox, axis=0, return_counts=True)
    assert rec["max_per_voxel"] == int(cnt.max()), (rec["max_per_voxel"], int(cnt.max()))
    from scipy.spatial import cKDTree
    d, nn = cKDTree(V).query(V, k=M_CAND + 1)
    rings = csr_to_rings(A["ring_ptr"], A["ring_idx"])
    tot = hit = 0
    for v, ring in enumerate(rings):
        s = set(nn[v, 1:].tolist())
        for r in ring:
            tot += 1
            hit += (r in s) and np.linalg.norm(V[r] - V[v]) <= RHO
    cov = hit / tot
    assert abs(rec["ring_coverage"] - cov) < 2e-3, f"ring_coverage {rec['ring_coverage']:.4f} vs {cov:.4f}"
    assert cov > 0.95, cov


def test_target_dataset_if_built():
    if not hasattr(T, "TargetDataset"):
        raise AssertionError("method.targets.TargetDataset missing")
    root = os.path.join(DATA_DEV, "targets_R64_e1.0")
    if not os.path.isdir(root):
        skip(f"targets not built ({root})")
    ds = T.TargetDataset(DATA_DEV, "dev", res=64, e_over_h=1.0)
    assert 0 < len(ds) <= 29
    it = ds[0]
    for k in list(_ARR) + ["occupancy", "vertices", "faces"]:
        assert k in it, f"TargetDataset item missing {k}"


def test_collapse_vertices_manifold():
    """Random half-edge collapses keep the mesh closed, manifold and oriented."""
    from _common import (icosphere, is_watertight_oriented, ref_one_rings, signed_volume, subdivided_cube,
                         to_np, torus)
    for name, (V, F) in {"icosphere": icosphere(3), "torus": torus(),
                         "subdiv_cube": subdivided_cube(4)[:2]}.items():
        for frac in (0.05, 0.2):
            V2, F2, km = (to_np(x) for x in T.collapse_vertices(V, F, frac, seed=1))
            V3, F3, _ = (to_np(x) for x in T.collapse_vertices(V, F, frac, seed=1))
            assert np.array_equal(F2, F3) and np.array_equal(V2, V3), f"{name}: not deterministic"
            n_rm = len(V) - len(V2)
            assert n_rm >= 0.8 * round(frac * len(V)), f"{name} {frac}: only {n_rm} collapses"
            assert is_watertight_oriented(F2), f"{name} {frac}: not closed/manifold/oriented"
            assert signed_volume(V2, F2) > 0
            rings = ref_one_rings(F2, len(V2))
            assert all(len(r) >= 3 for r in rings), f"{name}: a vertex lost its ring"
            assert km.shape == (len(V),) and km.min() >= 0 and km.max() < len(V2)
            hit = np.linalg.norm(V2[km] - V, axis=1) < 1e-12
            assert hit.sum() == len(V2), "each output vertex is exactly one surviving input vertex"


if __name__ == "__main__":
    run_tests(globals(), T)
