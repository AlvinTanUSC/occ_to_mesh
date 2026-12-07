"""Shared fixtures, reference implementations and the test runner for method/tests."""

import gc
import importlib
import os
import sys
import time
import traceback

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(TESTS_DIR))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# METHOD_MOCK_PATH=<dir with a mock `method` package> runs the tests against that mock.
if os.environ.get("METHOD_MOCK_PATH"):
    sys.path.insert(0, os.environ["METHOD_MOCK_PATH"])
DATA_DEV = os.path.join(ROOT, "data", "processed", "abc_dev")

RES = 64
H = 2.0 / RES
E = H
K = 4
M_CAND = 24
RHO = 2.5 * E
L_MAX = 12


class Skip(Exception):
    pass


def skip(reason):
    raise Skip(reason)


class ImportFailure:
    def __init__(self, name, exc):
        self.name, self.exc = name, exc

    def __bool__(self):
        return False


def load_module(name):
    """Import `name`; on failure return an ImportFailure (falsy) instead of raising."""
    try:
        return importlib.import_module(name)
    except BaseException as exc:  # noqa: BLE001 - report anything, incl. SyntaxError
        return ImportFailure(name, exc)


def _short(exc, limit=300):
    msg = f"{type(exc).__name__}: {exc}"
    msg = " ".join(msg.split())
    if len(msg) > limit:
        msg = msg[:limit] + "..."
    if not isinstance(exc, AssertionError):
        tb = traceback.extract_tb(exc.__traceback__)
        if tb:
            fr = tb[-1]
            msg += f" [at {os.path.basename(fr.filename)}:{fr.lineno}]"
    return msg


def run_tests(glob, module=None):
    """Run every test_* function in `glob` (in definition order) and exit."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if isinstance(module, ImportFailure):
        print(f"ERROR import {module.name}: {_short(module.exc)}")
        print("SUMMARY passed=0 failed=0 skipped=0 errors=1")
        sys.stdout.flush()
        sys.exit(2)
    tests = [(n, f) for n, f in glob.items() if n.startswith("test_") and callable(f)]
    if args:
        tests = [(n, f) for n, f in tests if n in args]
    n_pass = n_fail = n_skip = 0
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")
            n_pass += 1
        except Skip as s:
            print(f"SKIP {name}: {s}")
            n_skip += 1
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f"FAIL {name}: {_short(exc)}")
            if os.environ.get("TEST_VERBOSE"):
                traceback.print_exc()
            n_fail += 1
        sys.stdout.flush()
        gc.collect()
    print(f"SUMMARY passed={n_pass} failed={n_fail} skipped={n_skip} errors=0")
    sys.stdout.flush()
    sys.exit(1 if n_fail else 0)


def to_np(x):
    """Torch tensor / numpy / scalar -> numpy array."""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def to_float(x):
    return float(to_np(x).reshape(()))


def icosphere(subdivisions=2, radius=0.5, center=(0.0, 0.0, 0.0)):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, np.float64) + np.asarray(center), np.asarray(m.faces, np.int64)


def torus(major=0.5, minor=0.2, major_sections=24, minor_sections=12):
    import trimesh
    m = trimesh.creation.torus(major, minor, major_sections=major_sections,
                               minor_sections=minor_sections)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    return V, F


def box_mesh(extents=(1.0, 1.0, 1.0)):
    import trimesh
    m = trimesh.creation.box(extents=extents)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    return V, F


def subdivided_cube(n=4, half=0.5):
    """Closed, outward-oriented cube [-half, half]^3 with an n x n grid per face."""
    verts, keymap, faces = [], {}, []

    def vid(p):
        key = tuple(np.round(p / half * n).astype(int))
        if key not in keymap:
            keymap[key] = len(verts)
            verts.append(p)
        return keymap[key]

    t = np.linspace(-half, half, n + 1)
    for a in range(3):
        u, v = (a + 1) % 3, (a + 2) % 3
        for s in (1.0, -1.0):
            ids = np.empty((n + 1, n + 1), np.int64)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[a], p[u], p[v] = s * half, t[i], t[j]
                    ids[i, j] = vid(p)
            for i in range(n):
                for j in range(n):
                    a00, a10, a11, a01 = ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]
                    tri = [(a00, a10, a11), (a00, a11, a01)]
                    if s < 0:
                        tri = [(x, z, y) for (x, y, z) in tri]
                    faces.extend(tri)
    V = np.array(verts, np.float64)
    F = np.array(faces, np.int64)
    n_on = (np.abs(np.abs(V) - half) < 1e-9).sum(1)
    cls = np.where(n_on == 3, 2, np.where(n_on == 2, 1, 0)).astype(np.int8)
    assert signed_volume(V, F) > 0
    return V, F, cls


def tet_faces(ids, V):
    """Outward-oriented faces of the tetrahedron with vertex ids `ids` (4,)."""
    ids = list(ids)
    c = V[ids].mean(0)
    out = []
    for skipi in range(4):
        tri = [ids[j] for j in range(4) if j != skipi]
        n = np.cross(V[tri[1]] - V[tri[0]], V[tri[2]] - V[tri[0]])
        if np.dot(n, V[tri[0]] - c) < 0:
            tri = [tri[0], tri[2], tri[1]]
        out.append(tri)
    return out


def bowtie_tets():
    """Two closed tetrahedra sharing vertex 0 only (vertex 0 is non-manifold: two fans)."""
    V = np.array([[0, 0, 0],
                  [1, 0, 0.2], [0.8, 1, 0.1], [0.9, 0.3, 1],
                  [-1, 0, 0.2], [-0.8, -1, 0.1], [-0.9, -0.3, 1]], np.float64)
    F = np.array(tet_faces([0, 1, 2, 3], V) + tet_faces([0, 4, 5, 6], V), np.int64)
    return V, F


def edge_shared_tets():
    """Two closed tetrahedra sharing the edge (0, 1): vertices 0 and 1 are non-manifold."""
    V = np.array([[0, 0, 0], [0, 0, 1],
                  [1, 0, 0.5], [0.5, 1, 0.5],
                  [-1, 0, 0.5], [-0.5, -1, 0.5]], np.float64)
    F = np.array(tet_faces([0, 1, 2, 3], V) + tet_faces([0, 1, 4, 5], V), np.int64)
    return V, F


def grid_patch(n=6, size=1.0):
    """Open planar n x n grid in z = 0, faces oriented +z (one boundary loop of length 4n)."""
    t = np.linspace(-size / 2, size / 2, n + 1)
    X, Y = np.meshgrid(t, t, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    F = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            F += [(a, b, c), (a, c, d)]
    return V, np.array(F, np.int64)


def signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def canon_tri(t):
    """Canonical rotation of an oriented triangle: smallest id first."""
    a, b, c = (int(x) for x in t)
    if a <= b and a <= c:
        return (a, b, c)
    if b <= a and b <= c:
        return (b, c, a)
    return (c, a, b)


def tri_set(F):
    return {canon_tri(t) for t in np.asarray(F).reshape(-1, 3)}


def ref_one_rings(F, n_vertices):
    """Reference one-rings (list of lists)."""
    nxt = [dict() for _ in range(n_vertices)]
    bad = np.zeros(n_vertices, bool)
    for f in np.asarray(F):
        for r in range(3):
            v, a, b = int(f[r]), int(f[(r + 1) % 3]), int(f[(r + 2) % 3])
            if a in nxt[v]:
                bad[v] = True
            nxt[v][a] = b
    rings = []
    for v in range(n_vertices):
        d = nxt[v]
        if bad[v] or len(d) < 3:
            rings.append([])
            continue
        start = next(iter(d))
        ring, cur, ok = [start], d[start], True
        while cur != start:
            if cur not in d or len(ring) > len(d):
                ok = False
                break
            ring.append(cur)
            cur = d[cur]
        if not ok or len(ring) != len(d) or len(set(d.values())) != len(d):
            rings.append([])
        else:
            rings.append(ring)
    return rings


def rings_to_csr(rings):
    ptr = np.zeros(len(rings) + 1, np.int64)
    ptr[1:] = np.cumsum([len(r) for r in rings])
    idx = np.array([x for r in rings for x in r], np.int32)
    return ptr, idx


def csr_to_rings(ptr, idx):
    ptr, idx = np.asarray(ptr), np.asarray(idx)
    return [list(map(int, idx[ptr[v]:ptr[v + 1]])) for v in range(len(ptr) - 1)]


def same_cycle(a, b):
    """True if b is a cyclic rotation of a (same direction)."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        return False
    if not a:
        return True
    if a[0] not in b:
        return False
    s = b.index(a[0])
    return b[s:] + b[:s] == a


def directed_edges(F):
    F = np.asarray(F, np.int64).reshape(-1, 3)
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)


def mesh_violations(F, n_vertices=None):
    """Return a list of human-readable violations of the output guarantees."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    out = []
    if len(F) == 0:
        return out
    if n_vertices is not None and (F.min() < 0 or F.max() >= n_vertices):
        out.append("face index out of range")
    deg = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    if deg.any():
        out.append(f"{int(deg.sum())} degenerate faces")
    de = directed_edges(F)
    u, cnt = np.unique(de, axis=0, return_counts=True)
    if (cnt > 1).any():
        out.append(f"{int((cnt > 1).sum())} duplicated directed edges")
    ue = np.sort(de, axis=1)
    u, cnt = np.unique(ue, axis=0, return_counts=True)
    if (cnt > 2).any():
        out.append(f"{int((cnt > 2).sum())} non-manifold undirected edges")
    links = {}
    for f in F:
        if len(set(f.tolist())) < 3:
            continue
        for r in range(3):
            v, a, b = int(f[r]), int(f[(r + 1) % 3]), int(f[(r + 2) % 3])
            links.setdefault(v, []).append((a, b))
    n_bad = 0
    for v, es in links.items():
        outd, ind = {}, {}
        ok = True
        for a, b in es:
            if a in outd or b in ind:
                ok = False
                break
            outd[a], ind[b] = b, a
        if ok:
            parent = {}

            def find(x):
                while parent.setdefault(x, x) != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for a, b in es:
                parent[find(a)] = find(b)
            roots = {find(x) for x in parent}
            ok = len(roots) == 1
        if not ok:
            n_bad += 1
    if n_bad:
        out.append(f"{n_bad} non-manifold vertices (not a single fan)")
    return out


def boundary_directed_edges(F):
    """Directed edges whose reverse is not a directed edge of the mesh."""
    de = directed_edges(F)
    s = {tuple(e) for e in de.tolist()}
    return [e for e in de.tolist() if (e[1], e[0]) not in s]


def is_watertight_oriented(F):
    F = np.asarray(F).reshape(-1, 3)
    return len(F) > 0 and not mesh_violations(F) and not boundary_directed_edges(F)


def vertex_neighbours(F, n):
    nb = [set() for _ in range(n)]
    for f in np.asarray(F):
        for r in range(3):
            nb[f[r]].update((int(f[(r + 1) % 3]), int(f[(r + 2) % 3])))
    return nb


def voxel_centres(res):
    h = 2.0 / res
    return -1 + (np.arange(res) + 0.5) * h


def sphere_occupancy(res, center=(0.03, -0.02, 0.01), radius=0.5, ss=4):
    """Voxel occupancy fractions of a ball, estimated with ss^3 subsamples per voxel."""
    h = 2.0 / res
    sub = (np.arange(ss) + 0.5) / ss
    occ = np.zeros((res, res, res), np.float64)
    base = -1 + np.arange(res) * h
    c = np.asarray(center)
    for a in sub:
        X = base + a * h - c[0]
        for b in sub:
            Y = base + b * h - c[1]
            for d in sub:
                Z = base + d * h - c[2]
                occ += (X[:, None, None] ** 2 + Y[None, :, None] ** 2 + Z[None, None, :] ** 2) < radius ** 2
    return (occ / ss ** 3).astype(np.float32)


def voxels_crossing_sphere(res, center=(0.03, -0.02, 0.01), radius=0.5):
    """Voxels whose closed box contains points both inside and outside the sphere surface."""
    h = 2.0 / res
    lo = -1 + np.arange(res) * h
    hi = lo + h
    c = np.asarray(center)
    dmin2 = np.zeros((res, res, res))
    dmax2 = np.zeros((res, res, res))
    for ax in range(3):
        l, u = lo - c[ax], hi - c[ax]
        near = np.where(l > 0, l, np.where(u < 0, u, 0.0))
        far = np.maximum(np.abs(l), np.abs(u))
        shape = [1, 1, 1]
        shape[ax] = res
        dmin2 = dmin2 + (near ** 2).reshape(shape)
        dmax2 = dmax2 + (far ** 2).reshape(shape)
    return (dmin2 < radius ** 2) & (dmax2 > radius ** 2)


def sphere_points(n, radius=0.5, seed=0, center=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return radius * d + np.asarray(center), d


def fibonacci_sphere(n, radius=0.5):
    """Near-uniform points on a sphere with radial normals."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return radius * d, d


def dev_item(shape_id, res=RES):
    """Dataset item for a dev shape, loaded as prescribes (order=63, clip=False)."""
    if not os.path.isdir(DATA_DEV):
        skip(f"dev data not found at {DATA_DEV}")
    from dataset.loader import OccupancyMeshDataset
    for split in ("dev", "test", "train"):
        ds = OccupancyMeshDataset(DATA_DEV, split=split, res=res, order=63, clip=False)
        if shape_id in ds.ids:
            return ds[ds.ids.index(shape_id)]
    skip(f"shape {shape_id} not in dev data")


DEV_SHAPES = ["dev_00292", "dev_00123", "dev_00085"]
