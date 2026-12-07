"""
Marching cubes (Lorensen & Cline, 1987) with a case table generated from face contours,
so every output is closed and outward oriented.
"""

from functools import lru_cache
from typing import Tuple

import numpy as np

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)
EDGES = np.array([[0, 1], [1, 2], [3, 2], [0, 3],
                  [4, 5], [5, 6], [7, 6], [4, 7],
                  [0, 4], [1, 5], [2, 6], [3, 7]], dtype=np.int64)
EDGE_AXIS = np.argmax(CORNERS[EDGES[:, 1]] - CORNERS[EDGES[:, 0]], axis=1)
EDGE_ORIGIN = CORNERS[EDGES[:, 0]]
_FACES = [[0, 3, 7, 4], [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]]


def _outward_faces():
    centre = np.full(3, 0.5)
    out = []
    for f in _FACES:
        p = CORNERS[f].astype(float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        out.append(f if np.dot(n, p.mean(0) - centre) > 0 else f[::-1])
    return out


def _rotate_to_safe_apex(loop, edge_faces):
    """
    Start the fan at a vertex whose diagonals never lie on a cube face (which would be non-
    manifold).
    """
    n = len(loop)
    for a in range(n):
        if all(not (edge_faces[loop[a]] & edge_faces[loop[j]])
               for j in range(n) if j not in (a, (a - 1) % n, (a + 1) % n)):
            return loop[a:] + loop[:a]
    raise RuntimeError(f"no safe fan apex for loop {loop}")


@lru_cache(maxsize=None)
def triangle_table(ambiguity: str = "separate") -> np.ndarray:
    """(256, T, 3) local edge indices per case, padded with -1."""
    if ambiguity not in ("separate", "join"):
        raise ValueError(ambiguity)
    edge_of = {frozenset(map(int, e)): i for i, e in enumerate(EDGES)}
    faces = _outward_faces()
    edge_faces = [{fi for fi, f in enumerate(faces) if set(map(int, e)) <= set(f)} for e in EDGES]
    cases = []
    for case in range(256):
        inside = [(case >> k) & 1 for k in range(8)]
        nxt = {}
        for f in faces:
            cross = []
            for i in range(4):
                a, b = f[i], f[(i + 1) % 4]
                if inside[a] != inside[b]:
                    cross.append((inside[b] == 1, edge_of[frozenset((a, b))]))
            if len(cross) == 2:
                (e0, x0), (e1, x1) = cross
                start, end = (x0, x1) if e0 else (x1, x0)
                nxt[start] = end
            elif len(cross) == 4:
                for i, (is_entry, e) in enumerate(cross):
                    if is_entry:
                        j = (i + 1) % 4 if ambiguity == "separate" else (i - 1) % 4
                        nxt[e] = cross[j][1]
        tris, seen = [], set()
        for s in nxt:
            if s in seen:
                continue
            loop, e = [], s
            while e not in seen:
                seen.add(e)
                loop.append(e)
                e = nxt[e]
            loop = _rotate_to_safe_apex(loop, edge_faces)
            tris += [(loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1)]
        cases.append(tris)
    T = max(len(t) for t in cases)
    table = -np.ones((256, T, 3), dtype=np.int64)
    for c, tris in enumerate(cases):
        if tris:
            table[c, : len(tris)] = tris
    return table


def marching_cubes(
    volume: np.ndarray,
    iso: float = 0.5,
    spacing: float = 1.0,
    origin=(0.0, 0.0, 0.0),
    pad: bool = True,
    ambiguity: str = "separate",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the iso-surface {volume = iso} of samples on a regular grid."""
    V = np.asarray(volume, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if pad:
        V = np.pad(V, 1, mode="constant", constant_values=min(V.min(), iso) - 1.0)
        origin = origin - spacing
    nx, ny, nz = V.shape
    inside = V > iso

    case = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int64)
    for k, (cx, cy, cz) in enumerate(CORNERS):
        case |= inside[cx: nx - 1 + cx, cy: ny - 1 + cy, cz: nz - 1 + cz].astype(np.int64) << k
    cube = np.argwhere((case != 0) & (case != 255))
    if cube.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    local = triangle_table(ambiguity)[case[cube[:, 0], cube[:, 1], cube[:, 2]]]
    valid = local[:, :, 0] >= 0
    m_idx, t_idx = np.nonzero(valid)
    local = local[m_idx, t_idx]
    start = cube[m_idx][:, None, :] + EDGE_ORIGIN[local]
    axis = EDGE_AXIS[local]
    key = axis * (nx * ny * nz) + (start[..., 0] * ny + start[..., 1]) * nz + start[..., 2]

    uniq, faces = np.unique(key.ravel(), return_inverse=True)
    faces = faces.reshape(-1, 3)
    ax = uniq // (nx * ny * nz)
    lin = uniq % (nx * ny * nz)
    p0 = np.stack(np.unravel_index(lin, (nx, ny, nz)), axis=1)
    p1 = p0.copy()
    p1[np.arange(len(ax)), ax] += 1
    v0 = V[p0[:, 0], p0[:, 1], p0[:, 2]]
    v1 = V[p1[:, 0], p1[:, 1], p1[:, 2]]
    # A sample exactly at iso (CAD walls through voxel centres give o = 0.5) would pinch the surface.
    t = np.clip((iso - v0) / (v1 - v0), 1e-6, 1.0 - 1e-6)
    verts = p0.astype(np.float64)
    verts[np.arange(len(ax)), ax] += t
    return origin + spacing * verts, faces
