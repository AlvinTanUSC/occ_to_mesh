"""Tests for method/assemble.py."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (boundary_directed_edges, box_mesh, canon_tri, icosphere, is_watertight_oriented,  # noqa: E402
                     load_module, mesh_violations, ref_one_rings, rings_to_csr, run_tests, subdivided_cube,
                     to_np, torus, tri_set, vertex_neighbours)

A = load_module("method.assemble")

STAT_KEYS = ("n_proposed", "n_votes_3", "n_votes_2", "n_votes_1", "n_inserted", "n_rejected",
             "n_filled_holes", "n_open_loops_left", "n_boundary_edges_before_fill",
             "n_boundary_edges_after", "n_nonmanifold_edges", "watertight_before_repair", "watertight",
             "time_s")


def _assemble(n, rings, score=None, P=None, **kw):
    ptr, idx = rings_to_csr(rings)
    score = np.zeros(n) if score is None else np.asarray(score, np.float64)
    F, st = A.assemble(n, ptr, idx, score, P=P, **kw)
    F = np.asarray(to_np(F)).reshape(-1, 3)
    missing = [k for k in STAT_KEYS if k not in st]
    assert not missing, f"stats missing {missing}"
    return F, st


def _loops(F):
    """Number and lengths of boundary loops (boundary directed edges traced into cycles)."""
    be = boundary_directed_edges(F)
    nxt = {}
    for a, b in be:
        nxt.setdefault(a, []).append(b)
    seen, lens = set(), []
    for a, b in be:
        if (a, b) in seen:
            continue
        n, cur = 0, (a, b)
        while cur not in seen:
            seen.add(cur)
            n += 1
            outs = [x for x in nxt.get(cur[1], []) if (cur[1], x) not in seen]
            if not outs:
                break
            cur = (cur[1], outs[0])
        lens.append(n)
    return lens


def _check_output(F, st, n, proposals=None, allow_new=False, label=""):
    """Guarantees + stats consistency."""
    v = mesh_violations(F, n)
    assert not v, f"{label}: output violates the guarantees: {v}"
    assert F.dtype == np.int64, f"{label}: F dtype {F.dtype}"
    assert int(st["n_nonmanifold_edges"]) == 0, f"{label}: n_nonmanifold_edges {st['n_nonmanifold_edges']}"
    nb = len(boundary_directed_edges(F))
    assert int(st["n_boundary_edges_after"]) == nb, f"{label}: n_boundary_edges_after {st['n_boundary_edges_after']} != {nb}"
    assert bool(st["watertight"]) == (len(F) > 0 and nb == 0), f"{label}: watertight flag {st['watertight']} vs {nb} boundary edges"
    nl = len(_loops(F))
    assert int(st["n_open_loops_left"]) == nl, f"{label}: n_open_loops_left {st['n_open_loops_left']} != {nl} loops"
    if proposals is not None and not allow_new:
        extra = tri_set(F) - proposals
        assert not extra, f"{label}: {len(extra)} output faces were never proposed (and no hole filling)"


def _corrupt(rings, V, rng, p_drop=0.0, p_rev=0.0, p_rand=0.0):
    nb = None
    out = []
    for v, r in enumerate(rings):
        u = rng.random()
        if u < p_drop:
            out.append([])
        elif u < p_drop + p_rev:
            out.append(r[::-1])
        elif u < p_drop + p_rev + p_rand:
            if nb is None:
                from scipy.spatial import cKDTree
                _, nb = cKDTree(V).query(V, k=13)
            m = int(rng.integers(3, 9))
            out.append(rng.permutation(nb[v, 1:])[:m].tolist())
        else:
            out.append(list(r))
    return out


def _proposals(rings):
    s = set()
    for v, r in enumerate(rings):
        for i in range(len(r)):
            s.add(canon_tri((v, r[i], r[(i + 1) % len(r)])))
    return s


def _area(P, F):
    F = np.asarray(F).reshape(-1, 3)
    return 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1).sum()


def _min_triangulation_area(P, loop):
    """Brute-force minimum-area triangulation of a polygon (no new vertices)."""
    loop = list(loop)

    def rec(i, j):
        if j - i < 2:
            return 0.0
        best = np.inf
        for k in range(i + 1, j):
            a = 0.5 * np.linalg.norm(np.cross(P[loop[k]] - P[loop[i]], P[loop[j]] - P[loop[i]]))
            best = min(best, a + rec(i, k) + rec(k, j))
        return best
    return rec(0, len(loop) - 1)


def _closed_meshes():
    return {"icosphere": icosphere(2), "torus": torus(), "box": box_mesh((1.0, 0.6, 0.8)),
            "subdiv_cube": subdivided_cube(3)[:2]}


def test_ring_triangles_exact_rings():
    V, F = icosphere(2)
    rings = ref_one_rings(F, len(V))
    score = np.random.default_rng(0).normal(size=len(V))
    tris, votes, sc = (np.asarray(to_np(x)) for x in A.ring_triangles(*rings_to_csr(rings), score))
    assert tris.dtype == np.int64 and votes.dtype == np.int64 and sc.dtype == np.float64, \
        f"{tris.dtype} {votes.dtype} {sc.dtype}"
    assert tris.shape == (len(F), 3) and votes.shape == (len(F),) and sc.shape == (len(F),)
    assert np.all(tris[:, 0] == tris.min(1)), "canonical rotation puts the smallest id first"
    assert tri_set(tris) == tri_set(F) and len({tuple(t) for t in tris.tolist()}) == len(F)
    assert np.all(votes == 3)
    assert np.allclose(sc, score[tris].sum(1)), "score must be the sum of the proposing rings' scores"


def test_ring_triangles_votes_and_orientation():
    rings = [[1, 2, 3], [2, 0, 3], [1, 0, 3], []]
    score = np.array([1.0, 10.0, 100.0, 1000.0])
    tris, votes, sc = (np.asarray(to_np(x)) for x in A.ring_triangles(*rings_to_csr(rings), score))
    got = {tuple(t): (int(v), float(s)) for t, v, s in zip(tris.tolist(), votes, sc)}
    want = {(0, 1, 2): (2, 11.0), (0, 2, 3): (1, 1.0), (0, 3, 1): (2, 11.0), (1, 3, 2): (1, 10.0),
            (0, 2, 1): (1, 100.0), (0, 3, 2): (1, 100.0), (1, 2, 3): (1, 100.0)}
    assert got == want, f"got {got}"


def test_ring_triangles_duplicate_proposals():
    """
    The same oriented triangle proposed by several rings (as different rotations) is one
    triangle with one vote per distinct ring.
    """
    rings = [[1, 2, 4], [2, 0, 5], [0, 1, 6], [], [], [], []]
    score = np.array([-1.0, -2.0, -4.0, 0, 0, 0, 0])
    tris, votes, sc = (np.asarray(to_np(x)) for x in A.ring_triangles(*rings_to_csr(rings), score))
    d = {tuple(t): (int(v), float(s)) for t, v, s in zip(tris.tolist(), votes, sc)}
    assert d[(0, 1, 2)] == (3, -7.0), d.get((0, 1, 2))
    assert len(d) == 1 + 2 * 3, f"{len(d)} distinct triangles, want 7: {sorted(d)}"
    assert all(v == 1 for t, (v, s) in d.items() if t != (0, 1, 2))
    assert int(votes.max()) <= 3


def test_assemble_exact_rings_reproduce_mesh():
    for name, (V, F) in _closed_meshes().items():
        rings = ref_one_rings(F, len(V))
        for P in (None, V):
            Fo, st = _assemble(len(V), rings, P=P)
            lab = f"{name} (P={'given' if P is not None else 'None'})"
            assert tri_set(Fo) == tri_set(F) and len(Fo) == len(F), \
                f"{lab}: output differs from the mesh ({len(Fo)} vs {len(F)} faces)"
            _check_output(Fo, st, len(V), label=lab)
            assert st["watertight"] and st["watertight_before_repair"], lab
            assert int(st["n_filled_holes"]) == 0 and int(st["n_open_loops_left"]) == 0
            assert int(st["n_proposed"]) in (3 * len(F), len(F)), f"{lab}: n_proposed {st['n_proposed']}"
            assert int(st["n_votes_3"]) == len(F) and int(st["n_votes_2"]) == 0 and int(st["n_votes_1"]) == 0
            assert int(st["n_inserted"]) == len(F), f"{lab}: n_inserted {st['n_inserted']}"
            assert int(st["n_boundary_edges_before_fill"]) == 0


def test_assemble_unreferenced_vertices_keep_ids():
    V, F = icosphere(1)
    perm = np.random.default_rng(0).permutation(len(V) + 20)[:len(V)]
    F2 = perm[F]
    n = len(V) + 20
    rings = ref_one_rings(F2, n)
    Fo, st = _assemble(n, rings)
    assert tri_set(Fo) == tri_set(F2), "vertex ids must not be renumbered"
    _check_output(Fo, st, n)


def test_assemble_single_dropped_or_reversed_ring():
    V, F = icosphere(2)
    rings = ref_one_rings(F, len(V))
    for mode in ("drop", "reverse"):
        r2 = [list(r) for r in rings]
        r2[17] = [] if mode == "drop" else r2[17][::-1]
        Fo, st = _assemble(len(V), r2, P=V)
        assert tri_set(Fo) == tri_set(F), f"{mode}: every face still has >= 2 consistent votes"
        _check_output(Fo, st, len(V), label=mode)
        assert st["watertight"] and int(st["n_filled_holes"]) == 0


def test_assemble_score_order_resolves_conflicts():
    """
    Edge flip a-b -> c-d: rings of c and d come from the flipped mesh, so both the original pair
    and the flipped pair of triangles get 2 votes.
    """
    V, F = icosphere(2)
    t1 = F[0]
    a, b, c = (int(x) for x in t1)
    j = [i for i, f in enumerate(F) if any((int(f[r]), int(f[(r + 1) % 3])) == (b, a) for r in range(3))][0]
    d = [int(x) for x in F[j] if x not in (a, b)][0]
    Fflip = [list(map(int, f)) for i, f in enumerate(F) if i not in (0, j)] + [[a, d, c], [d, b, c]]
    Fflip = np.array(Fflip, np.int64)
    r_orig, r_flip = ref_one_rings(F, len(V)), ref_one_rings(Fflip, len(V))
    assert all(r_flip[x] for x in (a, b, c, d)), "flip produced a non-manifold fixture"
    rings = [list(r) for r in r_orig]
    rings[c], rings[d] = r_flip[c], r_flip[d]
    for good, want in (("flip", Fflip), ("orig", F)):
        score = np.zeros(len(V))
        if good == "flip":
            score[[a, b]] = -10.0
        else:
            score[[c, d]] = -10.0
        Fo, st = _assemble(len(V), rings, score, P=V)
        _check_output(Fo, st, len(V), label=good)
        assert tri_set(Fo) == tri_set(want), f"higher-scoring 2-vote pair ({good}) not chosen"
        assert st["watertight_before_repair"]


def test_assemble_one_vote_needs_boundary():
    """Isolated 1-vote triangles close no boundary and must not be inserted."""
    V, F = icosphere(2)
    n0 = len(V)
    rings = ref_one_rings(F, n0)
    extra = [[n0 + 1, n0 + 2, n0 + 3], [], [], []]
    Fo, st = _assemble(n0 + 4, rings + extra)
    assert tri_set(Fo) == tri_set(F), "1-vote triangles that close no boundary were inserted"
    assert int(st["n_votes_1"]) == 3
    Fo, st = _assemble(4, [[1, 2, 3], [], [], []])
    assert len(Fo) == 0, f"{len(Fo)} faces from a single ring (all 1-vote, empty mesh)"
    _check_output(Fo, st, 4)


def _hole_rings(V, F, v):
    """Ring of v emptied and v removed from its neighbours' rings."""
    rings = ref_one_rings(F, len(V))
    r2 = [[x for x in r if x != v] for r in rings]
    r2[v] = []
    ears = set()
    for u in rings[v]:
        ru = rings[u]
        i = ru.index(v)
        ears.add(canon_tri((u, ru[i - 1], ru[(i + 1) % len(ru)])))
    fan = {canon_tri((v, rings[v][i], rings[v][(i + 1) % len(rings[v])])) for i in range(len(rings[v]))}
    return r2, ears, fan


def test_assemble_small_hole_closed_by_ears_and_filling():
    V, F = icosphere(2)
    v = 0
    rings, ears, fan = _hole_rings(V, F, v)
    deg = len(fan)
    base = tri_set(F) - fan
    Fo, st = _assemble(len(V), rings, P=None)
    _check_output(Fo, st, len(V), proposals=_proposals(rings), label="P=None")
    got = tri_set(Fo)
    assert base <= got, "faces with 3 votes are missing"
    assert got - base <= ears and len(got - base) >= 1, \
        f"expected >= 1 ear (1-vote triangle closing the boundary), got {len(got - base)}"
    assert not st["watertight"] and int(st["n_filled_holes"]) == 0 and int(st["n_open_loops_left"]) == 1
    assert int(st["n_boundary_edges_before_fill"]) == int(st["n_boundary_edges_after"]) > 0
    Fo, st = _assemble(len(V), rings, P=V, fill_holes_max=8)
    _check_output(Fo, st, len(V), label="P given", allow_new=True)
    assert st["watertight"], f"small hole not closed: {st['n_open_loops_left']} loops left"
    assert not st["watertight_before_repair"] and int(st["n_filled_holes"]) >= 1
    assert v not in np.unique(Fo), "the removed vertex must stay unused"
    assert len(Fo) == len(F) - 2, f"{len(Fo)} faces; closing a {deg}-loop without v gives {len(F) - 2}"
    Fo, st = _assemble(len(V), rings, P=V, fill_holes_max=0)
    _check_output(Fo, st, len(V), label="fill 0")
    assert int(st["n_filled_holes"]) == 0 and not st["watertight"]


def test_assemble_large_hole_left_open():
    V, F = icosphere(3)
    rings = ref_one_rings(F, len(V))
    cap = V[:, 2] > 0.3
    rings = [[] if cap[v] else r for v, r in enumerate(rings)]
    Fo, st = _assemble(len(V), rings, P=V, fill_holes_max=8)
    _check_output(Fo, st, len(V), label="cap", allow_new=True)
    lens = _loops(Fo)
    assert not st["watertight"] and len(lens) >= 1 and max(lens) > 8, f"loops {lens}"
    assert int(st["n_open_loops_left"]) == len(lens)


def test_assemble_random_corruption_invariants():
    meshes = {"icosphere3": icosphere(3), "torus": torus(major_sections=32, minor_sections=14)}
    cases = [dict(p_drop=0.1), dict(p_rev=0.1), dict(p_rand=0.1), dict(p_drop=0.2, p_rev=0.1, p_rand=0.2),
             dict(p_rand=0.6), dict(p_drop=0.5)]
    for name, (V, F) in meshes.items():
        rings0 = ref_one_rings(F, len(V))
        for ci, case in enumerate(cases):
            for seed in range(3):
                rng = np.random.default_rng(100 * ci + seed)
                rings = _corrupt(rings0, V, rng, **case)
                score = -rng.random(len(V)) * 5
                props = _proposals(rings)
                for P in (None, V):
                    lab = f"{name} {case} seed {seed} P={'V' if P is not None else 'None'}"
                    Fo, st = _assemble(len(V), rings, score, P=P, min_component_frac=0.0)
                    _check_output(Fo, st, len(V), proposals=props, allow_new=P is not None, label=lab)
                    if P is not None:
                        new = tri_set(Fo) - props
                        assert int(st["n_filled_holes"]) > 0 or not new, f"{lab}: unproposed faces without filling"
                    if case == dict(p_rev=0.1) or case == dict(p_drop=0.1):
                        assert len(tri_set(Fo) & tri_set(F)) > 0.9 * len(F), f"{lab}: lost too many true faces"


def test_assemble_component_removal():
    V1, F1 = icosphere(2, radius=0.5)
    V2, F2 = icosphere(1, radius=0.02, center=(0.8, 0.8, 0.8))
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    rings = ref_one_rings(F, len(V))
    Fo, st = _assemble(len(V), rings, P=V)
    assert tri_set(Fo) == tri_set(F1), "component with < 0.5% of the area not dropped"
    _check_output(Fo, st, len(V))
    Fo, st = _assemble(len(V), rings, P=V, min_component_frac=0.0)
    assert tri_set(Fo) == tri_set(F)
    Fo, st = _assemble(len(V), rings, P=None)
    assert tri_set(Fo) == tri_set(F), "without P no area-based cleanup is possible"


def test_assemble_check_intersections():
    V1, F1 = icosphere(2, radius=0.5)
    V2, F2 = icosphere(2, radius=0.5, center=(0.3, 0.1, 0.05))
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    rings = ref_one_rings(F, len(V))
    Fo, st = _assemble(len(V), rings, P=V, check_intersections=False, min_component_frac=0.0)
    assert tri_set(Fo) == tri_set(F), "without the check both spheres are reproduced"
    Fo, st = _assemble(len(V), rings, P=V, check_intersections=True, fill_holes_max=0, min_component_frac=0.0)
    _check_output(Fo, st, len(V), proposals=_proposals(rings), label="intersections")
    assert 0 < len(Fo) < len(F)
    try:
        from evaluation.validity import self_intersecting_faces
    except ImportError as exc:
        raise AssertionError(f"evaluation.validity unavailable: {exc}")
    bad = np.asarray(self_intersecting_faces(V, Fo))
    assert bad.sum() == 0, f"{bad.sum()} faces intersect other faces with check_intersections=True"


def test_assemble_deterministic():
    V, F = icosphere(3)
    rng = np.random.default_rng(7)
    rings = _corrupt(ref_one_rings(F, len(V)), V, rng, p_drop=0.1, p_rev=0.1, p_rand=0.1)
    score = -rng.random(len(V))
    F1, _ = _assemble(len(V), rings, score, P=V)
    F2, _ = _assemble(len(V), rings, score, P=V)
    assert np.array_equal(F1, F2)


def _remove_fans(V, F, verts):
    rm = np.isin(F, verts).any(1)
    return F[~rm]


def _separated_vertices(V, F, k, seed=0, hops=3):
    nb = vertex_neighbours(F, len(V))
    rng = np.random.default_rng(seed)
    chosen, blocked = [], set()
    for v in rng.permutation(len(V)):
        if v in blocked:
            continue
        chosen.append(int(v))
        front = {int(v)}
        for _ in range(hops):
            front = set().union(*[nb[x] for x in front]) | front
        blocked |= front
        if len(chosen) == k:
            break
    return chosen


def test_boundary_loops_known_holes():
    V, F = icosphere(3)
    assert len(A.boundary_loops(F)) == 0, "closed mesh has no loops"
    rings = ref_one_rings(F, len(V))
    hv = _separated_vertices(V, F, 3, seed=1)
    Fo = _remove_fans(V, F, hv)
    loops = A.boundary_loops(Fo)
    assert len(loops) == 3, f"{len(loops)} loops, want 3"
    de = {tuple(e) for e in boundary_directed_edges(Fo)}
    conventions = set()
    for lp in loops:
        lp = np.asarray(lp)
        assert lp.dtype == np.int64, lp.dtype
        assert any(set(lp.tolist()) == set(rings[v]) for v in hv), f"loop {lp.tolist()} is not a removed fan's ring"
        edges = [(int(lp[i]), int(lp[(i + 1) % len(lp)])) for i in range(len(lp))]
        fwd = all(e in de for e in edges)
        bwd = all((e[1], e[0]) in de for e in edges)
        assert fwd or bwd, f"loop {lp.tolist()} is not an oriented cycle of boundary edges"
        conventions.add("fwd" if fwd else "bwd")
    assert len(conventions) == 1, "loops must all use the same orientation convention"
    from _common import grid_patch
    Vg, Fg = grid_patch(5)
    loops = A.boundary_loops(Fg)
    assert len(loops) == 1 and len(loops[0]) == 20, [len(x) for x in loops]


def test_fill_holes_small_and_large():
    V, F = icosphere(3)
    rings = ref_one_rings(F, len(V))
    low = np.where(V[:, 2] < -0.2)[0]
    hv = [v for v in _separated_vertices(V, F, 40, seed=2) if v in set(low.tolist())][:2]
    assert len(hv) == 2
    Fo = _remove_fans(V, F, hv)
    Fo = Fo[~((V[Fo][:, :, 2] > 0.35).any(1))]
    lens = sorted(_loops(Fo))
    assert len(lens) == 3 and lens[-1] > 8 and lens[1] <= 8, f"fixture loops {lens}"
    Fn, nf, nl = A.fill_holes(V, Fo, max_len=8)
    Fn = np.asarray(to_np(Fn)).reshape(-1, 3)
    assert int(nf) == 2 and int(nl) == 1, f"n_filled {nf} (want 2), n_left {nl} (want 1)"
    assert tri_set(Fo) <= tri_set(Fn), "existing faces must be kept"
    added = tri_set(Fn) - tri_set(Fo)
    want = sum(len(rings[v]) - 2 for v in hv)
    assert len(added) == want, f"{len(added)} new faces, want {want} (loop length - 2 per hole)"
    assert not mesh_violations(Fn), mesh_violations(Fn)
    assert sorted(_loops(Fn)) == [lens[-1]], "the large loop must stay open, unchanged"


def test_fill_holes_minimum_area():
    rng = np.random.default_rng(3)
    V, F = icosphere(2)
    V = V + rng.normal(0, 0.02, V.shape)
    rings = ref_one_rings(F, len(V))
    hv = _separated_vertices(V, F, 4, seed=3)
    for v in hv:
        Fo = _remove_fans(V, F, [v])
        Fn, nf, nl = A.fill_holes(V, Fo, max_len=8)
        Fn = np.asarray(to_np(Fn)).reshape(-1, 3)
        assert int(nf) == 1 and int(nl) == 0
        assert not mesh_violations(Fn) and not boundary_directed_edges(Fn), "filled mesh not closed/consistent"
        added = np.array(sorted(tri_set(Fn) - tri_set(Fo)))
        assert set(np.unique(added).tolist()) <= set(rings[v]), "filling may only use loop vertices"
        a, amin = _area(V, added), _min_triangulation_area(V, rings[v])
        assert a <= amin * (1 + 1e-9) + 1e-12, f"loop of {len(rings[v])}: area {a:.6g} > minimum {amin:.6g}"


def test_fill_holes_respects_max_len():
    V, F = icosphere(2)
    rings = ref_one_rings(F, len(V))
    v6 = [v for v in range(len(V)) if len(rings[v]) == 6][0]
    Fo = _remove_fans(V, F, [v6])
    Fn, nf, nl = A.fill_holes(V, Fo, max_len=5)
    assert int(nf) == 0 and int(nl) == 1 and tri_set(np.asarray(to_np(Fn)).reshape(-1, 3)) == tri_set(Fo)
    Fn, nf, nl = A.fill_holes(V, Fo, max_len=6)
    assert int(nf) == 1 and int(nl) == 0


def test_assemble_stat_alias_watertight_after_insertion():
    V, F = icosphere(2)
    rings = ref_one_rings(F, len(V))
    rng = np.random.default_rng(5)
    for r2 in (rings, _corrupt(rings, V, rng, p_drop=0.2)):
        Fo, st = _assemble(len(V), r2, P=V)
        assert "watertight_after_insertion" in st, "missing watertight_after_insertion"
        assert bool(st["watertight_after_insertion"]) == bool(st["watertight_before_repair"])


def test_ring_triangles_open_fans():
    """An open fan (closed=False) proposes only the consecutive triangles, no wrap-around."""
    rings = [[1, 2, 3], [0, 2], [], []]
    ptr, idx = rings_to_csr(rings)
    tris, votes, _ = (np.asarray(to_np(x)) for x in A.ring_triangles(ptr, idx, None, closed=[False, False, True, True]))
    got = {tuple(t) for t in tris.tolist()}
    assert got == {canon_tri((0, 1, 2)), canon_tri((0, 2, 3)), canon_tri((1, 0, 2))}, got
    tris2, _, _ = (np.asarray(to_np(x)) for x in A.ring_triangles(ptr, idx, None))
    assert {tuple(t) for t in tris2.tolist()} == {canon_tri((0, 1, 2)), canon_tri((0, 2, 3)), canon_tri((0, 3, 1))}


def _relaxed_case(seed):
    V, F = icosphere(3)
    rng = np.random.default_rng(seed)
    rings = _corrupt(ref_one_rings(F, len(V)), V, rng, p_drop=0.35, p_rev=0.05)
    nrm = V / np.linalg.norm(V, axis=1, keepdims=True)
    return V, F, rings, nrm


def test_assemble_one_vote_min_contact_relaxed():
    """
    one_vote_min_contact=1 (+ geometric gate) inserts more faces than the default and keeps the
    guarantees.
    """
    more = 0
    for seed in range(4):
        V, F, rings, nrm = _relaxed_case(seed)
        F0, st0 = _assemble(len(V), rings, P=V, fill_holes_max=0, min_component_frac=0.0)
        F2, st2 = _assemble(len(V), rings, P=V, fill_holes_max=0, min_component_frac=0.0)
        assert np.array_equal(F0, F2)
        F1, st1 = _assemble(len(V), rings, P=V, fill_holes_max=0, min_component_frac=0.0,
                            one_vote_min_contact=1, normals=nrm)
        _check_output(F1, st1, len(V), proposals=_proposals(rings), label=f"relaxed seed {seed}")
        assert tri_set(F0) <= tri_set(F1) or len(F1) >= len(F0), "relaxed rounds lost faces"
        assert len(tri_set(F1) - tri_set(F)) <= len(tri_set(F0) - tri_set(F)) + 0.02 * len(F), \
            "relaxed rounds added many wrong faces"
        more += len(F1) - len(F0)
    assert more > 0, "relaxed 1-vote rounds never inserted anything"


def test_assemble_join_fans_invariants():
    meshes = {"icosphere3": icosphere(3), "torus": torus(major_sections=32, minor_sections=14)}
    for name, (V, F) in meshes.items():
        rings0 = ref_one_rings(F, len(V))
        for seed in range(4):
            rng = np.random.default_rng(300 + seed)
            rings = _corrupt(rings0, V, rng, p_drop=0.1, p_rev=0.1, p_rand=0.2)
            score = -rng.random(len(V)) * 5
            Fo, st = _assemble(len(V), rings, score, P=V, fill_holes_max=0, min_component_frac=0.0)
            Fj, sj = _assemble(len(V), rings, score, P=V, fill_holes_max=0, min_component_frac=0.0, join_fans=True)
            _check_output(Fj, sj, len(V), proposals=_proposals(rings), label=f"{name} join seed {seed}")
            assert "n_fans_joined" in sj


def _close(V, F, **kw):
    P2, F2, info = A.close_holes(V, F, **kw)
    P2 = np.asarray(to_np(P2), np.float64).reshape(-1, 3)
    F2 = np.asarray(to_np(F2)).reshape(-1, 3)
    for k in ("n_loops", "n_dp", "n_split_chords", "n_steiner", "added_area", "added_area_frac",
              "max_loop_len", "time_s"):
        assert k in info, f"info missing {k}"
    return P2, F2, info


def _check_closed(V, F, P2, F2, label):
    assert F2.dtype == np.int64, F2.dtype
    assert is_watertight_oriented(F2), f"{label}: not closed/oriented: {mesh_violations(F2)} " \
                                       f"{len(boundary_directed_edges(F2))} boundary edges"
    assert not mesh_violations(F2, len(P2)), f"{label}: {mesh_violations(F2, len(P2))}"
    assert np.array_equal(F2[:len(F)], np.asarray(F)), f"{label}: input faces must come first, unchanged"
    assert np.allclose(P2[:len(V)], V), f"{label}: input positions changed"


def _patch(V, F, centre, radius):
    """Faces with a vertex within `radius` of `centre` (a connected patch)."""
    d = np.linalg.norm(V[F] - np.asarray(centre), axis=2).min(1)
    return d < radius


def _manifold_fixture(F, rm):
    """
    Grow the removal mask `rm` until the remaining faces are vertex-manifold (patch removals can
    leave bowtie vertices, which close_holes rejects as input).
    """
    rm = rm.copy()
    while True:
        Fo = F[~rm]
        bad = set()
        links = {}
        for f in Fo.tolist():
            for r in range(3):
                links.setdefault(f[r], []).append((f[(r + 1) % 3], f[(r + 2) % 3]))
        for v, es in links.items():
            parent = {}

            def find(x):
                while parent.setdefault(x, x) != x:
                    x = parent[x]
                return x
            for a, b in es:
                parent[find(a)] = find(b)
            if len({find(x) for x in parent}) > 1:
                bad.add(v)
        if not bad:
            return Fo
        rm |= np.isin(F, list(bad)).any(1)


def test_close_holes_large_loop():
    from _common import signed_volume
    cases = {"subdiv_cube": subdivided_cube(6)[:2], "icosphere": icosphere(3)}
    for name, (V, F) in cases.items():
        c = V[np.argmax(V[:, 0] + 0.3 * V[:, 1])]
        r = 0.02
        while _patch(V, F, c, r).sum() < 60:
            r *= 1.1
        Fo = F[~_patch(V, F, c, r)]
        lens = _loops(Fo)
        assert len(lens) == 1 and lens[0] > 12, f"{name}: fixture loops {lens}"
        P2, F2, info = _close(V, Fo)
        _check_closed(V, Fo, P2, F2, name)
        assert signed_volume(P2, F2) > 0, f"{name}: closed mesh has non-positive volume"
        assert info["n_loops"] == 1 and info["max_loop_len"] == lens[0]
        assert 0 < info["added_area_frac"] < 0.2, f"{name}: added_area_frac {info['added_area_frac']}"
        P3, F3, info3 = _close(V, Fo, dp_max=8)
        _check_closed(V, Fo, P3, F3, name + " split")
        assert info3["n_split_chords"] > 0, info3


def _k7_torus():
    """The 7-vertex torus (K7 embedded): every pair of vertices is an edge."""
    F = np.array([(i, (i + 1) % 7, (i + 3) % 7) for i in range(7)] + [(i, (i + 3) % 7, (i + 2) % 7) for i in range(7)],
                 np.int64)
    th = 2 * np.pi * np.arange(7) / 7
    ph = 2 * np.pi * ((3 * np.arange(7)) % 7) / 7
    V = np.stack([(1 + 0.4 * np.cos(ph)) * np.cos(th), (1 + 0.4 * np.cos(ph)) * np.sin(th), 0.4 * np.sin(ph)], 1)
    return V, F


def test_close_holes_forbidden_diagonal():
    """
    Removing a vertex's fan from the K7 torus leaves a hexagon whose every diagonal is an
    existing edge.
    """
    V, F = _k7_torus()
    assert not mesh_violations(F) and not boundary_directed_edges(F), "fixture is not a closed manifold"
    Fo = F[~(F == 0).any(1)]
    Fn, nf, nl = A.fill_holes(V, Fo, max_len=8)
    assert int(nf) == 0 and int(nl) == 1, "fixture should be unfillable without new vertices"
    for kw in ({}, {"dp_max": 3}):
        P2, F2, info = _close(V, Fo, **kw)
        _check_closed(V, Fo, P2, F2, f"k7 {kw}")
        assert info["n_steiner"] >= 1 and len(P2) == len(V) + info["n_steiner"], info
        assert np.allclose(P2[len(V)], V[1:].mean(0)), "Steiner vertex at the loop centroid"


def test_close_holes_many_loops_and_islands():
    V, F = torus(major_sections=96, minor_sections=40)
    ang = np.deg2rad([0.0, 90.0, 180.0, 270.0])
    centres = np.stack([0.7 * np.cos(ang), 0.7 * np.sin(ang), np.zeros(4)], 1)
    rm = np.zeros(len(F), bool)
    for c in centres[:3]:
        rm |= _patch(V, F, c, 0.06)
    d = np.linalg.norm(V[F] - centres[3], axis=2)
    rm |= (d.min(1) < 0.16) & (d.max(1) > 0.08)
    Fo = _manifold_fixture(F, rm)
    assert not mesh_violations(Fo), mesh_violations(Fo)
    lens = _loops(Fo)
    assert len(lens) >= 4, f"fixture loops {lens}"
    e = float(np.median(np.linalg.norm(V[F] - V[np.roll(F, -1, 1)], axis=2)))
    for kw in ({}, {"bridge_gap": 4.0 * e}, {"dp_max": 10}):
        P2, F2, info = _close(V, Fo, **kw)
        _check_closed(V, Fo, P2, F2, f"torus {kw}")
        assert info["n_loops"] <= len(lens)
        if "bridge_gap" in kw:
            assert info["n_bridges"] >= 1, f"island not bridged: {info}"


def test_close_holes_random_corruption():
    """
    Corrupted rings -> assemble -> close_holes is always closed, manifold and oriented (50
    seeds).
    """
    meshes = {"icosphere3": icosphere(3), "torus": torus(major_sections=32, minor_sections=14)}
    for name, (V, F) in meshes.items():
        rings0 = ref_one_rings(F, len(V))
        for seed in range(50):
            rng = np.random.default_rng(1000 + seed)
            p = 0.1 + 0.3 * rng.random()
            case = dict(p_drop=p) if seed % 2 == 0 else dict(p_drop=p / 2, p_rev=p / 2)
            rings = _corrupt(rings0, V, rng, **case)
            score = -rng.random(len(V)) * 5
            Fa, st = _assemble(len(V), rings, score, P=V)
            if len(Fa) == 0:
                continue
            P2, F2, info = _close(V, Fa, bridge_gap=2.0 * 0.05 if seed % 3 == 0 else None)
            _check_closed(V, Fa, P2, F2, f"{name} seed {seed} {case}")
            if seed % 5 == 0:
                ptr, idx = rings_to_csr(rings)
                out = A.assemble(len(V), ptr, idx, score, P=V, close="full")
                assert len(out) == 3, "close='full' returns (F, stats, P2)"
                Fc, stc, Pc = out
                assert np.array_equal(np.asarray(Fc), F2) if seed % 3 else True
                assert is_watertight_oriented(np.asarray(Fc)) and stc["watertight"]
                assert "closure" in stc and "watertight_raw" in stc


def test_close_holes_noop_on_closed():
    for name, (V, F) in _closed_meshes().items():
        P2, F2, info = _close(V, F)
        assert np.array_equal(F2, F) and np.allclose(P2, V), name
        assert info["n_loops"] == 0 and info["n_faces_added"] == 0 and info["added_area"] == 0.0


def test_close_holes_deterministic():
    V, F = icosphere(3)
    rng = np.random.default_rng(9)
    Fa, _ = _assemble(len(V), _corrupt(ref_one_rings(F, len(V)), V, rng, p_drop=0.3), P=V)
    a = _close(V, Fa, bridge_gap=0.1)
    b = _close(V, Fa, bridge_gap=0.1)
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0])


def test_close_holes_rejects_nonmanifold_input():
    from _common import bowtie_tets
    V, F = bowtie_tets()
    try:
        A.close_holes(V, F[1:])
    except ValueError:
        return
    raise AssertionError("non-manifold input must raise ValueError")


if __name__ == "__main__":
    run_tests(globals(), A)
