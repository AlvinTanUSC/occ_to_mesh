"""Tests for method/rings.py."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (E, L_MAX, M_CAND, fibonacci_sphere, icosphere, load_module, random_rotation,  # noqa: E402
                     ref_one_rings, rings_to_csr, run_tests, same_cycle, to_np)

R = load_module("method.rings")

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

SMALL = dict(d=32, heads=2, enc_layers=1, dec_layers=1)
M = M_CAND


def _knn_bruteforce(P, M):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")[:, :M]
    return order, np.take_along_axis(D, order, 1)


def _feat_np(P, N, idx, valid, e=E, **kw):
    f = to_np(R.local_features(P, N, idx, valid, e, **kw))
    return f


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(SMALL)
    cfg.update(kw)
    m = R.RingModel(**cfg)
    m.eval()
    return m


def _rand_batch(B, n_valid_min=8, seed=0, in_dim=14):
    g = np.random.default_rng(seed)
    feat = g.normal(size=(B, M + 1, in_dim)).astype(np.float32)
    valid = np.zeros((B, M), bool)
    for b in range(B):
        nv = g.integers(n_valid_min, M + 1)
        valid[b, :nv] = True
        g.shuffle(valid[b])
    feat[:, 1:][~valid] = 0
    return torch.tensor(feat), torch.tensor(valid)


def _rand_tgt_in(valid, T, seed=0):
    """START then T-1 distinct valid candidates per row."""
    g = np.random.default_rng(seed)
    v = to_np(valid)
    out = np.full((len(v), T), -1, np.int64)
    for b in range(len(v)):
        c = np.where(v[b])[0]
        seq = g.permutation(c)[:T - 1]
        assert len(seq) == T - 1
        out[b, 1:] = seq
    return torch.tensor(out)


def _seq_nll(model, feat, valid, seq):
    """Teacher-forced NLL of (seq..., STOP) for one sample (feat (M+1, D), valid (M,))."""
    tgt_in = torch.tensor([[-1] + list(seq)], dtype=torch.int64)
    with torch.no_grad():
        lg = model(feat[None], valid[None], tgt_in)[0]
    lp = torch.log_softmax(lg.double(), -1)
    tgt = list(seq) + [M]
    return float(-sum(lp[t, tgt[t]] for t in range(len(tgt))))


def _pad_rings(rings, L=L_MAX):
    rl = np.full((len(rings), L), -1, np.int64)
    for b, r in enumerate(rings):
        rl[b, :len(r)] = r
    return torch.tensor(rl), torch.tensor([len(r) for r in rings], dtype=torch.int64)


def _sphere_cloud(n=400, seed=0):
    P, N = fibonacci_sphere(n, radius=0.5)
    rng = np.random.default_rng(seed)
    P = P + 0.002 * rng.normal(size=P.shape)
    return P, N


def test_candidates_match_bruteforce():
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, (300, 3))
    idx, valid = R.candidates(P, M=M)
    idx, valid = to_np(idx), to_np(valid)
    assert idx.dtype == np.int64 and valid.dtype == np.bool_, f"{idx.dtype} {valid.dtype}"
    assert idx.shape == (300, M) and valid.shape == (300, M)
    assert valid.all()
    assert not np.any(idx == np.arange(300)[:, None]), "candidates must exclude the point itself"
    ref, dref = _knn_bruteforce(P, M)
    assert np.array_equal(idx, ref), "not the M nearest other points in distance order"
    d = np.linalg.norm(P[idx] - P[:, None], axis=2)
    assert np.all(np.diff(d, axis=1) >= -1e-12)


def test_candidates_radius():
    rng = np.random.default_rng(1)
    P = rng.uniform(-1, 1, (400, 3))
    r = 0.25
    idx, valid = R.candidates(P, M=M, radius=r)
    idx, valid = to_np(idx), to_np(valid)
    ref, dref = _knn_bruteforce(P, M)
    want = dref <= r
    assert np.array_equal(valid, want), f"{np.sum(valid != want)} validity mismatches"
    assert np.array_equal(idx[valid], ref[want]), "valid candidates differ from the brute force"
    assert (~valid).sum() > 0 and valid.sum() > 0, "fixture should have both"


def test_candidates_padding_few_points():
    P = np.random.default_rng(2).uniform(-1, 1, (5, 3))
    idx, valid = R.candidates(P, M=M)
    idx, valid = to_np(idx), to_np(valid)
    assert idx.shape == (5, M) and valid.shape == (5, M)
    assert np.all(valid.sum(1) == 4), valid.sum(1)
    assert np.all(valid[:, :4]) and not valid[:, 4:].any(), "padding must come after the real candidates"
    assert np.all(idx[:, 4:] == 0), "padding must use idx 0"
    for i in range(5):
        assert set(idx[i, :4].tolist()) == set(range(5)) - {i}


def test_candidates_duplicate_points():
    """
    Self is excluded by index, not by distance: a duplicate is a valid candidate at distance 0.
    """
    rng = np.random.default_rng(3)
    P = rng.uniform(-1, 1, (50, 3))
    P[1] = P[0]
    idx, valid = R.candidates(P, M=8)
    idx = to_np(idx)
    assert idx[0, 0] == 1 and idx[1, 0] == 0, f"{idx[0, :3]}, {idx[1, :3]}"
    assert not np.any(idx == np.arange(50)[:, None])


def test_local_features_shape_and_structure():
    P, N = _sphere_cloud(400)
    idx, valid = R.candidates(P, M=M, radius=0.15)
    idx, valid = to_np(idx), to_np(valid)
    assert (~valid).any() and valid.any()
    f = _feat_np(P, N, idx, valid)
    assert f.shape == (len(P), M + 1, 14) and f.dtype == np.float32, f"{f.shape} {f.dtype}"
    assert np.isfinite(f).all()
    assert np.all(f[:, 1:][~valid] == 0), "invalid tokens must be all zeros"
    c = f[:, 0]
    assert np.allclose(c[:, 0:4], 0) and np.allclose(c[:, 5], 0), "centre token: zero offset/distance/angle"
    assert np.allclose(c[:, 6], 1, atol=1e-5) and np.allclose(c[:, 7:10], [0, 0, 1], atol=1e-5)
    assert np.allclose(c[:, 10], 1) and np.allclose(c[:, 11:14], [1, 0, 0]), "centre exist/sharp defaults"
    t = f[:, 1:][valid]
    d_true = np.linalg.norm(P[idx] - P[:, None], axis=2)[valid] / E
    assert np.allclose(t[:, 3], d_true, rtol=1e-4), "distance / e"
    assert np.allclose(np.linalg.norm(t[:, 0:3], axis=1), t[:, 3], rtol=1e-4), "|local offset| == distance"
    n_dot = np.einsum("ij,ij->i", N[idx][valid], np.repeat(N[:, None], M, 1)[valid])
    assert np.allclose(t[:, 6], n_dot, atol=1e-5), "n_j . n_v"
    assert np.allclose(np.linalg.norm(t[:, 7:10], axis=1), 1, atol=1e-5), "n_j in local frame is unit"
    assert np.allclose(t[:, 9], t[:, 6], atol=1e-5), "local z of n_j must equal n_j . n_v (z = n_v)"
    tang = np.linalg.norm(t[:, 0:2], axis=1)
    ok = tang > 1e-3
    assert np.allclose(t[ok, 4] ** 2 + t[ok, 5] ** 2, 1, atol=1e-4), "cos^2 + sin^2 = 1"
    assert np.allclose(t[ok, 4], t[ok, 0] / tang[ok], atol=1e-4) and \
        np.allclose(t[ok, 5], t[ok, 1] / tang[ok], atol=1e-4), "angle must be atan2(local y, local x)"
    assert np.allclose(t[:, 10], 1) and np.allclose(t[:, 11:14], [1, 0, 0]), "exist/sharp defaults"
    first = valid[:, 0]
    assert np.allclose(f[first, 1, 1], 0, atol=1e-5) and np.all(f[first, 1, 0] > 0)
    assert np.allclose(f[first, 1, 4], 1, atol=1e-5) and np.allclose(f[first, 1, 5], 0, atol=1e-5)


def test_local_features_known_values():
    e = 0.1
    P = np.array([[0, 0, 0], [0.5 * e, 0, 0], [0, e, 0], [e, 0, 0.5 * e], [-e, -e, 0]], float)
    N = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
    idx = np.array([[1, 2, 3, 4]], np.int64)
    valid = np.ones((1, 4), bool)
    ex = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    sh = np.array([[1, 0, 0], [0.2, 0.7, 0.1], [0, 0, 1], [0.5, 0.5, 0], [0.3, 0.3, 0.4]], float)
    f = _feat_np(P, N, np.vstack([idx, np.zeros((4, 4), np.int64)]),
                 np.vstack([valid, np.zeros((4, 4), bool)]), e, exist=ex, sharp=sh)[0]
    want = {
        1: dict(off=[0.5, 0, 0], d=0.5, cs=[1, 0], nd=1, nl=[0, 0, 1]),
        2: dict(off=[0, 1, 0], d=1, cs=[0, 1], nd=0, nl=[0, 1, 0]),
        3: dict(off=[1, 0, 0.5], d=math.sqrt(1.25), cs=[1, 0], nd=0, nl=[1, 0, 0]),
        4: dict(off=[-1, -1, 0], d=math.sqrt(2), cs=[-1 / math.sqrt(2), -1 / math.sqrt(2)], nd=-1, nl=[0, 0, -1]),
    }
    for tok, w in want.items():
        got = f[tok]
        exp = np.array(w["off"] + [w["d"]] + w["cs"] + [w["nd"]] + w["nl"] + [ex[tok]] + list(sh[tok]))
        assert np.allclose(got, exp, atol=1e-5), f"token {tok}: got {np.round(got, 4)}, want {np.round(exp, 4)}"
    assert np.allclose(f[0, 10:14], [0.9, 1, 0, 0]), f"centre exist/sharp {f[0, 10:14]}"


def test_local_features_rigid_invariance():
    P, N = _sphere_cloud(300, seed=1)
    rng = np.random.default_rng(5)
    Rm, t = random_rotation(rng), rng.normal(size=3)
    idx, valid = R.candidates(P, M=M, radius=0.2)
    f1 = _feat_np(P, N, to_np(idx), to_np(valid))
    P2, N2 = P @ Rm.T + t, N @ Rm.T
    idx2, valid2 = R.candidates(P2, M=M, radius=0.2)
    assert np.array_equal(to_np(idx), to_np(idx2)) and np.array_equal(to_np(valid), to_np(valid2))
    f2 = _feat_np(P2, N2, to_np(idx2), to_np(valid2))
    err = np.abs(f1 - f2).max()
    assert err < 2e-4, f"features change under a rigid motion (max err {err:.3g})"


def test_local_features_point_order_invariance():
    P, N = _sphere_cloud(300, seed=2)
    perm = np.random.default_rng(6).permutation(len(P))
    idx, valid = R.candidates(P, M=M, radius=0.2)
    f1 = _feat_np(P, N, to_np(idx), to_np(valid))
    idx2, valid2 = R.candidates(P[perm], M=M, radius=0.2)
    f2 = _feat_np(P[perm], N[perm], to_np(idx2), to_np(valid2))
    err = np.abs(f1[perm] - f2).max()
    assert err < 1e-5, f"features depend on the input point order (max err {err:.3g})"


def _ico_setup():
    V, F = icosphere(2)
    rings = ref_one_rings(F, len(V))
    ptr, ridx = rings_to_csr(rings)
    idx, valid = R.candidates(V, M=M)
    return V, rings, ptr, ridx, to_np(idx), to_np(valid)


def test_ring_targets_maps_rings():
    V, rings, ptr, ridx, idx, valid = _ico_setup()
    centers = np.arange(len(V))
    rl, ln, ok = (to_np(x) for x in R.ring_targets(ptr, ridx, centers, idx, valid))
    assert rl.shape == (len(V), L_MAX) and rl.dtype == np.int64, f"{rl.shape} {rl.dtype}"
    assert ln.dtype == np.int64 and ok.dtype == np.bool_
    assert ok.all(), f"{(~ok).sum()} icosphere rings not representable with M=24"
    for b, v in enumerate(centers):
        m = len(rings[v])
        assert ln[b] == m
        assert np.all(rl[b, m:] == -1), "padding must be -1"
        assert list(idx[v, rl[b, :m]]) == rings[v], f"vertex {v}: mapped ring differs"


def test_ring_targets_subset_and_flags():
    V, rings, ptr, ridx, idx, valid = _ico_setup()
    rings = [list(r) for r in rings]
    rings[7] = []
    ptr, ridx = rings_to_csr(rings)
    valid = valid.copy()
    slot = int(np.where(idx[5] == rings[5][2])[0][0])
    valid[5, slot] = False
    centers = np.array([9, 5, 7, 3], np.int64)
    rl, ln, ok = (to_np(x) for x in R.ring_targets(ptr, ridx, centers, idx, valid))
    assert rl.shape == (4, L_MAX)
    assert ok.tolist() == [True, False, True, True], ok
    assert ln[2] == 0 and np.all(rl[2] == -1), "empty ring -> ring_len 0, all -1"
    assert list(idx[9, rl[0, :ln[0]]]) == rings[9] and list(idx[3, rl[3, :ln[3]]]) == rings[3]


def test_ring_targets_length_limit():
    def fan(m):
        th = np.linspace(0, 2 * np.pi, m, endpoint=False)
        P = np.vstack([[0, 0, 0], np.stack([np.cos(th), np.sin(th), 0 * th], 1) * 0.05,
                       np.random.default_rng(0).uniform(1, 2, (12, 3))])
        rings = [list(range(1, m + 1))] + [[] for _ in range(len(P) - 1)]
        ptr, ridx = rings_to_csr(rings)
        idx, valid = R.candidates(P, M=M)
        return R.ring_targets(ptr, ridx, np.array([0]), to_np(idx), to_np(valid))
    rl, ln, ok = (to_np(x) for x in fan(12))
    assert ok[0] and ln[0] == 12, "a ring of length L = 12 is allowed"
    rl, ln, ok = (to_np(x) for x in fan(13))
    assert not ok[0], "a ring longer than L = 12 must be flagged"


def test_ring_model_shapes_and_masks():
    model = _model()
    B, T = 16, 8
    feat, valid = _rand_batch(B, n_valid_min=8)
    tgt_in = _rand_tgt_in(valid, T)
    with torch.no_grad():
        lg = model(feat, valid, tgt_in)
    assert tuple(lg.shape) == (B, T, M + 1), tuple(lg.shape)
    lg = lg.numpy()
    v = valid.numpy()
    ti = tgt_in.numpy()
    neg = np.isneginf(lg)
    assert not np.isnan(lg).any() and not np.isposinf(lg).any()
    for b in range(B):
        for t in range(T):
            chosen = set(ti[b, 1:t + 1].tolist())
            for j in range(M):
                should = (not v[b, j]) or (j in chosen)
                assert neg[b, t, j] == should, \
                    f"b{b} t{t} cand {j}: masked={neg[b, t, j]}, want {should} (valid={v[b, j]}, chosen={j in chosen})"
            want_stop = 1 <= t < 3
            assert neg[b, t, M] == want_stop, f"STOP at t={t}: masked={neg[b, t, M]}, want {want_stop}"


def test_ring_model_causal():
    model = _model(1)
    feat, valid = _rand_batch(8, n_valid_min=12, seed=1)
    a = _rand_tgt_in(valid, 9, seed=1)
    b = a.clone()
    b[:, 5:] = _rand_tgt_in(valid, 9, seed=2)[:, 5:]
    with torch.no_grad():
        la, lb = model(feat, valid, a), model(feat, valid, b)
    fa, fb = la[:, :5], lb[:, :5]
    fin = torch.isfinite(fa)
    assert torch.equal(fin, torch.isfinite(fb))
    assert torch.allclose(fa[fin], fb[fin], atol=1e-5), "logits at step t depend on tokens after t-1"


def test_ring_model_permutation_equivariance():
    model = _model(2)
    B, T = 8, 7
    feat, valid = _rand_batch(B, n_valid_min=10, seed=3)
    tgt_in = _rand_tgt_in(valid, T, seed=3)
    pi = torch.tensor(np.random.default_rng(4).permutation(M))
    inv = torch.argsort(pi)
    feat2 = feat.clone()
    feat2[:, 1:] = feat[:, 1:][:, pi]
    valid2 = valid[:, pi]
    tgt2 = tgt_in.clone()
    m = tgt_in >= 0
    tgt2[m] = inv[tgt_in[m]]
    with torch.no_grad():
        l1 = model(feat, valid, tgt_in)
        l2 = model(feat2, valid2, tgt2)
    want = torch.cat([l1[..., :M][..., pi], l1[..., M:]], -1)
    fin = torch.isfinite(want)
    assert torch.equal(fin, torch.isfinite(l2)), "masks not equivariant"
    err = (want[fin] - l2[fin]).abs().max().item()
    assert err < 1e-4, f"logits not permutation equivariant (max err {err:.3g})"


def test_ring_model_batch_independence():
    model = _model(3)
    feat, valid = _rand_batch(6, seed=5)
    tgt = _rand_tgt_in(valid, 6, seed=5)
    with torch.no_grad():
        l1 = model(feat, valid, tgt)
        feat2 = feat.clone()
        feat2[1:] += torch.randn_like(feat2[1:])
        l2 = model(feat2, valid, tgt)
    fin = torch.isfinite(l1[0])
    assert torch.allclose(l1[0][fin], l2[0][fin], atol=1e-5), "sample 0 depends on other samples"


def test_ring_model_extra_dim_and_backward():
    torch.manual_seed(0)
    model = R.RingModel(**SMALL, extra_dim=6)
    model.train()
    feat, valid = _rand_batch(4, seed=6, in_dim=20)
    tgt = _rand_tgt_in(valid, 5, seed=6)
    lg = model(feat, valid, tgt)
    assert tuple(lg.shape) == (4, 5, M + 1)
    loss = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg)).square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None), "non-finite gradients"


def test_ring_model_default_param_count():
    n = sum(p.numel() for p in R.RingModel().parameters())
    assert 0.5e6 <= n <= 3e6, f"RingModel default has {n / 1e6:.2f}M parameters (expected 0.5M-3M)"


def _nll_batch(seed=0):
    feat, valid = _rand_batch(6, n_valid_min=14, seed=seed)
    g = np.random.default_rng(seed)
    rings = []
    for b, m in enumerate([0, 3, 4, 5, 7, 12]):
        c = np.where(valid[b].numpy())[0]
        rings.append(g.permutation(c)[:m].tolist())
    return feat, valid, rings


def test_ring_nll_matches_min_over_rotations():
    model = _model(4)
    feat, valid, rings = _nll_batch(0)
    rl, ln = _pad_rings(rings)
    with torch.no_grad():
        nll = R.ring_nll(model, feat, valid, rl, ln)
    assert tuple(nll.shape) == (6,), tuple(nll.shape)
    nll = nll.double().numpy()
    for b, r in enumerate(rings):
        if r:
            want = min(_seq_nll(model, feat[b], valid[b], r[c:] + r[:c]) for c in range(len(r)))
        else:
            want = _seq_nll(model, feat[b], valid[b], [])
        assert abs(nll[b] - want) < 1e-4 * max(1, abs(want)), f"sample {b} (len {len(r)}): {nll[b]:.5f} vs {want:.5f}"


def test_ring_nll_rotation_invariance():
    model = _model(5)
    feat, valid, rings = _nll_batch(1)
    rl, ln = _pad_rings(rings)
    rot = [r[2:] + r[:2] if r else r for r in rings]
    rl2, ln2 = _pad_rings(rot)
    with torch.no_grad():
        a = R.ring_nll(model, feat, valid, rl, ln)
        b = R.ring_nll(model, feat, valid, rl2, ln2)
    assert torch.allclose(a, b, atol=1e-5), f"{a} vs {b}"
    rev = [r[::-1] for r in rings]
    rl3, ln3 = _pad_rings(rev)
    with torch.no_grad():
        c = R.ring_nll(model, feat, valid, rl3, ln3)
    assert not torch.allclose(a[1:], c[1:], atol=1e-6), "reversed rings should not be equivalent"


def test_ring_nll_empty_ring_is_stop_at_0():
    model = _model(6)
    feat, valid = _rand_batch(3, seed=7)
    rl, ln = _pad_rings([[], [], []])
    with torch.no_grad():
        nll = R.ring_nll(model, feat, valid, rl, ln)
        lg = model(feat, valid, torch.full((3, 1), -1, dtype=torch.int64))
    want = -torch.log_softmax(lg[:, 0].double(), -1)[:, M]
    assert torch.allclose(nll.double(), want, atol=1e-5), f"{nll} vs {want}"


_OVERFIT = {}


def _overfit():
    """Train a small model on 4 fixed rings; cached for the decode tests."""
    if "m" in _OVERFIT:
        return _OVERFIT["m"]
    torch.manual_seed(0)
    model = R.RingModel(d=64, heads=4, enc_layers=2, dec_layers=2)
    feat, valid = _rand_batch(4, n_valid_min=12, seed=11)
    g = np.random.default_rng(11)
    rings = [g.permutation(np.where(valid[b].numpy())[0])[:m].tolist() for b, m in enumerate([4, 5, 6, 7])]
    rl, ln = _pad_rings(rings)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    model.train()
    hist = []
    for step in range(300):
        loss = R.ring_nll(model, feat, valid, rl, ln).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    model.eval()
    with torch.no_grad():
        final = R.ring_nll(model, feat, valid, rl, ln)
    _OVERFIT["m"] = (model, feat, valid, rings, hist, final)
    return _OVERFIT["m"]


def test_ring_nll_overfit_single_batch():
    model, feat, valid, rings, hist, final = _overfit()
    assert np.isfinite(hist).all(), "non-finite loss during training"
    assert final.max().item() < 0.1, \
        f"NLL after 300 steps: {final.numpy().round(3)} (start {hist[0]:.2f}); should approach 0"


def test_ring_nll_gradients_finite():
    torch.manual_seed(0)
    model = R.RingModel(**SMALL)
    feat, valid, rings = _nll_batch(2)
    rl, ln = _pad_rings(rings)
    R.ring_nll(model, feat, valid, rl, ln).sum().backward()
    for n_, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {n_}"


def _check_decoded(rl, ln, lp, valid, max_len):
    rl, ln, lp, v = to_np(rl), to_np(ln), to_np(lp), to_np(valid)
    B = len(v)
    assert rl.shape == (B, max_len), f"ring_local shape {rl.shape}, want {(B, max_len)}"
    assert ln.shape == (B,) and lp.shape == (B,)
    assert np.isfinite(lp).all() and np.all(lp <= 1e-6), "logp must be finite and <= 0"
    for b in range(B):
        m = int(ln[b])
        assert m == 0 or 3 <= m <= max_len, f"row {b}: ring length {m}"
        r = rl[b, :m]
        assert len(set(r.tolist())) == m, f"row {b}: repeated candidates {r}"
        assert np.all((r >= 0) & (r < M)) and v[b, r].all(), f"row {b}: invalid candidate chosen {r}"
        assert np.all(rl[b, m:] == -1), f"row {b}: padding must be -1"
    return rl, ln, lp


def test_decode_valid_rings():
    model = _model(7)
    feat, valid = _rand_batch(64, n_valid_min=3, seed=8)
    with torch.no_grad():
        out = R.decode(model, feat, valid, max_len=12, beam=1)
    _check_decoded(*out, valid, 12)
    with torch.no_grad():
        out = R.decode(model, feat, valid, max_len=6, beam=1)
    _check_decoded(*out, valid, 6)


def test_decode_too_few_candidates():
    """Fewer than 3 valid candidates: the only valid output is the empty ring."""
    model = _model(8)
    feat, valid = _rand_batch(4, seed=9)
    valid[:] = False
    valid[0, :2] = True
    valid[1, 5] = True
    feat[:, 1:][~valid] = 0
    for beam in (1, 3):
        with torch.no_grad():
            rl, ln, lp = _check_decoded(*R.decode(model, feat, valid, max_len=12, beam=beam), valid, 12)
        assert np.all(ln == 0), f"beam={beam}: lengths {ln}"


def test_decode_greedy_is_argmax_with_consistent_logp():
    model, feat0, valid0, rings, _, _ = _overfit()
    f2, v2 = _rand_batch(12, n_valid_min=6, seed=10)
    feat, valid = torch.cat([feat0, f2]), torch.cat([valid0, v2])
    with torch.no_grad():
        rl, ln, lp = _check_decoded(*R.decode(model, feat, valid, max_len=12, beam=1), valid, 12)
    for b in range(len(feat)):
        m = int(ln[b])
        seq = rl[b, :m].tolist()
        tgt_in = torch.tensor([[-1] + seq], dtype=torch.int64)
        with torch.no_grad():
            lg = model(feat[b:b + 1], valid[b:b + 1], tgt_in)[0]
        lps = torch.log_softmax(lg.double(), -1)
        steps = seq + ([M] if m < 12 else [])
        for t, tok in enumerate(steps):
            assert int(torch.argmax(lg[t])) == tok, f"row {b} step {t}: greedy chose {tok}, argmax {int(torch.argmax(lg[t]))}"
        if m < 12:
            want = float(sum(lps[t, tok] for t, tok in enumerate(steps)))
            assert abs(lp[b] - want) < 1e-3, f"row {b}: logp {lp[b]:.5f}, recomputed {want:.5f}"


def test_decode_recovers_overfit_rings():
    model, feat, valid, rings, _, _ = _overfit()
    with torch.no_grad():
        rl, ln, lp = _check_decoded(*R.decode(model, feat, valid, max_len=12, beam=1), valid, 12)
    for b, r in enumerate(rings):
        got = rl[b, :ln[b]].tolist()
        assert same_cycle(r, got), f"sample {b}: decoded {got}, trained on {r} (up to rotation)"


def test_decode_wide_beam_is_exact():
    """A beam wide enough to keep every prefix is exhaustive."""
    import itertools
    model = _model(10)
    feat, valid = _rand_batch(6, seed=14)
    valid[:] = False
    for b in range(6):
        valid[b, np.random.default_rng(b).choice(M, 4, replace=False)] = True
    feat[:, 1:][~valid] = 0
    with torch.no_grad():
        rl, ln, lp = _check_decoded(*R.decode(model, feat, valid, max_len=4, beam=24), valid, 4)
        _, _, g = _check_decoded(*R.decode(model, feat, valid, max_len=4, beam=1), valid, 4)
    for b in range(6):
        c = np.where(valid[b].numpy())[0].tolist()
        tgt_seqs = [[]] + [list(p) for m in (3, 4) for p in itertools.permutations(c, m)]
        best = -np.inf
        for seq in tgt_seqs:
            tgt_in = torch.tensor([[-1] + seq], dtype=torch.int64)
            with torch.no_grad():
                lps = torch.log_softmax(model(feat[b:b + 1], valid[b:b + 1], tgt_in)[0].double(), -1)
            steps = seq + ([M] if len(seq) < 4 else [])
            best = max(best, float(sum(lps[t, tok] for t, tok in enumerate(steps))))
        assert abs(lp[b] - best) < 1e-3, f"row {b}: wide beam logp {lp[b]:.4f}, exhaustive best {best:.4f}"
        assert g[b] <= best + 1e-4, f"row {b}: greedy logp {g[b]:.4f} above the exhaustive best {best:.4f}"


def test_decode_beam_vs_greedy():
    """Beam search (width 4) should rarely be worse than greedy."""
    model, feat0, valid0, rings, _, _ = _overfit()
    f2, v2 = _rand_batch(60, n_valid_min=6, seed=12)
    feat, valid = torch.cat([feat0, f2]), torch.cat([valid0, v2])
    with torch.no_grad():
        _, _, g = _check_decoded(*R.decode(model, feat, valid, max_len=12, beam=1), valid, 12)
        rl, ln, bm = _check_decoded(*R.decode(model, feat, valid, max_len=12, beam=4), valid, 12)
    n0 = len(feat0)
    assert np.all(bm[:n0] >= g[:n0] - 1e-4), f"beam {bm[:n0]} < greedy {g[:n0]} on overfit samples"
    for b, r in enumerate(rings):
        assert same_cycle(r, rl[b, :ln[b]].tolist()), f"beam decode lost overfit ring {b}"
    frac = np.mean(bm[n0:] >= g[n0:] - 1e-4)
    assert frac >= 0.8, f"beam logp >= greedy in only {frac:.0%} of random rows"


def test_decode_deterministic():
    model = _model(9)
    feat, valid = _rand_batch(16, seed=13)
    with torch.no_grad():
        a = R.decode(model, feat, valid, max_len=12, beam=2)
        b = R.decode(model, feat, valid, max_len=12, beam=2)
    for x, y in zip(a, b):
        assert np.array_equal(to_np(x), to_np(y))


def _hexagon(rot=None, zig=0.0, n=6):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z = zig * (-1.0) ** np.arange(n)
    P = np.vstack([[0, 0, 0], np.stack([np.cos(th), np.sin(th), z], 1)])
    N = np.tile([0.0, 0, 1], (n + 1, 1))
    if rot is not None:
        P, N = P @ rot.T + 0.3, N @ rot.T
    return P, N


def _total_angle(P, n, c, ring):
    a = np.cross(n, [1, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    d = P[ring] - P[c]
    ang = np.arctan2(d @ b, d @ a)
    inc = np.diff(np.append(ang, ang[0]))
    return float(np.sum((inc + np.pi) % (2 * np.pi) - np.pi))


def test_winding_ok():
    rot = random_rotation(np.random.default_rng(3))
    for rm, zig in ((None, 0.0), (rot, 0.0), (None, 0.3), (rot, 0.3)):
        P, N = _hexagon(rm, zig)
        ccw = np.arange(1, 7)
        assert bool(R.winding_ok(P, N, 0, ccw)), f"CCW ring rejected (rot={rm is not None}, zig={zig})"
        assert bool(R.winding_ok(P, N, 0, np.roll(ccw, 3))), "start point must not matter"
        assert not R.winding_ok(P, N, 0, ccw[::-1]), "clockwise ring accepted"
        assert not R.winding_ok(P, N, 0, np.roll(ccw[::-1], 2)), "clockwise ring (rotated) accepted"
        half = np.array([1, 2, 3])
        assert not R.winding_ok(P, N, 0, half), "ring not enclosing the centre accepted"
        assert not R.winding_ok(P, -N, 0, ccw), "CCW ring around the flipped normal accepted"
        P8, N8 = _hexagon(rm, zig, n=8)
        scr = np.array([1, 3, 5, 7, 2, 4, 6, 8])
        assert abs(_total_angle(P8, N8[0], 0, scr) - 4 * np.pi) < 1e-6
        assert not R.winding_ok(P8, N8, 0, scr), "ring winding twice accepted"
    P, N = _hexagon(n=8)
    P[1:] *= np.random.default_rng(0).uniform(0.5, 1.5, (8, 1))
    assert bool(R.winding_ok(P, N, 0, np.arange(1, 9)))


def test_perturb_vertices():
    rng = np.random.default_rng(0)
    V = rng.uniform(-1, 1, (20000, 3))
    Nn = rng.normal(size=V.shape)
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    V0 = V.copy()
    sigma = 0.1 * E
    a = to_np(R.perturb_vertices(V, Nn, sigma, seed=1))
    b = to_np(R.perturb_vertices(V, Nn, sigma, seed=1))
    c = to_np(R.perturb_vertices(V, Nn, sigma, seed=2))
    assert np.array_equal(V, V0), "input modified in place"
    assert a.shape == V.shape
    assert np.array_equal(a, b), "same seed must give the same output"
    assert not np.allclose(a, c), "different seeds must differ"
    d = a - V
    std = d.std(0)
    assert np.all(np.abs(std / sigma - 1) < 0.05), f"per-axis std {std / sigma} x sigma"
    assert np.all(np.abs(d.mean(0)) < 0.05 * sigma)
    dn = np.einsum("ij,ij->i", d, Nn)
    assert abs(dn.std() / sigma - 1) < 0.05, "noise along the normal must also have std sigma"


def test_winding_partial_ring():
    """Rejected rings give their longest run of consecutive CCW triangles as an open fan."""
    th = np.deg2rad([0.0, 45.0, 90.0, 135.0])
    rad = np.array([1.0, 0.8, 1.1, 0.9])
    P = np.vstack([[0, 0, 0], np.stack([rad * np.cos(th), rad * np.sin(th), np.zeros(4)], 1)])
    N = np.tile([0.0, 0, 1], (5, 1))
    for shift in range(4):
        ring = np.roll(np.arange(1, 5), shift)[None]
        ok, rs, rl = R.winding_ok_batch(P, N, np.array([0]), ring, np.array([4]), return_partial=True)
        assert not ok[0]
        fan = [int(ring[0, (int(rs[0]) + i) % 4]) for i in range(int(rl[0]) + 1)]
        assert fan == [1, 2, 3, 4], f"shift {shift}: open fan {fan} (start {rs[0]}, len {rl[0]})"
    P8, N8 = _hexagon(n=8)
    scr = np.array([[1, 3, 5, 7, 2, 4, 6, 8]])
    ok, rs, rl = R.winding_ok_batch(P8, N8, np.array([0]), scr, np.array([8]), return_partial=True)
    assert not ok[0] and 2 <= int(rl[0]) <= 7
    fan = [int(scr[0, (int(rs[0]) + i) % 8]) for i in range(int(rl[0]) + 1)]
    ang = np.arctan2(P8[fan, 1], P8[fan, 0])
    inc = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    assert np.all(inc > 0) and inc.sum() < 2 * np.pi, f"open fan {fan} winds {inc.sum():.2f}"
    P6, N6 = _hexagon()
    ok, rs, rl = R.winding_ok_batch(P6, N6, np.array([0, 0]), np.array([np.arange(6, 0, -1), np.arange(1, 7)]),
                                    np.array([6, 6]), return_partial=True)
    assert list(ok) == [False, True] and int(rl[0]) == 0 and int(rl[1]) == 6 and int(rs[1]) == 0


def test_decode_with_prefix():
    model = _model(21)
    feat, valid = _rand_batch(24, n_valid_min=8, seed=22)
    g = np.random.default_rng(23)
    plen = np.array([0, 1, 2, 4] * 6)
    pref = np.full((24, 6), -1, np.int64)
    for b in range(24):
        c = g.permutation(np.where(valid[b].numpy())[0])
        pref[b, :plen[b]] = c[:plen[b]]
    with torch.no_grad():
        rl, ln, lp = R.decode_with_prefix(model, feat, valid, torch.tensor(pref), torch.tensor(plen), max_len=12)
        rl0, ln0, lp0 = R.decode(model, feat, valid, max_len=12)
    rl, ln, lp = _check_decoded(rl, ln, lp, valid, 12)
    for b in range(24):
        p = int(plen[b])
        assert rl[b, :p].tolist() == pref[b, :p].tolist(), f"row {b}: prefix not reproduced"
        if p:
            assert int(ln[b]) >= max(p, 3), f"row {b}: STOP before length 3 after a prefix ({ln[b]})"
        else:
            assert int(ln[b]) == int(to_np(ln0)[b]) and np.array_equal(rl[b], to_np(rl0)[b]), \
                "empty prefix must equal greedy decoding"
        m = int(ln[b])
        if m < 12:
            want = -_seq_nll(model, feat[b], valid[b], rl[b, :m].tolist())
            assert abs(lp[b] - want) < 1e-3, f"row {b}: logp {lp[b]:.4f} vs {want:.4f}"


def test_insert_spurious():
    V, F = icosphere(2)
    N = V / np.linalg.norm(V, axis=1, keepdims=True)
    V2, N2, sp = (to_np(x) for x in R.insert_spurious(V, N, 0.1, E, seed=3))
    V3, _, _ = (to_np(x) for x in R.insert_spurious(V, N, 0.1, E, seed=3))
    assert np.array_equal(V2, V3), "not deterministic"
    s = int(round(0.1 * len(V)))
    assert len(V2) == len(V) + s and sp.sum() == s and not sp[:len(V)].any()
    assert np.array_equal(V2[:len(V)], V), "originals must come first, unchanged"
    from scipy.spatial import cKDTree
    d, _ = cKDTree(V).query(V2[sp])
    assert d.max() < 2.0 * E, f"spurious points too far from the surface: {d.max() / E:.2f} e"


def _carried_faces(ptr, idx):
    rings = [list(map(int, idx[ptr[v]:ptr[v + 1]])) for v in range(len(ptr) - 1)]
    s = set()
    for v, r in enumerate(rings):
        for i in range(len(r)):
            a, b, c = v, r[i], r[(i + 1) % len(r)]
            m = min(a, b, c)
            s.add((a, b, c) if a == m else ((b, c, a) if b == m else (c, a, b)))
    return np.array(sorted(s), np.int64).reshape(-1, 3), rings


def test_carry_rings_identity():
    from _common import torus as _torus
    for V, F in (icosphere(3), _torus()):
        ptr, idx, ok = (to_np(x) for x in R.carry_rings(V, V, F, 0.5 * E))
        assert ok.all()
        gt = ref_one_rings(F, len(V))
        got = [list(map(int, idx[ptr[v]:ptr[v + 1]])) for v in range(len(V))]
        assert all(same_cycle(a, b) for a, b in zip(gt, got)), "P_pred = V_gt must give the GT rings"
        perm = np.random.default_rng(0).permutation(len(V))
        ptr, idx, ok = (to_np(x) for x in R.carry_rings(V[perm], V, F, 0.5 * E))
        inv = np.argsort(perm)
        got = [list(map(int, idx[ptr[p]:ptr[p + 1]])) for p in range(len(V))]
        assert all(same_cycle([int(inv[x]) for x in gt[perm[p]]], got[p]) for p in range(len(V)))


def test_carry_rings_missing_and_spurious():
    from _common import boundary_directed_edges, mesh_violations
    V, F = icosphere(3)
    N = V / np.linalg.norm(V, axis=1, keepdims=True)
    rng = np.random.default_rng(4)
    keep = np.ones(len(V), bool)
    keep[rng.choice(len(V), 25, replace=False)] = False
    Pp = V[keep] + rng.normal(0, 0.05 * E, (keep.sum(), 3))
    Pp, Np_, sp = (to_np(x) for x in R.insert_spurious(Pp, N[keep], 0.05, E, seed=5))
    ptr, idx, ok = (to_np(x) for x in R.carry_rings(Pp, V, F, 0.25 * E))
    lens = np.diff(ptr)
    assert ptr.dtype == np.int64 and len(ptr) == len(Pp) + 1
    assert int((lens == 0).sum()) == int(sp.sum()), f"{(lens == 0).sum()} empty rings, {sp.sum()} spurious"
    assert (lens[sp] == 0).mean() >= 0.9 and ok[lens == 0].all(), "unmatched predictions get empty, valid rings"
    assert ok.mean() > 0.95 and (lens[ok & (lens > 0)] >= 3).all()
    Fc, rings = _carried_faces(ptr, np.where(np.repeat(ok, lens), idx, -1))
    if ok.all():
        assert not mesh_violations(Fc) and not boundary_directed_edges(Fc), "carried rings are not a closed mesh"
        used = {x for r in rings for x in r}
        assert all(lens[x] > 0 for x in used), "a ring refers to a prediction without a ring"


def test_redecode_rim_refreshes_ring_closed():
    """Reassembly uses the new open/closed flags after each boundary re-decode."""
    from unittest.mock import patch
    import method.inference as inference

    P = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    n = len(P)
    F = np.array([[0, 1, 2]], dtype=np.int64)
    rings = np.full((n, 12), -1, dtype=np.int64)
    lens = np.full(n, 3, dtype=np.int64)
    logp = np.zeros(n)
    keep = np.ones(n, dtype=bool)
    flags = [np.array([False, True, True, True]), np.ones(n, dtype=bool),
             np.array([True, False, True, True])]
    packed = []
    received = []

    def pack(*args, **kwargs):
        closed = flags[len(packed)].copy()
        packed.append(closed)
        return np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int32), logp, closed, keep, {}

    def assemble(*args, **kwargs):
        received.append(kwargs["ring_closed"].copy())
        return F, {"watertight": False}

    pv = {"P": P, "normals": np.tile([0., 0., 1.], (n, 1)), "exist": np.ones(n),
          "sharp": np.zeros((n, 3)), "n_active": 1, "n_normals_flipped": 0}
    with patch.object(inference, "predict_vertices", return_value=pv), \
            patch.object(inference, "decode_rings", return_value=(rings, lens, logp)), \
            patch.object(inference, "pack_rings", side_effect=pack), \
            patch.object(inference, "assemble", side_effect=assemble), \
            patch.object(inference, "redecode_rim", return_value=(rings, lens, keep, 1)):
        inference.reconstruct(None, None, None, torch.device("cpu"),
                              {"close_holes": "fill8", "partial_rings": True, "redecode_rim": 2})
    assert len(received) == 3
    for expected, actual in zip(flags, received):
        assert np.array_equal(actual, expected), "reassembly used stale open/closed-ring flags"


if __name__ == "__main__":
    if torch is None and R:
        print("ERROR import torch: not installed")
        print("SUMMARY passed=0 failed=0 skipped=0 errors=1")
        sys.exit(2)
    run_tests(globals(), R)
