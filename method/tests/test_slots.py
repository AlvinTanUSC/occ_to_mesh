"""Tests for method/slots.py."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DEV_SHAPES, dev_item, load_module, run_tests, to_np, voxel_centres  # noqa: E402

S = load_module("method.slots")

try:
    import torch
    import torch.nn.functional as Fnn
except ImportError:  # pragma: no cover
    torch = None

SMALL = dict(base=8, levels=3, feat=16, k=4, emb=8)
OUT_KEYS = ("offset", "logit", "normal", "flag_logits", "emb", "phi")


def _net(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(SMALL)
    cfg.update(kw)
    net = S.SlotNet(**cfg)
    net.eval()
    return net


def _rand_input(B, R, seed=0):
    g = np.random.default_rng(seed)
    xs = [to_np(S.make_input(g.uniform(-0.1, 1.1, (R, R, R)).astype(np.float32))) for _ in range(B)]
    return torch.tensor(np.stack(xs))


def _rand_voxels(B, R, A, seed=0):
    g = np.random.default_rng(seed)
    vb = np.sort(g.integers(0, B, A))
    vi = g.integers(0, R, (A, 3))
    vi[0] = 0
    vi[-1] = R - 1
    return torch.tensor(vb, dtype=torch.int64), torch.tensor(vi, dtype=torch.int64)


def _fake_out(A, k, seed=0, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    off = 0.6 * torch.tanh(torch.randn(A, k, 3, generator=g))
    n = torch.randn(A, k, 3, generator=g)
    n = n / n.norm(dim=-1, keepdim=True)
    out = {"offset": off, "logit": torch.randn(A, k, generator=g) * 2, "normal": n,
           "flag_logits": torch.randn(A, k, 3, generator=g), "emb": torch.randn(A, k, 4, generator=g)}
    if requires_grad:
        for key in out:
            out[key] = out[key].clone().requires_grad_(True)
    return out


def _fake_tgt(A, k, seed=0, n_max=None):
    g = torch.Generator().manual_seed(seed + 1000)
    n_max = k if n_max is None else n_max
    off = torch.rand(A, k, 3, generator=g) - 0.5
    cnt = torch.randint(0, n_max + 1, (A,), generator=g)
    mask = torch.arange(k)[None] < cnt[:, None]
    for a in range(A):
        mask[a] = mask[a][torch.randperm(k, generator=g)]
    n = torch.randn(A, k, 3, generator=g)
    n = n / n.norm(dim=-1, keepdim=True)
    flag = torch.randint(0, 3, (A, k), generator=g)
    return off, mask, n, flag


def _ref_loss(out, toff, tmask, tn, tflag, lam_n=0.1, lam_f=0.1, lam_match=1.0):
    """Reference: per-voxel optimal assignment with scipy + the loss terms."""
    from scipy.optimize import linear_sum_assignment
    o = out["offset"].detach().double().numpy()
    s = out["logit"].detach().double().numpy()
    A, k = s.shape
    tof, tm = toff.double().numpy(), tmask.numpy()
    logsig = -np.logaddexp(0, -s)
    perm = -np.ones((A, k), np.int64)
    costs = np.zeros(A)
    for a in range(A):
        js = np.where(tm[a])[0]
        if len(js) == 0:
            continue
        C = ((o[a][:, None] - tof[a][js][None]) ** 2).sum(-1) - lam_match * logsig[a][:, None]
        ri, ci = linear_sum_assignment(C)
        perm[a, ri] = js[ci]
        costs[a] = C[ri, ci].sum()
    pairs = np.argwhere(perm >= 0)
    ai, pi = pairs[:, 0], pairs[:, 1]
    tj = perm[ai, pi]
    matched = (perm >= 0).astype(np.float64)
    exist = np.mean(np.logaddexp(0, -s) * matched + np.logaddexp(0, s) * (1 - matched))
    if len(pairs):
        pos = np.abs(o[ai, pi] - tof[ai, tj]).sum(-1).mean()
        nn_ = out["normal"].detach().double().numpy()
        normal = (1 - np.abs((nn_[ai, pi] * tn.double().numpy()[ai, tj]).sum(-1))).mean()
        fl = out["flag_logits"].detach().double().numpy()[ai, pi]
        lse = np.log(np.exp(fl).sum(-1))
        flag = (lse - fl[np.arange(len(fl)), tflag.numpy()[ai, tj]]).mean()
    else:
        pos = normal = flag = 0.0
    total = pos + exist + lam_n * normal + lam_f * flag
    return dict(total=total, pos=pos, exist=exist, normal=normal, flag=flag, perm=perm, costs=costs)


def _match_cost(out, toff, tmask, perm, lam_match=1.0):
    o = out["offset"].detach().double().numpy()
    s = out["logit"].detach().double().numpy()
    tof = toff.double().numpy()
    logsig = -np.logaddexp(0, -s)
    A = len(s)
    c = np.zeros(A)
    for a in range(A):
        for i in range(s.shape[1]):
            j = perm[a, i]
            if j >= 0:
                c[a] += ((o[a, i] - tof[a, j]) ** 2).sum() - lam_match * logsig[a, i]
    return c


def _check_perm(perm, tmask):
    perm, tm = to_np(perm), to_np(tmask)
    A, k = tm.shape
    assert perm.shape == (A, k), f"perm shape {perm.shape}"
    for a in range(A):
        p = perm[a][perm[a] >= 0]
        assert np.all(perm[a] >= -1)
        assert len(set(p.tolist())) == len(p), f"voxel {a}: a target matched twice {perm[a]}"
        assert set(p.tolist()) == set(np.where(tm[a])[0].tolist()), \
            f"voxel {a}: matched targets {sorted(p.tolist())} != valid targets {np.where(tm[a])[0].tolist()}"


def _f(x):
    return float(to_np(x))


def test_make_input_channels():
    R = 8
    occ = np.random.default_rng(0).uniform(-0.1, 1.15, (R, R, R)).astype(np.float32)
    x = to_np(S.make_input(occ))
    assert x.shape == (5, R, R, R) and x.dtype == np.float32, f"{x.shape} {x.dtype}"
    assert np.array_equal(x[0], occ), "channel 0 must be the unclipped occupancy"
    assert np.array_equal(x[1], np.clip(occ, 0, 1)), "channel 1 must be the occupancy clipped to [0, 1]"
    c = voxel_centres(R)
    assert np.allclose(x[2], c[:, None, None] * np.ones((1, R, R)), atol=1e-6), "channel 2 = x centre (axis i)"
    assert np.allclose(x[3], c[None, :, None] * np.ones((R, 1, R)), atol=1e-6), "channel 3 = y centre (axis j)"
    assert np.allclose(x[4], c[None, None, :] * np.ones((R, R, 1)), atol=1e-6), "channel 4 = z centre (axis k)"
    assert x[2:].min() > -1 and x[2:].max() < 1


def test_slotnet_shapes_and_ranges_mixed_batch():
    B, R, A = 2, 16, 60
    net = _net()
    x = _rand_input(B, R)
    vb, vi = _rand_voxels(B, R, A)
    assert (vb == 0).any() and (vb == 1).any()
    with torch.no_grad():
        out = net(x, vb, vi)
    for key in OUT_KEYS:
        assert key in out, f"missing output {key}"
    k = SMALL["k"]
    assert tuple(out["offset"].shape) == (A, k, 3)
    assert tuple(out["logit"].shape) == (A, k)
    assert tuple(out["normal"].shape) == (A, k, 3)
    assert tuple(out["flag_logits"].shape) == (A, k, 3)
    assert tuple(out["emb"].shape) == (A, k, SMALL["emb"])
    assert tuple(out["phi"].shape) == (B, SMALL["feat"], R, R, R), tuple(out["phi"].shape)
    for key in OUT_KEYS:
        assert torch.isfinite(out[key]).all(), f"non-finite {key}"
    assert out["offset"].abs().max() < 0.6, "offset must lie in (-0.6, 0.6)"
    assert torch.allclose(out["normal"].norm(dim=-1), torch.ones(A, k), atol=1e-4), "normals not unit"


def test_slotnet_head_empty_active_voxels():
    """An empty active band keeps the slot dimensions and the autograd graph."""
    net = _net()
    phi = torch.zeros((2, SMALL["feat"], 16, 16, 16), requires_grad=True)
    vb = torch.empty(0, dtype=torch.int64)
    vi = torch.empty((0, 3), dtype=torch.int64)
    out = net.head_forward(phi, vb, vi)
    shapes = {"offset": (0, SMALL["k"], 3), "logit": (0, SMALL["k"]),
              "normal": (0, SMALL["k"], 3), "flag_logits": (0, SMALL["k"], 3),
              "emb": (0, SMALL["k"], SMALL["emb"])}
    for key, shape in shapes.items():
        assert tuple(out[key].shape) == shape, (key, out[key].shape)
        assert out[key].device == phi.device and out[key].dtype == phi.dtype
    sum(value.sum() for value in out.values()).backward()
    assert phi.grad is not None and torch.isfinite(phi.grad).all()
    out["phi"] = phi
    predictions = S.extract_vertices(out, vb, vi, res=16)
    assert len(predictions) == 2, "empty batch elements must be preserved"
    for prediction in predictions:
        assert prediction["P"].shape == (0, 3) and prediction["exist"].shape == (0,)


def test_predict_vertices_empty_active_band():
    """Uniform fields produce cacheable empty predictions through the real inference path."""
    from tempfile import TemporaryDirectory
    from method.inference import predict_vertices

    net = _net()
    shapes = {"P": (0, 3), "normals": (0, 3), "exist": (0,), "sharp": (0, 3)}
    for value in (0.0, 1.0):
        occ = np.full((16, 16, 16), value, dtype=np.float32)
        prediction = predict_vertices(net, occ, torch.device("cpu"), res=16)
        assert prediction["n_active"] == 0 and prediction["n_normals_flipped"] == 0
        with TemporaryDirectory() as directory:
            path = os.path.join(directory, "empty.npz")
            np.savez_compressed(path, **{key: prediction[key].astype(np.float32) for key in shapes})
            with np.load(path) as cached:
                for key, shape in shapes.items():
                    assert cached[key].shape == shape, (key, cached[key].shape)
                    assert cached[key].dtype == np.float32


def test_slotnet_offset_bounded_extreme_input():
    net = _net(1)
    x = _rand_input(1, 16) * 1000
    vb, vi = _rand_voxels(1, 16, 20, seed=1)
    with torch.no_grad():
        out = net(x, vb, vi)
    assert out["offset"].abs().max() <= 0.6 + 1e-6
    assert torch.isfinite(out["normal"]).all() and torch.isfinite(out["logit"]).all()


def test_slotnet_voxel_order_equivariance():
    net = _net(2)
    x = _rand_input(2, 16, seed=2)
    vb, vi = _rand_voxels(2, 16, 40, seed=2)
    perm = torch.randperm(40, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        o1 = net(x, vb, vi)
        o2 = net(x, vb[perm], vi[perm])
    for key in ("offset", "logit", "normal", "flag_logits", "emb"):
        assert torch.allclose(o1[key][perm], o2[key], atol=1e-5), f"{key} depends on the active-voxel order"


def test_slotnet_batch_independence():
    net = _net(3)
    x = _rand_input(2, 16, seed=3)
    vb, vi = _rand_voxels(2, 16, 40, seed=3)
    with torch.no_grad():
        o1 = net(x, vb, vi)
        x2 = x.clone()
        x2[1, :2] = torch.rand_like(x2[1, :2])
        o2 = net(x2, vb, vi)
    m = vb == 0
    for key in ("offset", "logit", "emb"):
        assert torch.allclose(o1[key][m], o2[key][m], atol=1e-5), f"{key} of shape 0 depends on shape 1 (eval mode)"
    assert not torch.allclose(o1["logit"][~m], o2["logit"][~m]), "shape-1 outputs should change"


def test_slotnet_slots_distinct():
    """The learned slot-index embedding makes the k slots of one voxel differ."""
    net = _net(4)
    x = _rand_input(1, 16, seed=4)
    vb, vi = _rand_voxels(1, 16, 10, seed=4)
    with torch.no_grad():
        out = net(x, vb, vi)
    off = out["offset"]
    d = (off[:, :, None] - off[:, None, :]).abs().sum(-1)
    iu = torch.triu_indices(off.shape[1], off.shape[1], 1)
    assert (d[:, iu[0], iu[1]] > 1e-6).all(), "two slots of a voxel produce identical offsets"


def test_slotnet_backward_finite():
    torch.manual_seed(0)
    net = S.SlotNet(**SMALL)
    net.train()
    x = _rand_input(2, 16, seed=5)
    vb, vi = _rand_voxels(2, 16, 30, seed=5)
    out = net(x, vb, vi)
    loss = sum(out[k_].float().square().mean() for k_ in ("offset", "logit", "normal", "flag_logits", "emb"))
    loss.backward()
    n_grad = 0
    for name, p in net.named_parameters():
        if p.grad is not None:
            n_grad += 1
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    assert n_grad > 0


def test_slotnet_default_param_count():
    n = sum(p.numel() for p in S.SlotNet().parameters())
    assert 3e6 <= n <= 20e6, f"SlotNet default has {n / 1e6:.2f}M parameters (expected 3M-20M)"


def test_slotnet_real_shape_small_config():
    """make_input on a real dev grid (R = 64) -> SlotNet on its surface band."""
    item = dev_item(DEV_SHAPES[0])
    occ = item["occupancy"]
    x = torch.tensor(to_np(S.make_input(occ)))[None]
    band = np.argwhere((occ > 0.05) & (occ < 0.95))
    assert len(band) > 100
    vi = torch.tensor(band[:2000], dtype=torch.int64)
    vb = torch.zeros(len(vi), dtype=torch.int64)
    net = _net(5, levels=4)
    with torch.no_grad():
        out = net(x, vb, vi)
    assert tuple(out["offset"].shape) == (len(vi), 4, 3)
    assert tuple(out["phi"].shape) == (1, SMALL["feat"], 64, 64, 64)
    assert torch.isfinite(out["offset"]).all()


LOSS_KEYS = ("total", "pos", "exist", "normal", "flag", "perm")


def _loss(out, toff, tmask, tn, tflag, **kw):
    r = S.slot_loss(out, toff, tmask, tn, tflag, **kw)
    for key in LOSS_KEYS:
        assert key in r, f"slot_loss missing {key}"
    return r


def test_slot_loss_perfect_prediction():
    A, k = 30, 4
    toff, tmask, tn, tflag = _fake_tgt(A, k, seed=1)
    tmask[0] = False
    perm_true = torch.stack([torch.randperm(k, generator=torch.Generator().manual_seed(a)) for a in range(A)])
    off = torch.gather(toff, 1, perm_true[..., None].expand(-1, -1, 3))
    nrm = torch.gather(tn, 1, perm_true[..., None].expand(-1, -1, 3))
    m = torch.gather(tmask, 1, perm_true)
    fl = Fnn.one_hot(torch.gather(tflag, 1, perm_true), 3).float() * 30 - 15
    out = {"offset": off, "logit": torch.where(m, 20.0, -20.0), "normal": nrm, "flag_logits": fl,
           "emb": torch.zeros(A, k, 4)}
    r = _loss(out, toff, tmask, tn, tflag)
    assert abs(_f(r["pos"])) < 1e-6, f"pos {_f(r['pos'])} for a perfect prediction"
    assert abs(_f(r["normal"])) < 1e-5 and _f(r["flag"]) < 1e-5 and _f(r["exist"]) < 1e-5
    perm = to_np(r["perm"])
    _check_perm(perm, tmask)
    want = np.where(to_np(m), to_np(perm_true), -1)
    assert np.array_equal(perm, want), "perm does not map predictions to the targets they copy"


def test_slot_loss_matches_reference():
    for k, A, seed in ((4, 300, 0), (3, 100, 1), (5, 60, 2), (4, 50, 3)):
        out = _fake_out(A, k, seed=seed)
        tgt = _fake_tgt(A, k, seed=seed)
        lam = dict(lam_n=0.3, lam_f=0.2, lam_match=0.7) if seed == 3 else {}
        r = _loss(out, *tgt, **lam)
        ref = _ref_loss(out, *tgt, **lam)
        perm = to_np(r["perm"])
        _check_perm(perm, tgt[1])
        got_cost = _match_cost(out, tgt[0], tgt[1], perm, lam.get("lam_match", 1.0))
        bad = np.where(got_cost > ref["costs"] + 1e-5)[0]
        assert len(bad) == 0, f"k={k}: matching not optimal in {len(bad)} voxels (e.g. {got_cost[bad[0]]:.5f} > {ref['costs'][bad[0]]:.5f})"
        assert np.array_equal(perm, ref["perm"]), f"k={k}: perm differs from the optimal assignment"
        for key in ("total", "pos", "exist", "normal", "flag"):
            assert abs(_f(r[key]) - ref[key]) < 1e-4 * max(1, abs(ref[key])), \
                f"k={k} {key}: {_f(r[key]):.6f} vs reference {ref[key]:.6f}"


def test_slot_loss_permutation_invariance():
    A, k = 80, 4
    out = _fake_out(A, k, seed=4)
    toff, tmask, tn, tflag = _fake_tgt(A, k, seed=4)
    r0 = _loss(out, toff, tmask, tn, tflag)
    g = torch.Generator().manual_seed(5)
    pp = torch.stack([torch.randperm(k, generator=g) for _ in range(A)])
    out2 = {key: torch.gather(v, 1, pp.view(A, k, *([1] * (v.dim() - 2))).expand_as(v)) for key, v in out.items()}
    r1 = _loss(out2, toff, tmask, tn, tflag)
    tp = torch.stack([torch.randperm(k, generator=g) for _ in range(A)])
    t2 = (torch.gather(toff, 1, tp[..., None].expand(-1, -1, 3)), torch.gather(tmask, 1, tp),
          torch.gather(tn, 1, tp[..., None].expand(-1, -1, 3)), torch.gather(tflag, 1, tp))
    r2 = _loss(out, *t2)
    for key in ("total", "pos", "exist", "normal", "flag"):
        assert abs(_f(r0[key]) - _f(r1[key])) < 1e-5, f"{key} changes when predictions are permuted"
        assert abs(_f(r0[key]) - _f(r2[key])) < 1e-5, f"{key} changes when targets are permuted"
    p0, p1, p2 = to_np(r0["perm"]), to_np(r1["perm"]), to_np(r2["perm"])
    assert np.array_equal(p1, np.take_along_axis(p0, pp.numpy(), 1)), "perm not permuted with the predictions"
    inv = np.argsort(tp.numpy(), 1)
    want = np.where(p0 >= 0, np.take_along_axis(inv, np.maximum(p0, 0), 1), -1)
    assert np.array_equal(p2, want), "perm not relabelled with the targets"


def test_slot_loss_existence_term_steers_matching():
    toff = torch.zeros(1, 2, 3)
    tmask = torch.tensor([[True, False]])
    tn = torch.tensor([[[0, 0, 1.0], [0, 0, 1.0]]])
    tflag = torch.zeros(1, 2, dtype=torch.int64)
    out = {"offset": torch.tensor([[[0, 0, 0], [0.3, 0.3, 0.3]]]), "logit": torch.tensor([[-5.0, 5.0]]),
           "normal": tn.clone(), "flag_logits": torch.zeros(1, 2, 3), "emb": torch.zeros(1, 2, 4)}
    p = to_np(_loss(out, toff, tmask, tn, tflag, lam_match=1.0)["perm"])
    assert p.tolist() == [[-1, 0]], f"lam_match=1: cost 0.27+0.007 < 0+5.007, want [[-1, 0]], got {p.tolist()}"
    p = to_np(_loss(out, toff, tmask, tn, tflag, lam_match=0.0)["perm"])
    assert p.tolist() == [[0, -1]], f"lam_match=0: pure distance, want [[0, -1]], got {p.tolist()}"


def test_slot_loss_normal_sign_invariant():
    A, k = 40, 4
    out = _fake_out(A, k, seed=6)
    toff, tmask, tn, tflag = _fake_tgt(A, k, seed=6)
    a = _loss(out, toff, tmask, tn, tflag)
    b = _loss(out, toff, tmask, -tn, tflag)
    assert abs(_f(a["normal"]) - _f(b["normal"])) < 1e-6 and abs(_f(a["total"]) - _f(b["total"])) < 1e-6


def test_slot_loss_gradients_finite_and_empty():
    A, k = 50, 4
    out = _fake_out(A, k, seed=7, requires_grad=True)
    toff, tmask, tn, tflag = _fake_tgt(A, k, seed=7)
    tmask[:10] = False
    r = _loss(out, toff, tmask, tn, tflag)
    r["total"].backward()
    for key in ("offset", "logit", "normal", "flag_logits"):
        g = out[key].grad
        assert g is not None, f"no gradient into {key}"
        assert torch.isfinite(g).all(), f"non-finite gradient into {key}"
    assert out["offset"].grad.abs().sum() > 0
    out = _fake_out(A, k, seed=8, requires_grad=True)
    r = _loss(out, toff, torch.zeros(A, k, dtype=torch.bool), tn, tflag)
    for key in ("total", "pos", "exist", "normal", "flag"):
        assert np.isfinite(_f(r[key])), f"{key} not finite with no targets"
    assert np.all(to_np(r["perm"]) == -1)
    r["total"].backward()
    assert torch.isfinite(out["logit"].grad).all() and out["logit"].grad.abs().sum() > 0


def test_slot_loss_no_active_voxels():
    """
    A shape with an empty active band (A = 0): every loss term is 0, not NaN, and backward
    works.
    """
    k = 4
    out = _fake_out(0, k, seed=9, requires_grad=True)
    toff, tmask, tn, tflag = _fake_tgt(0, k, seed=9)
    r = _loss(out, toff, tmask, tn, tflag)
    for key in ("total", "pos", "exist", "normal", "flag"):
        assert _f(r[key]) == 0.0, f"{key} = {_f(r[key])} with no active voxels"
    r["total"].backward()
    assert out["logit"].grad is not None and out["logit"].grad.shape == (0, k)


def _ext_case():
    """
    2 shapes, res 16. Returns out, vox_b, vox_idx and expected (P, exist) per shape before
    merging.
    """
    res = 16
    h = 2.0 / res
    vox = torch.tensor([[3, 3, 3], [4, 3, 3], [8, 8, 8], [10, 2, 5], [3, 3, 3]], dtype=torch.int64)
    vb = torch.tensor([0, 0, 0, 0, 1], dtype=torch.int64)
    k = 2
    off = torch.zeros(5, k, 3)
    lg = torch.full((5, k), -6.0)
    off[0, 0] = torch.tensor([0.45, 0.0, 0.0]); lg[0, 0] = 2.0
    off[1, 0] = torch.tensor([-0.45, 0.0, 0.0]); lg[1, 0] = 0.5
    off[2, 0] = torch.tensor([-0.4, 0.1, 0.0]); lg[2, 0] = 3.0
    off[2, 1] = torch.tensor([0.4, 0.1, 0.0]); lg[2, 1] = 1.5
    off[3, 0] = torch.tensor([0.1, 0.2, -0.3]); lg[3, 0] = 1.0
    off[3, 1] = torch.tensor([0.1, -0.2, -0.3]); lg[3, 1] = -0.5
    off[4, 0] = torch.tensor([0.45, 0.0, 0.0]); lg[4, 0] = 2.0
    n = torch.zeros(5, k, 3); n[..., 2] = 1
    fl = torch.randn(5, k, 3, generator=torch.Generator().manual_seed(0))
    emb = torch.randn(5, k, 6, generator=torch.Generator().manual_seed(1))
    out = {"offset": off, "logit": lg, "normal": n, "flag_logits": fl, "emb": emb}
    cen = torch.tensor(voxel_centres(res), dtype=torch.float32)[vox]
    P = (cen[:, None] + off * h).numpy()
    p = torch.sigmoid(lg).numpy()
    return out, vb, vox, res, h, P, p


def _sorted_rows(X):
    X = np.asarray(X, np.float64)
    return X[np.lexsort(X.T[::-1])] if len(X) else X


def test_extract_vertices_threshold_no_merge():
    out, vb, vox, res, h, P, p = _ext_case()
    r = S.extract_vertices(out, vb, vox, res, tau=0.5, merge_dist=1e-9)
    assert isinstance(r, (list, tuple)) and len(r) == 2, f"want a list of 2 dicts, got {type(r)} len {len(r)}"
    for key in ("P", "normals", "exist", "sharp", "emb"):
        assert key in r[0], f"missing {key}"
    keep0 = [(0, 0), (1, 0), (2, 0), (2, 1), (3, 0)]
    want0 = np.array([P[a, s] for a, s in keep0])
    got0 = to_np(r[0]["P"])
    assert got0.shape == (5, 3), f"shape 0: {got0.shape[0]} vertices, want 5"
    assert np.allclose(_sorted_rows(got0), _sorted_rows(want0), atol=1e-5), "world positions = centre + offset * h"
    assert np.allclose(np.sort(to_np(r[0]["exist"]).ravel()), np.sort([p[a, s] for a, s in keep0]), atol=1e-5)
    sh = to_np(r[0]["sharp"])
    assert sh.shape == (5, 3) and np.allclose(sh.sum(1), 1, atol=1e-5) and sh.min() >= 0, "sharp must be a softmax"
    assert to_np(r[0]["emb"]).shape == (5, 6) and to_np(r[0]["normals"]).shape == (5, 3)
    for a, s in keep0:
        i = int(np.argmin(np.linalg.norm(got0 - P[a, s], axis=1)))
        assert np.allclose(sh[i], torch.softmax(out["flag_logits"][a, s], -1).numpy(), atol=1e-5)
        assert np.allclose(to_np(r[0]["emb"])[i], out["emb"][a, s].numpy(), atol=1e-5)
    assert to_np(r[1]["P"]).shape == (1, 3)
    r = S.extract_vertices(out, vb, vox, res, tau=0.85, merge_dist=1e-9)
    assert to_np(r[0]["P"]).shape[0] == 2, "tau=0.85 keeps p in {0.88, 0.95} only"


def test_extract_vertices_merge():
    out, vb, vox, res, h, P, p = _ext_case()
    r = S.extract_vertices(out, vb, vox, res, tau=0.5)
    got = to_np(r[0]["P"])
    assert got.shape[0] == 4, f"default merge (0.3 h) should merge the 0.1 h pair only: {got.shape[0]} vertices"
    w0, w1 = p[0, 0], p[1, 0]
    merged = (w0 * P[0, 0] + w1 * P[1, 0]) / (w0 + w1)
    d = np.linalg.norm(got - merged, axis=1).min()
    assert d < 1e-5, f"merged vertex not the existence-weighted mean (off by {d / h:.3f} h)"
    for a, s in [(2, 0), (2, 1), (3, 0)]:
        assert np.linalg.norm(got - P[a, s], axis=1).min() < 1e-5, f"unmerged slot ({a},{s}) moved"
    assert to_np(r[1]["P"]).shape[0] == 1, "vertices of different shapes must not be merged"
    r = S.extract_vertices(out, vb, vox, res, tau=0.5, merge_dist=0.9 * h)
    assert to_np(r[0]["P"]).shape[0] == 3, "merge_dist 0.9 h also merges the 0.8 h pair"


def _f1(pred, gt, r):
    out = S.vertex_f1(np.asarray(pred, np.float64), np.asarray(gt, np.float64), r)
    return tuple(_f(x) for x in out)


def test_vertex_f1_known_configs():
    gt = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    p, rcl, f = _f1(gt, gt, 0.1)
    assert (p, rcl, f) == (1.0, 1.0, 1.0), (p, rcl, f)
    pred = np.array([[0.05, 0, 0], [1, 0.05, 0], [5, 5, 5]])
    p, rcl, f = _f1(pred, gt, 0.1)
    assert np.allclose([p, rcl, f], [2 / 3, 1 / 2, 4 / 7]), (p, rcl, f)
    p, rcl, f = _f1([[0.02, 0, 0], [-0.02, 0, 0]], [[0, 0, 0]], 0.1)
    assert np.allclose([p, rcl, f], [0.5, 1.0, 2 / 3]), (p, rcl, f)
    assert _f1([[0.09, 0, 0]], [[0, 0, 0]], 0.1)[2] == 1.0
    assert _f1([[0.11, 0, 0]], [[0, 0, 0]], 0.1)[2] == 0.0


def test_vertex_f1_random_vs_bruteforce():
    """
    Random sparse configurations where greedy and optimal assignments coincide (no conflicts
    within 2r): count matches exactly.
    """
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 10, (200, 3))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(gt).query(gt, k=2)
    gt = gt[d[:, 1] > 0.5]
    n = len(gt)
    hit = rng.random(n) < 0.7
    pred = gt[hit] + rng.normal(0, 0.03, (hit.sum(), 3))
    pred = np.vstack([pred, rng.uniform(20, 30, (10, 3))])
    p, rcl, f = _f1(pred, gt, 0.15)
    tp = hit.sum()
    assert np.isclose(p, tp / len(pred)) and np.isclose(rcl, tp / n), (p, rcl, tp, len(pred), n)
    assert np.isclose(f, 2 * p * rcl / (p + rcl))


def test_match_slots_boundary_tolerance():
    """
    A target within boundary_tol of a voxel face may be matched by a free slot of the active
    neighbour across that face, when that is cheaper.
    """
    k = 4
    vox_idx = torch.tensor([[5, 5, 5], [6, 5, 5], [9, 9, 9]])
    vox_b = torch.zeros(3, dtype=torch.long)
    off = torch.full((3, k, 3), -0.5)
    logit = torch.full((3, k), -3.0)
    off[1, 2] = torch.tensor([-0.52, 0.1, -0.1])
    logit[1, 2] = 3.0
    out = {"offset": off.clone().requires_grad_(True), "logit": logit.clone().requires_grad_(True),
           "normal": torch.nn.functional.normalize(torch.ones(3, k, 3), dim=-1),
           "flag_logits": torch.zeros(3, k, 3)}
    toff = torch.zeros(3, k, 3)
    tmask = torch.zeros(3, k, dtype=torch.bool)
    toff[0, 0] = torch.tensor([0.45, 0.1, -0.1])
    tmask[0, 0] = True
    toff[2, 0] = torch.tensor([0.45, 0.0, 0.0])
    tmask[2, 0] = True
    tn = torch.zeros(3, k, 3)
    tn[..., 2] = 1.0
    tf = torch.zeros(3, k, dtype=torch.long)
    tf[0, 0] = 1
    L0 = S.slot_loss(out, toff, tmask, tn, tf)
    L1 = S.slot_loss(out, toff, tmask, tn, tf, boundary_tol=0.1, vox_b=vox_b, vox_idx=vox_idx)
    L2 = S.slot_loss(out, toff, tmask, tn, tf, boundary_tol=0.02, vox_b=vox_b, vox_idx=vox_idx)
    m0 = to_np(L0["perm"]) >= 0
    m1 = to_np(L1["matched"])
    assert m0[0].sum() == 1 and not m0[1].any(), "without tolerance the target is matched in its own voxel"
    assert int(L1["n_moved"]) == 1 and m1[1, 2] and not m1[0].any(), f"move not made: {m1}"
    assert m1[2].sum() == 1, "a target without an active neighbour stays in its voxel"
    assert int(L1["n_matched"]) == int(L0["n_matched"]), "a move keeps the number of matched targets"
    assert _f(L1["total"]) < _f(L0["total"]) and _f(L1["pos"]) < _f(L0["pos"])
    assert int(L2["n_moved"]) == 0 and np.array_equal(to_np(L2["matched"]), m0), "0.02 h tolerance: no move"
    L1["total"].backward()
    assert torch.isfinite(out["offset"].grad).all() and torch.isfinite(out["logit"].grad).all()
    assert float(out["offset"].grad[1, 2].abs().sum()) > 0, "the neighbour slot must receive the position loss"


if __name__ == "__main__":
    if torch is None and S:
        print("ERROR import torch: not installed")
        print("SUMMARY passed=0 failed=0 skipped=0 errors=1")
        sys.exit(2)
    run_tests(globals(), S)
