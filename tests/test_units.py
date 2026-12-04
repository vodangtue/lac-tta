"""Unit checks that need no data: python tests/test_units.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd, torch, torch.nn as nn
from lac import data as D, method as M, streams as S
from lac.metrics import stream_metrics
import run

torch.manual_seed(0)
src = D.build_model(6, "resnet18", pretrained=False).eval()
bns = [m for m in src.modules() if isinstance(m, nn.BatchNorm2d)]
E1 = [torch.randn(6, b.num_features) * 0.5 for b in bns]; E2 = [e ** 2 + torch.rand_like(e) + 0.1 for e in E1]
xs = [torch.rand(8, 3, 64, 64) * (0.5 + 0.05 * t) for t in range(4)]

# the output pass never touches the stored state
A = {k: M.LAC(src, E1, E2, out_p=k) for k in ("em", "mean", "uniform", "state")}
for x in xs:
    outs = {k: m(x) for k, m in A.items()}
    for k in A:
        for la, lb in zip(A["em"].bns, A[k].bns): assert torch.equal(la.a, lb.a) and torch.equal(la.b, lb.b)
    assert all(torch.allclose(o.exp().sum(1), torch.ones(8), atol=1e-5) for o in outs.values())   # normalized
print("state independent of the output pass; outputs normalized: ok")

# out_p="uniform" and state_p="uniform" really use uniform proportions
m = M.LAC(src, E1, E2, state_p="uniform", out_p="uniform"); seen = []
orig = M.LACBN.batch_code
def spy(self, x): seen.append(self.ctl.p.clone()); return orig(self, x)
M.LACBN.batch_code = spy; m(xs[0]); M.LACBN.batch_code = orig
assert all(torch.allclose(p, torch.full((6,), 1 / 6)) for p in seen)
print("uniform proportions in both passes: ok")

# spec parsing
assert run.parse_spec("lac:em_iters=3,n0=4,prior=0,state_p=em,amax=4") == ("lac", dict(em_iters=3, n0=4, prior=False, state_p="em", amax=4.0))
run.make_method("lac:em_iters=3", src, (E1, E2))(xs[0])
print("spec parsing: ok")

# return error: none on D1, real returns on S1; exact batch counts
lab = np.repeat(np.arange(45), 140)
for name, expect_nan in (("D1", True), ("S1", False)):
    st = S.STREAMS[name]
    log = pd.DataFrame([dict(step=i, round=r, domain=d, batch=b, n=len(ix), correct=len(ix) // 2) for i, (r, d, b, ix, _) in enumerate(S.batches(st, lab, 0))])
    assert np.isnan(stream_metrics(log)["err_return"]) == expect_nan
assert S.n_batches(S.STREAMS["D3"], lab) == 550
print("return error and batch counts: ok")

# label-correlation sweep: Dirichlet ordering keeps the images, and its label correlation lies between i.i.d. and sorted
dom = np.array(["ucm"] * 3000 + ["pnet"] * 3000); lab2 = np.tile(np.repeat(np.arange(15), 200), 2)
def classes_per_batch(name):
    st = S.STREAMS[name]; B = list(S.batches(st, lab2, 0, dom))
    assert len(B) == S.n_batches(st, lab2, dom)
    return np.mean([len(np.unique(lab2[ix])) for _, _, _, ix, _ in B]), sorted(np.concatenate([ix for _, _, _, ix, _ in B[:len(B) // st.rounds]]).tolist())
c = [classes_per_batch(n) for n in ("X3", "X-dir0.01", "X-dir0.1", "X-dir0.3", "X1")]
assert all(a[0] < b[0] for a, b in zip(c, c[1:])), [x[0] for x in c]
assert c[2][1] == c[4][1]                      # same images per round as the i.i.d. stream
# MemBN / alpha-BN run and keep the output shape
from lac import baselines as BLs
for m in (BLs.MemBN(src), BLs.AlphaBN(src)): assert m(xs[0]).shape == (xs[0].shape[0], src[1].fc.out_features)
print("Dirichlet ordering, MemBN, alpha-BN: ok")

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_audit.py')).read())

# diagnostics: oracle LAC uses the true proportions only through set_labels; EMA-BN with eta = 1 (n0 = 0) equals BN-Adapt in its first batch
from lac.diagnostics import OracleLAC, EMABN
_o = run.make_method("lac_oracle:oracle=both", src, (E1, E2)); _y = torch.randint(0, src[1].fc.out_features, (xs[0].shape[0],))
_o.set_labels(_y); _out = _o(xs[0]); assert _out.shape[0] == xs[0].shape[0] and torch.isfinite(_out).all()
try: _o(xs[0]); raise AssertionError("oracle ran without labels")
except AssertionError as e: assert "without labels" in str(e)
_e = EMABN(src, n0=0); _b = run.make_method("bn", src, None)
assert torch.allclose(_e(xs[0]).exp(), _b(xs[0]).float().softmax(1), atol=2e-3), "EMA-BN first batch != BN-Adapt"
print("diagnostics (oracle LAC, EMA-BN): ok")
_l = run.make_method("lac_log", src, (E1, E2)); _r = run.make_method("lac", src, (E1, E2))
for _i, _x in enumerate(xs):
    _l.set_batch_info(0, 'd', _i)
    _yy = torch.randint(0, src[1].fc.out_features, (_x.shape[0],)); _l.set_labels(_yy)
    assert torch.allclose(_l(_x), _r(_x), atol=1e-5), "lac_log changes LAC's output"
assert set(_l.diag) >= {"state_dloga", "state_db", "state_clip", "out_dloga", "out_db", "out_clip", "stored_loga", "stored_b", "p_tv_state", "p_tv_out", "drift_inst_loga", "disp_true_b", "drift_stored_loga"}, _l.diag
assert all(np.isfinite(_l.diag[k]) for k in ("drift_inst_loga", "disp_stored_b", "p_tv_state")), _l.diag
print("lac_log = lac, with code statistics:", {k: round(v, 3) for k, v in _l.diag.items()})

# runner checks (registry, specs, float32 fallback, fail-closed summary): tests/test_runner_*.py, each in a fresh namespace
import glob as _glob, runpy as _runpy
for _f in sorted(_glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_runner_*.py"))): _runpy.run_path(_f, run_name="__main__")
