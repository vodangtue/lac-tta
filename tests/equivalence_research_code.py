# Equivalence of this repository with the research code used for the paper (CPU, synthetic inputs).
# Needs the research code (rsltta*.py, modal_decisive.py) on RESEARCH_DIR; not needed to use the repository.
#   RESEARCH_DIR=/path/to/research_code python tests/equivalence_research_code.py
# B (streams): only the image selection is compared (round, batch index, image indices, domain). The corruption seeds of
# the batches were changed by design in the audit (stream-specific seeds, lac/streams.py), and RV's corrupted visits use
# the validation corruption v_cloud_shadow instead of the research code's haze: for those visits the dataset part of the
# domain and the images are compared, not the corruption name.
import os, sys, tempfile, numpy as np, torch, torch.nn as nn
for _s in (sys.stdout, sys.stderr):   # the research code prints Vietnamese text (Windows consoles default to cp1252)
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError: pass
sys.path.insert(0, os.environ["RESEARCH_DIR"]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rsltta as R, rsltta_decisive, rsltta_unitta, rsltta_final
import rsltta_lac as LC, rsltta_lac4 as L4
import modal_decisive as MD
from lac import corruptions as Cc, streams as Ss, method as Mm, data as Dd
torch.manual_seed(0)
_OUT = tempfile.mkdtemp(prefix="eqout_")
R.init(dict(MD.build_cfg(), OUT_DIR=_OUT, USE_AMP=False))
# ---- A: corruptions
x = torch.rand(3, 3, 64, 64); bad = []
for name in Cc.CORRUPTIONS:
    for seed in (0, 12345, 987654321):
        a = R.corrupt(x, name, 5, seed); b = Cc.corrupt(x, name, 5, seed)
        if not torch.equal(a, b): bad.append((name, seed, (a - b).abs().max().item()))
for d in ["real:ucm", "real:pnet+haze"]:
    assert torch.equal(R.corrupt(x, d, 5, 7), Cc.corrupt(x, d, 5, 7))
print("A corruptions: mismatches", bad)
# ---- B: streams
rng = np.random.default_rng(1)
lab_test = torch.as_tensor(rng.permutation(np.repeat(np.arange(45), 140))); lab_val = torch.as_tensor(rng.permutation(np.repeat(np.arange(45), 140)))
real_keys = {"ucm": 1900, "aid": 300, "pnet": 4200, "opt31": 1860, "whu19": 689}
real_lab = torch.as_tensor(np.concatenate([rng.integers(0, 45, n) for n in real_keys.values()]))
real_dom = np.concatenate([[k] * n for k, n in real_keys.items()])
MAP = {"S1": "S1_iid_bs64", "S3": "S3_sorted_bs64", "S4": "S4_sorted_bs16", "D1": "D1_stationary_iid_bs64", "D2": "D2_stationary_sorted_bs64",
       "D3": "D3_fixed5_iid_bs64", "D4-i": "D4_swap_iid_bs64", "D4-s64": "D4_swap_sorted_bs64", "D4-s16": "D4_swap_sorted_bs16",
       "X1": "X1_real_iid_bs64", "X3": "X3_real_sorted_bs64", "X4": "X4_real_sorted_bs16",
       "V1L": "V1L_iid_bs64", "V3": "V3_sorted_bs64", "V4": "V4_sorted_bs16", "V5": "V5_stationary_iid_bs64", "RV": "RV_realval_sorted_bs16"}
for short, long in MAP.items():
    R.apply_scenario(long); st = Ss.STREAMS[short]
    if st.real:   # clean code: pool contains only the datasets of the stream (offsets differ from the research cache)
        R.TEST_Y, R.TEST_DOM = real_lab, real_dom
        keep = np.isin(real_dom, st.real); labels = real_lab.numpy()[keep]; dom = real_dom[keep]; pos = np.where(keep)[0]
    else:
        R.TEST_Y, R.VAL_Y = lab_test, lab_val; labels = (lab_val if st.split == "val" else lab_test).numpy(); dom = None; pos = None
    A = [(r, d, b, idx.cpu().numpy()) for r, d, b, idx, s in R.stream(seed=2)]
    B = list(Ss.batches(st, labels, 2, dom))

    def same_domain(da, db):
        if short == "RV" and db.endswith("+v_cloud_shadow"): return da == db.replace("+v_cloud_shadow", "+haze")
        return da == db

    ok = len(A) == len(B) and all(a[0] == b[0] and same_domain(a[1], b[1]) and a[2] == b[2] and
                                  np.array_equal(a[3], b[3] if pos is None else pos[b[3]]) for a, b in zip(A, B))
    print(f"B stream {short}: {len(A)} batches, identical image selection={ok}"); assert ok, short
# ---- C: LAC method vs LACMem4(router none)
src = Dd.build_model(10, "resnet18", pretrained=False).eval()
bns = [m for m in src.modules() if isinstance(m, nn.BatchNorm2d)]
E1 = [torch.randn(10, b.num_features) * 0.5 for b in bns]; E2 = [e ** 2 + torch.rand_like(e) + 0.1 for e in E1]
LC.ensure_cstats = lambda: (E1, E2, "x")
VARIANTS = {"lac4-none-tr100-a4-w1-x2": {}, "lac4-none-tr100-a4-w0.75-x2": dict(w=0.75), "lac4-none-mean-a0-w1-x2": dict(out_p="state"),
            "lac4-none-mean-a0-w0-x2": dict(w=0, out_p="state"), "lac4-none-tr100-a4-w1-x2-np": dict(prior=False),
            "lac4-none-tr100-a4-w1-x4": dict(amax=4.0), "lac4-none-tr100-a4-w1-x1.5": dict(amax=1.5),
            "lac4-none-em-a4-w1-x4": dict(state_p="em", out_p="state", amax=4.0)}
for name, kw in VARIANTS.items():
    torch.manual_seed(1); old = L4.LACMem4(src, **L4.parse_lac4(name)); new = Mm.LAC(src, E1, E2, **kw); md = 0.0
    for t in range(25):
        xb = torch.rand(8 if t % 3 else 16, 3, 64, 64) * (0.5 + 0.02 * t)
        a, b = old(xb), new(xb); a = a - torch.logsumexp(a, 1, keepdim=True)   # research code returned unnormalized log-scores
        md = max(md, (a - b).abs().max().item())
    print(f"C {name}: max |log p diff| over 25 batches = {md:.2e}"); assert md < 1e-5, name
# ---- D: class statistics
R.CFG.update(DATA_SOURCE="fake", IMG_SIZE=64, NUM_WORKERS=0); R.TRAIN = R.FakeSplit(400, 10, 1); R.C = 10
o1, o2 = LC.compute_cstats(src, per_class=7)
n1, n2 = Mm.class_stats(src, Dd.loader(R.TRAIN, Dd.tf_eval(64), 128, False, 0, "cpu"), 10, torch.device("cpu"), per_class=7)
_dd = max((a - b).abs().max().item() for a, b in zip(o1 + o2, n1 + n2))
print(f"D class stats max diff: {_dd:.2e}"); assert _dd < 1e-5
# ---- E: MemBN and alpha-BN vs the research code
import rsltta_decisive as RD
from lac import baselines as BLs
for bs in (64, 16):
    R.CFG["BATCH_SIZE"] = bs
    old_m, new_m = RD.MemBN(src), BLs.MemBN(src); old_a, new_a = R.AlphaBNMethod(src), BLs.AlphaBN(src); md = 0.0
    for t in range(30):
        xb = torch.rand(bs if t % 7 else bs // 2, 3, 64, 64) * (0.4 + 0.03 * t) + (0.3 if t > 15 else 0.0)
        a, b = old_m(xb), new_m(xb); md = max(md, (a.log_softmax(1) - b).abs().max().item())
        a, b = old_a(xb), new_a(xb); md = max(md, (a.log_softmax(1) - b).abs().max().item())
    print(f"E MemBN / alpha-BN bs{bs}: max |log p diff| = {md:.2e}, MemBN resets {old_m.n_switches} vs {new_m.ctrl.n_resets}")
    assert md < 1e-5 and old_m.n_switches == new_m.ctrl.n_resets
import shutil; shutil.rmtree(_OUT, True)
print("equivalence with the research code: B streams (image selection), C LAC, D class moments, E MemBN / alpha-BN: ok")
