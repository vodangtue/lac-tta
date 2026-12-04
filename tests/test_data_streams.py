# Stream seeding and corruption RNG checks (audit 2026-12-01). Run: python tests/test_data_streams.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from lac import streams as S, corruptions as C

# synthetic pools: RESISC45-like split (45 classes x 140) and a real-image pool with every real dataset key
LAB = np.repeat(np.arange(45), 140)
_n = dict(ucm=1900, pnet=4200, opt31=1860, whu19=689, clrs=3000, rsd46=2400, rsicb=2200, resisc=3000)
DOM = np.concatenate([[k] * v for k, v in _n.items()])
LABX = np.random.default_rng(0).integers(0, 45, len(DOM))
def pool(st): return (LABX, DOM) if st.real else (LAB, None)


# (i) no two streams share any batch seed (seeds 0..2), and no batch seed equals a per-image seed
owner, img_seeds = {}, set()
for sid, st in S.STREAMS.items():
    L, D = pool(st)
    for seed in range(3):
        for r, d, b, idx, bs, iseeds in S.batches_with_seeds(st, L, seed, D):
            assert owner.setdefault(bs, (sid, seed, r, d, b)) == (sid, seed, r, d, b), f"batch seed {bs} shared: {owner[bs]} and {(sid, seed, r, d, b)}"
            if iseeds is not None: img_seeds.update(iseeds)
assert not img_seeds & set(owner), "a per-image seed equals a batch seed"
assert len(owner) > 50_000, len(owner)
print(f"(i) {len(owner)} batch seeds of {len(S.STREAMS)} streams x 3 seeds, all distinct; {len(img_seeds)} per-image seeds disjoint: ok")

# the stream id is resolved from STREAMS; an unregistered stream needs an explicit sid
assert S.stream_id(S.STREAMS["RV"]) == "RV"
_tmp = S.Stream(domains=("haze",), rounds=1, n_per_domain=10, notes="unregistered")
try: next(S.batches(_tmp, LAB, 0)); raise AssertionError("unregistered stream accepted")
except KeyError: pass
assert next(S.batches(_tmp, LAB, 0, sid="tmp"))[4] == S.batch_seed("tmp", 0, 0, 0, 0)
# seeds are stable constants (BLAKE2b, not Python's salted hash): fixed values guard against accidental changes
assert S.batch_seed("S1", 0, 0, 0, 0) == S._seed_hash("batch", "S1", 0, 0, 0, 0) and 0 <= S.batch_seed("S1", 0, 0, 0, 0) < 2 ** 63 - 1
import subprocess
_cmd = "from lac import streams as S; print(S.batch_seed('X4', 1, 2, 3, 4), S.image_seeds('XC', 1, 2, 3, [5])[0])"
_outs = {subprocess.run([sys.executable, "-c", _cmd], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=h),
                        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout for h in ("1", "2")}
assert len(_outs) == 1 and _outs.pop().split() == [str(S.batch_seed("X4", 1, 2, 3, 4)), str(S.image_seeds("XC", 1, 2, 3, [5])[0])]
print("stream ids and seeds independent of PYTHONHASHSEED: ok")


# (ii) all orderings of a sweep family contain the same images with the same per-image seeds in every visit
def visit_seeds(name, seed):
    st = S.STREAMS[name]; L, D = pool(st); out = {}
    for r, d, b, idx, bs, iseeds in S.batches_with_seeds(st, L, seed, D):
        assert iseeds is not None and len(iseeds) == len(idx)
        for i, s_ in zip(idx, iseeds): out[(r, d, int(i))] = s_
    return out
for fam, names in S.SWEEP_STREAMS.items():
    for seed in range(3):
        ref = visit_seeds(names[0], seed)
        for n in names[1:]: assert visit_seeds(n, seed) == ref, f"{n} seed {seed}: images or per-image seeds differ from {names[0]}"
assert not set(visit_seeds("XC-iid", 0).values()) & set(visit_seeds("HC-iid", 0).values()), "XC and HC share per-image seeds"
assert visit_seeds("XC-iid", 0) != visit_seeds("XC-iid", 1)
print("(ii) XC / HC: identical images and per-image seeds in every ordering (seeds 0-2), families disjoint: ok")


# same image sets per visit for streams that differ only in ordering / batch size
def visit_sets(name, seed=1):
    st = S.STREAMS[name]; L, D = pool(st); out = {}
    for r, d, b, idx, bs in S.batches(st, L, seed, D): out.setdefault((r, d), []).extend(int(i) for i in idx)
    return {k: sorted(v) for k, v in out.items()}
for grp in (("S1", "S3", "S4"), ("X1", "X3", "X4", "XC-iid", "XC-sorted", "X-dir0.1"), ("D1", "D2"), ("H1", "H3", "H4"), ("V3", "V4")):
    ref = visit_sets(grp[0])
    for n in grp[1:]: assert visit_sets(n) == ref, f"{n}: image sets per visit differ from {grp[0]}"
print("same image sets per visit: S1/S3/S4, X1/X3/X4 (+XC, X-dir), D1/D2, H1/H3/H4, V3/V4: ok")

# D3 / D4 facts stated in the stream notes (RESISC45 test split: 684 images of the five D3 classes)
_perm = np.random.default_rng(12345).permutation(45)
_cnt = {int(c): n for c, n in zip(_perm[:5], (130, 127, 151, 146, 130))}   # class counts of the real test split
_lab_te = np.concatenate([np.full(_cnt.get(c, 140), c) for c in range(45)])
_v = {}
for r, d, b, ix, _ in S.batches(S.STREAMS["D3"], _lab_te, 0): _v.setdefault((r, d), []).append(len(ix))
assert all(sum(v) == 684 and len(v) == 11 for v in _v.values()) and len(_v) == 50
assert S.n_batches(S.STREAMS["D4-i"], LAB) == 6 * 10 * 16
print("D3 visit = all 684 images of its 5 classes (11 batches): ok")


# (iii) validation streams use no test corruption (RV used the test corruption haze before the audit)
def corruption_of(d): return d[5:].partition("+")[2] or None if d.startswith("real:") else d
for n in S.VAL_STREAMS:
    cs = {corruption_of(d) for d in S.STREAMS[n].domains} - {None}
    assert cs and not cs & set(C.TEST_CORRUPTIONS) and cs <= set(C.VAL_CORRUPTIONS), (n, cs)
    assert not set(S.STREAMS[n].real) & {"ucm", "pnet", "clrs", "rsd46", "rsicb"}, n
assert {corruption_of(d) for d in S.STREAMS["RV"].domains} == {None, "v_cloud_shadow"}
assert S.STREAMS["RV"].real == ("opt31", "whu19")   # image pool (before corruption) unchanged: pool key opt31+whu19
for n in S.TEST_STREAMS:
    cs = {corruption_of(d) for d in S.STREAMS[n].domains} - {None}
    assert not cs & set(C.VAL_CORRUPTIONS), n
print("(iii) validation streams use only validation corruptions; RV: v_cloud_shadow: ok")


# (iv) corruption output does not depend on the global RNG state, never advances it, and its random numbers come from a
# CPU generator whatever the image device
x = torch.rand(4, 3, 40, 40, generator=torch.Generator().manual_seed(5))
for name in C.TEST_CORRUPTIONS + C.VAL_CORRUPTIONS:
    for dom in (name, "real:ucm+" + name):
        torch.manual_seed(0); st0 = torch.get_rng_state(); a = C.corrupt(x.clone(), dom, 5, 123456789012345)
        assert torch.equal(torch.get_rng_state(), st0), f"{name} advanced the global RNG"
        torch.manual_seed(999); torch.rand(1000); b = C.corrupt(x.clone(), dom, 5, 123456789012345)
        assert torch.equal(a, b), f"{name} depends on the global RNG"
        assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
    pi = C.corrupt_images(x, "real:ucm+" + name, 5, [1, 2, 3, 4]); pj = C.corrupt_images(x[[3, 1, 0, 2]], "real:ucm+" + name, 5, [4, 2, 1, 3])
    assert torch.equal(pi[[3, 1, 0, 2]], pj), f"{name}: per-image corruption depends on the batch order"
# the generator is always on the CPU (also for a CUDA target), and _rand / _randn reproduce plain CPU draws
g = C._Rng(77, "cuda")
assert g.gen.device.type == "cpu" and g.device.type == "cuda"
g = C._Rng(77, "cpu"); ref = torch.Generator().manual_seed(77)
assert torch.equal(C._rand(g, 3, 5), torch.rand(3, 5, generator=ref)) and torch.equal(C._randn(g, 7), torch.randn(7, generator=ref))
assert not torch.equal(C.corrupt(x, "haze", 5, 1), C.corrupt(x, "haze", 5, 2))
if torch.cuda.is_available():
    # TF32 off for the comparison (Ampere and later GPUs run convolutions / matmuls in TF32 otherwise: differences > 1e-4);
    # both switches are restored afterwards
    _tf32 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.backends.cudnn.flags(allow_tf32=False):
            for name in C.TEST_CORRUPTIONS + C.VAL_CORRUPTIONS:
                a = C.corrupt(x, name, 5, 42); b = C.corrupt(x.cuda(), name, 5, 42).cpu()
                assert torch.allclose(a, b, atol=1e-4), f"{name}: CPU and CUDA realizations differ ({(a - b).abs().max():.2e})"
    finally: torch.backends.cuda.matmul.allow_tf32 = _tf32
    print("CPU and CUDA corruption outputs agree")
print("(iv) corruptions: independent of the global RNG state, global RNG untouched, CPU generator for every device: ok")
print("test_data_streams: all ok")
