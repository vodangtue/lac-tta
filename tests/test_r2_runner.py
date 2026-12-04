"""Round-2 runner checks, CPU, no data:  python tests/test_r2_runner.py
(UNITTA_DIR optional: the IABN reference check runs only with the UniTTA checkout.)
  1. code hashes: CRLF and LF checkouts give the same hashes; every lac/ module a family imports is hashed with it.
  2. pools: one module-level cache shared by all Contexts of a process.
  3. reference check: agreement statistic, reference-statistics model = SourceRef, JSON producer and CLI (fake context).
"""
import ast, glob, json, os, shutil, sys, tempfile
import numpy as np, torch, torch.nn as nn
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lac import data as D, method as M, streams as S
import run

torch.manual_seed(0)
K = 3
src = D.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():
    if isinstance(m, nn.BatchNorm2d): m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)
bns = [m for m in src.modules() if isinstance(m, nn.BatchNorm2d)]
g = torch.Generator().manual_seed(0)
batches = [(torch.rand(6, 3, 64, 64, generator=g), torch.tensor([0, 1, 2, 0, 1, 2])) for _ in range(3)]

# ---------------------------------------------------------------- 1. code hashes
fams = sorted(run._FAMILY_FILES); h_lf = {f: run.code_hash(next(m for m, ff in run._FAMILY.items() if ff == f)) for f in fams}
h_aux = (run.cstats_code_hash(), run.caster_code_hash(), run.recal_code_hash())
tmp = tempfile.mkdtemp()
try:
    os.makedirs(f"{tmp}/lac")
    for p in glob.glob(os.path.join(run.HERE, "lac", "*.py")):
        b = open(p, "rb").read().replace(b"\r\n", b"\n")
        open(f"{tmp}/lac/{os.path.basename(p)}", "wb").write(b.replace(b"\n", b"\r\n"))   # a Windows (CRLF) checkout
    here = run.HERE; run.HERE = tmp
    try:
        h_crlf = {f: run.code_hash(next(m for m, ff in run._FAMILY.items() if ff == f)) for f in fams}
        h_aux2 = (run.cstats_code_hash(), run.caster_code_hash(), run.recal_code_hash())
    finally:
        run.HERE = here
    assert h_lf == h_crlf and h_aux == h_aux2, (h_lf, h_crlf)
finally:
    shutil.rmtree(tmp, True)
BASE = {"method.py", "precision.py", "streams.py", "corruptions.py", "data.py"}
for fam, files in run._FAMILY_FILES.items():   # every lac module imported by a family file is hashed with the family
    todo, need = list(files), set()
    while todo:
        f = todo.pop(); tree = ast.parse(open(os.path.join(run.HERE, "lac", f), encoding="utf-8").read())
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.ImportFrom) and n.module and (n.level > 0 or n.module.startswith("lac")):
                base = n.module.split(".")[-1] if n.module not in ("lac",) else None
                mods = [base] if base else [a.name for a in n.names]
            for mname in mods:
                q = f"{mname}.py"
                if os.path.exists(os.path.join(run.HERE, "lac", q)) and q not in need: need.add(q); todo.append(q)
    missing = need - BASE - set(files)
    assert not missing, f"family {fam}: imported lac modules not in the code hash: {missing}"
assert run._FAMILY_FILES["roid"] == ["roid_rotta.py", "baselines.py"]
print(f"code hashes identical for CRLF / LF checkouts ({len(fams)} families + class-moment / CASTER / recal hashes); family files "
      "cover their lac imports: ok")

# ---------------------------------------------------------------- 2. shared pools
calls = []
POOL = {"ucm": (torch.randint(0, 256, (5, 3, 8, 8), dtype=torch.uint8, generator=g), torch.tensor([0, 1, 2, 0, 1])),
        "pnet": (torch.randint(0, 256, (4, 3, 8, 8), dtype=torch.uint8, generator=g), torch.tensor([2, 2, 1, 0]))}
_crt = D.cached_real_target
D.cached_real_target = lambda cache, k, names, source="resisc45", **kw: (calls.append(k), POOL[k])[1]


def fake_context(cache):
    c = run.Context.__new__(run.Context); c.cache, c.dataset, c.names, c.workers = cache, "resisc45", ["a", "b", "c"], 0
    return c


tmp = tempfile.mkdtemp()
try:
    run._POOLS.clear(); st = S.STREAMS["X1"]
    c1, c2 = fake_context(tmp), fake_context(tmp + "/")
    p1 = c1.pool(st); p2 = c2.pool(st)
    assert p1 is p2 and calls == ["ucm", "pnet"] and len(run._POOLS) == 1       # loaded once, shared by both Contexts
    labels, dom, psha = c2.meta(st); assert psha == D.pool_sha1(*p1) and np.array_equal(labels, p1[1].numpy())
    c3 = fake_context(tmp); c3.dataset = "pnet"; c3.pool(st); assert len(run._POOLS) == 2 and calls == ["ucm", "pnet"] * 2   # other dataset
finally:
    D.cached_real_target = _crt; run._POOLS.clear(); shutil.rmtree(tmp, True)
print("pools: one module-level cache shared by all Contexts (keyed by cache folder, dataset, pool key): ok")

# ---------------------------------------------------------------- 3. reference check
E1c, E2c = M.class_stats(src, batches, K, torch.device("cpu"), per_class=4)
s0, layers = run.bn_agreement(src, "bn", E1c, E2c)
ref = run.with_reference_stats(src, "bn", E1c, E2c)
s1, _ = run.bn_agreement(ref, "bn", E1c, E2c)
assert abs(s1["median_sym_ratio"] - 1) < 1e-6 and abs(s1["median_ratio"] - 1) < 1e-6 and s1["max_sym_ratio"] < 1 + 1e-5
for b in (m for m in ref.modules() if isinstance(m, nn.BatchNorm2d)): b.running_var.mul_(2)
s2, _ = run.bn_agreement(ref, "bn", E1c, E2c); assert abs(s2["median_sym_ratio"] - 2) < 1e-5 and abs(s2["median_ratio"] - 2) < 1e-5
assert s0["n_channels"] == sum(b.num_features for b in bns) and len(layers) == len(bns)
xx = torch.rand(5, 3, 64, 64, generator=g)
with torch.no_grad(): o_ref = run.with_reference_stats(src, "bn", E1c, E2c)(xx).softmax(1); o_sr = M.SourceRef(src, E1c, E2c)(xx).exp()
assert torch.allclose(o_ref, o_sr, atol=1e-5) and torch.equal(o_ref.argmax(1), o_sr.argmax(1)), (o_ref - o_sr).abs().max()
print(f"agreement statistic (1 at the reference, 2 for doubled variances); reference-statistics model = SourceRef: ok")

N_TEST = 6300
XT = torch.randint(0, 256, (N_TEST, 3, 16, 16), dtype=torch.uint8, generator=g); YT = torch.arange(N_TEST) % K
TRAIN = [(Image.fromarray((np.random.default_rng(i).random((32, 32, 3)) * 255).astype(np.uint8)), i % K) for i in range(12)]


class RefCtx:
    def __init__(self, cache, ckpt, workers=4, device=None, arch="resnet50", source="resisc45", per_class=100):
        self.cache, self.arch, self.dev, self.names, self.train, self.dataset = cache, arch, torch.device("cpu"), ["a", "b", "c"], TRAIN, "resisc45"
        self.src = src; self.cstats = (E1c, E2c); self.ckpt_hash = run.file_hash(ckpt)
    def pool(self, st): assert st is S.STREAMS["S1"]; return XT, YT, None
    def meta(self, st): return YT.numpy(), None, D.pool_sha1(XT, YT, None)


tmp = tempfile.mkdtemp(); _Ctx = run.Context; run.Context = RefCtx
try:
    ck = f"{tmp}/ck.pt"; torch.save(src.state_dict(), ck)
    rec = run.refcheck(ck, "R50", f"{tmp}/RES", cache=tmp, workers=0)
    js = json.load(open(f"{tmp}/RES/refcheck/resnet50-R50.json"))
    assert js["ckpt_sha1"] == run.sha1_file(ck) and js["n_test"] == N_TEST and js["role"] == "R50" and js["norm"] == "bn"
    assert abs(js["bn_stats"]["median_sym_ratio"] - s0["median_sym_ratio"]) < 1e-9 and "max(r, 1/r)" in js["definition"]
    with torch.no_grad():
        acc = (torch.cat([src(XT[i:i + 700].float() / 255).argmax(1) for i in range(0, N_TEST, 700)]) == YT).sum().item() / N_TEST
    assert abs(js["acc_source"] - acc) < 1e-9 and 0 <= js["acc_source_ref"] <= 1 and os.path.exists(f"{tmp}/RES/refcheck/resnet50-R50_layers.csv")
    argv = sys.argv; sys.argv = ["run.py", "--refcheck", "--role", "R18", "--ckpt", ck, "--out", f"{tmp}/RES2", "--cache", tmp, "--workers", "0"]
    try: run.main()
    finally: sys.argv = argv
    assert json.load(open(f"{tmp}/RES2/refcheck/resnet18-R18.json"))["arch"] == "resnet18"
    try: run.refcheck(f"{tmp}/missing.pt", "R50", f"{tmp}/RES"); raise AssertionError("missing checkpoint accepted")
    except FileNotFoundError: pass
    U = os.environ.get("UNITTA_DIR")
    if U and os.path.exists(os.path.join(U, "core", "utils", "iabn.py")):
        from lac import note_official as NO
        NO.UNITTA = U
        rec = run.refcheck(ck, "IABN", f"{tmp}/RES", cache=tmp, workers=0, per_class=4, unitta_dir=U)
        js = json.load(open(f"{tmp}/RES/refcheck/resnet50-IABN.json"))
        assert js["norm"] == "iabn" and js["bn_stats"]["n_layers"] == len(bns)
        from core.utils.iabn import convert_iabn, InstanceAwareBatchNorm2d
        im = convert_iabn(__import__("copy").deepcopy(src)).eval()
        assert sum(isinstance(m, InstanceAwareBatchNorm2d) for m in im.modules()) == len(bns)
        with torch.no_grad(): acc = (torch.cat([im(XT[i:i + 700].float() / 255).argmax(1) for i in range(0, N_TEST, 700)]) == YT).sum().item() / N_TEST
        assert abs(js["acc_source"] - acc) < 1e-9      # the IABN model, not the plain-BN one
        print(f"refcheck IABN (official convert_iabn, class moments of the IABN layer inputs): ok")
    else: print("refcheck IABN: skipped (no UNITTA_DIR)")
finally:
    run.Context = _Ctx; shutil.rmtree(tmp, True)
print("refcheck: JSON producer (checkpoint SHA-1, full test set, source / source_ref, agreement statistic) and CLI: ok")
print("test_r2_runner: all ok")
