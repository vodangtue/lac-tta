"""Runner checks without data: method registration (families and their files), spec canonicalisation and rejection, option
validation of LAC and class_stats. python tests/test_runner_specs.py"""
import ast
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import torch.nn as nn

import run
from lac import method as M


def raises(f, *a, exc=ValueError, has=""):
    try: f(*a)
    except exc as e:
        assert has in str(e), (has, str(e)); return
    raise AssertionError(f"{f.__name__}{a} did not raise {exc.__name__}")


# ---- 1. every name that make_method constructs has an explicit family, and every family's files exist
tree = ast.parse(inspect.getsource(run.make_method))
names = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "name":
        for c in node.comparators:
            if isinstance(c, ast.Constant): names.add(c.value)
            elif isinstance(c, (ast.Tuple, ast.List, ast.Set)): names |= {e.value for e in c.elts if isinstance(e, ast.Constant)}
assert {"lac", "source", "bn", "roid", "rotta", "reservoirtta", "eata", "note"} <= names, names
missing = sorted(names - set(run._FAMILY)); assert not missing, f"make_method names without a family: {missing}"
extra = sorted(set(run._FAMILY) - names); assert not extra, f"families registered for names make_method cannot build: {extra}"
for fam in set(run._FAMILY.values()): assert fam in run._FAMILY_FILES, fam
for fam, files in run._FAMILY_FILES.items():
    for f in files: assert os.path.exists(os.path.join(run.HERE, "lac", f)), f"family {fam}: lac/{f} missing"
for f in ("method.py", "precision.py", "streams.py", "corruptions.py", "data.py"): assert os.path.exists(os.path.join(run.HERE, "lac", f))
assert run.family("roid") == run.family("rotta") == run.family("reservoirtta") == "roid"
for n in names: assert len(run.code_hash(n)) == 12
raises(run.family, "lac_v2", has="unknown method"); raises(run.code_hash, "nosuchmethod")
raises(run.make_method, "nosuchmethod", None, None, has="unknown method")
assert set(run.COMPAT_HASHES) == set(run._FAMILY_FILES) and not any(run.COMPAT_HASHES.values())
assert run.CSTATS_METHODS <= names and run.NO_OPTIONS <= names
# every typed option key is an argument of some method constructor
from lac import baselines, extra_baselines, lame, note_official, roid_rotta, diagnostics
params = set()
for mod in (M, baselines, extra_baselines, lame, note_official, roid_rotta, diagnostics):
    for _, cls in inspect.getmembers(mod, inspect.isclass):
        try: params |= set(inspect.signature(cls.__init__).parameters)
        except (TypeError, ValueError): pass
unknown = sorted((run.INT_KEYS | run.BOOL_KEYS | run.STR_KEYS) - params); assert not unknown, f"typed keys no constructor takes: {unknown}"
print(f"method registry: {len(names)} names, {len(run._FAMILY_FILES)} families, files present, unknown names rejected: ok")

# ---- 2. spec canonicalisation
C = run.canonical_spec
assert C("lac") == "lac" and C("lac:amax=4") == "lac:amax=4" and C("lac:amax=4.0") == "lac:amax=4"
assert C("lac:state_p=em,amax=4") == C("lac:amax=4.000,state_p=em") == "lac:amax=4,state_p=em"
assert C("lac:state_p=uniform,out_p=uniform") == "lac:out_p=uniform,state_p=uniform"
assert C("tribe:lr=1e-4") == C("tribe:lr=0.0001") == "tribe:lr=0.0001" and C("tribe:lr=0.0005") == "tribe:lr=0.0005"
assert C("lac:prior=0") == "lac:prior=0" and C("caster:gate=0") == "caster:gate=0" and C("unitta:gamma=0.05") == "unitta:gamma=0.05"
assert C("lame:knn=3,affinity=knn") == "lame:affinity=knn,knn=3" and C("lac:w=1") == "lac:w=1" != C("lac")   # defaults kept
assert C("sar:e_margin=1e-05") == "sar:e_margin=1e-05" and C("roid:opt=adam,lr=0.001") == "roid:lr=0.001,opt=adam"
for s in ("lac:state_p=em,amax=4", "tribe:lr=1e-4", "lame:knn=3,affinity=knn", "lac:em_iters=3,n0=4,prior=0,state_p=em,amax=4",
          "rotta:memory_size=32,update_frequency=32", "reservoirtta:max_k=8,buf_per_domain=2", "unmix:K=8", "unitta:max_domains=16,prune=0"):
    assert C(C(s)) == C(s) and run.parse_spec(C(s)) == run.parse_spec(s), s
assert run.parse_spec("rotta:memory_size=32")[1] == {"memory_size": 32} and isinstance(run.parse_spec("lame:knn=3")[1]["knn"], int)
assert run.run_base("o", "S1", "lac:state_p=em,amax=4.0", 0) == run.run_base("o", "S1", "lac:amax=4,state_p=em", 0) == "o/S1__lac_amax=4_state_p=em__seed0"
assert run.make_manifest("S1", "lac:state_p=em,amax=4.0", 0, "resnet50", "resisc45", "x")["method"] == "lac:amax=4,state_p=em"
# rejections
raises(C, "lac:amax=4,amax=2", has="duplicate"); raises(C, "lac:amax=4,amax=4", has="duplicate")
raises(C, "lac:amax", has="malformed"); raises(C, "lac:amax=", has="malformed"); raises(C, "lac:=4", has="malformed")
raises(C, "lac:", has="empty"); raises(C, "lac:amax=4,", has="malformed"); raises(C, "lac:amax=4=5", has="malformed")
raises(C, "lac: amax=4", has="malformed"); raises(C, "lac:prior=2", has="0 or 1"); raises(C, "lac:prior=true", has="0 or 1")
raises(C, "lac:em_iters=3.5"); raises(C, "lac:amax=nan", has="non-finite"); raises(C, "lac:amax=inf", has="non-finite")
raises(C, "lac:state_p=e m"); raises(C, "foo:amax=4", has="unknown method")
for n in ("source", "source_ref", "bn", "membn", "bbn", "bbn_v5"): raises(C, f"{n}:w=1", has="no options"); assert C(n) == n
print("spec canonicalisation (sorted keys, normalised numbers, idempotent, file names) and rejection: ok")

# ---- 3. LAC option validation and class_stats completeness
torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3)).eval()
E1 = [torch.randn(3, 4)]; E2 = [E1[0] ** 2 + 1]
M.LAC(net, E1, E2)
for bad in (dict(amax=0.5), dict(amax_out=0.9), dict(w=1.5), dict(w=-0.1), dict(alpha=-1), dict(em_iters=0), dict(eta_lo=0),
            dict(eta_lo=1.5), dict(state_p="x"), dict(out_p="x"), dict(n0=-1)):
    raises(lambda: M.LAC(net, E1, E2, **bad), has="invalid LAC option")
M.LAC(net, E1, E2, amax=1, amax_out=1, w=0, alpha=0, em_iters=1, eta_lo=1)        # boundaries are valid
x = torch.rand(12, 3, 8, 8); y = torch.tensor([0, 1, 2] * 4)
E1c, E2c = M.class_stats(net, [(x, y)], 3, torch.device("cpu"), per_class=4)
assert E1c[0].shape == (3, 4)
raises(lambda: M.class_stats(net, [(x, y)], 3, torch.device("cpu"), per_class=5), has="exactly 5")
raises(lambda: M.class_stats(net, [(x[:8], y[:8])], 3, torch.device("cpu"), per_class=3), has="exactly 3")
print("LAC option validation, class_stats needs exactly per_class images of every class: ok")
