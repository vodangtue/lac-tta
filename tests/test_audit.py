# Audit checks (2026-11-30). Executed from tests/test_units.py (shares its namespace: src, E1, E2, xs, run, S, ...).
import hashlib, json as _json, shutil, tempfile
import pandas as _pd
from lac import corruptions as _C, streams as _S
from lac.streams import Stream as _Stream

_F = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "pre_audit_fingerprints.json")))

# 1. Changes since the pre-audit release (informational). Until round 2 this justified reusing pre-audit runs
#    (run.COMPAT_HASHES); the round-2 audit reruns everything (COMPAT_HASHES empty, runner_version required), so a change
#    here is reported, not an error. The reuse itself must stay impossible:
assert all(len(v) == 0 for v in run.COMPAT_HASHES.values()), "fresh rerun: no legacy code hash may be reused"
_changed = []
_lab = np.repeat(np.arange(45), 140)
_dom = np.array(["ucm"] * 1900 + ["pnet"] * 4200 + ["opt31"] * 1860 + ["whu19"] * 689 + ["clrs"] * 3000 + ["rsd46"] * 2400 + ["rsicb"] * 2200 + ["resisc"] * 3000)
_labx = np.random.default_rng(0).integers(0, 45, len(_dom))
for _k, _v in _F["plans"].items():
    _n, _sd = _k.split("/")
    if _n not in _S.STREAMS: _changed.append(f"stream {_n} removed"); continue
    _st = _S.STREAMS[_n]; _L, _D = (_labx, _dom) if _st.real else (_lab, None)
    if _S.plan(_st, _L, int(_sd), _D)["plan_sha1"] != _v: _changed.append(f"batch plan of {_k}")
# corruptions: the source of every pre-audit definition is unchanged (numeric fingerprints of random corruptions are not
# portable: torch's CPU normal sampler differs between CPUs / versions, so they are only compared on the recording machine)
import ast as _ast
_src = open(_C.__file__, encoding="utf-8").read()
_cur = {}
for _n in _ast.parse(_src).body:
    if isinstance(_n, (_ast.FunctionDef, _ast.Assign)):
        _cur[_n.name if isinstance(_n, _ast.FunctionDef) else _ast.unparse(_n.targets[0])] = hashlib.sha1(_ast.get_source_segment(_src, _n).encode()).hexdigest()
for _k, _v in _F["corruption_sources"].items():
    if _cur.get(_k) != _v: _changed.append(f"corruption definition {_k}")
for _k, _v in _F["stream_defs"].items():
    if _k in _S.STREAMS and _S.stream_def(_S.STREAMS[_k]) != _v: _changed.append(f"stream definition of {_k}")
if _changed: print(f"NOTE: {len(_changed)} pre-audit stream / corruption fingerprints changed (fine for a fresh rerun):", _changed[:8], "...")
else: print("pre-audit streams, corruption definitions and stream definitions unchanged (87 plans, 25 definitions, 29 streams)")

# 2. corrected sweep: within a visit every ordering contains the same images with the same corruption realization
_dl = np.array(["ucm"] * 600 + ["pnet"] * 600); _ll = np.tile(np.repeat(np.arange(12), 50), 2)
def _visit_images(name, seed=1):
    st = _S.STREAMS[name]; out = {}
    for r, d, b, idx, bs, iseeds in _S.batches_with_seeds(st, _ll, seed, _dl):
        if r != 0 or "haze" not in d: continue
        assert iseeds is not None
        for i, s_ in zip(idx, iseeds): out[int(i)] = s_
    return out
_ref = _visit_images("XC-iid")
for _n in _S.SWEEP_STREAMS["XC"][1:]: assert _visit_images(_n) == _ref, f"{_n}: images or per-image seeds differ from XC-iid"
_img = torch.rand(3, 3, 32, 32); _sd3 = [11, 22, 33]
_a = _C.corrupt_images(_img, "real:ucm+haze", 5, _sd3); _b = _C.corrupt_images(_img[[2, 0, 1]], "real:ucm+haze", 5, [33, 11, 22])
assert torch.allclose(_a[[2, 0, 1]], _b), "per-image corruption depends on the batch order"
_old = _C.corrupt(_img.clone(), "real:ucm+haze", 5, 7); _old2 = _C.corrupt(_img[[2, 0, 1]].clone(), "real:ucm+haze", 5, 7)
assert not torch.allclose(_old[[2, 0, 1]], _old2), "batch-seeded corruption should depend on the order (the bug that XC fixes)"
_cs = [_S.label_stats(_S.STREAMS[n], _ll, 0, _dl) for n in _S.SWEEP_STREAMS["XC"]]
assert all(x["lag1_same"] <= y["lag1_same"] + 1e-9 for x, y in zip(_cs, _cs[1:])), [c["lag1_same"] for c in _cs]
assert _cs[0]["classes_per_batch"] > _cs[-1]["classes_per_batch"]
print("corrected sweep: same images and corruption per visit in every ordering; measured correlation increases: ok",
      [round(c["lag1_same"], 2) for c in _cs])

# 3. fail-closed validation of finished runs, end to end with run_one on a fake context (CPU)
_S.STREAMS["TT"] = _Stream(domains=("real:ucm", "real:pnet+haze"), rounds=2, n_per_domain=24, batch_size=16, real=("ucm", "pnet"))
_S.STREAMS["TT-pi"] = _Stream(domains=("real:ucm", "real:pnet+haze"), rounds=1, n_per_domain=24, batch_size=16, real=("ucm", "pnet"),
                              label_order="class_sorted", per_image_corruption=True)
run.STREAMS = _S.STREAMS
class _Ctx:
    def __init__(self, cache):
        self.arch, self.source, self.dataset, self.cache, self.ckpt_hash = "resnet50", "resisc45", "resisc45", cache, "ck0000000000"
        self.names = [str(i) for i in range(6)]; self.dev = torch.device("cpu"); self.src = src; self.cstats = (E1, E2)
        g = torch.Generator().manual_seed(0)
        self.X = (torch.rand(60, 3, 32, 32, generator=g) * 255).to(torch.uint8); self.Y = torch.arange(60) % 6
        self.dom = np.array(["ucm"] * 30 + ["pnet"] * 30)
    def pool(self, st):
        mp = run.poolmeta_path(self.cache, self.dataset, st)
        if not os.path.exists(mp): run.write_poolmeta(mp, self.Y.numpy(), self.dom, hashlib.sha1(self.X.numpy().tobytes()).hexdigest())
        return self.X, self.Y, self.dom
    def meta(self, st): self.pool(st); return run.read_poolmeta(run.poolmeta_path(self.cache, self.dataset, st))
_t = tempfile.mkdtemp(); _cache = f"{_t}/cache"; _out = f"{_t}/runs"; os.makedirs(_cache)
_ctx = _Ctx(_cache)
_log = run.run_one(_ctx, "TT", "lac", 0, _out); _log_pi = run.run_one(_ctx, "TT-pi", "lac_log", 0, _out)
assert {"drift_inst_loga", "p_tv_out"} <= set(_log_pi.columns) and "max_class_frac" in _log.columns
_base = run.run_base(_out, "TT", "lac", 0); _want = run.make_manifest("TT", "lac", 0, "resnet50", "resisc45", "ck0000000000")
_pb = run.PlanBook([f"{_out}/_poolmeta"])
assert run.validate_run(_base, _want, _pb) == ("ok", ""), run.validate_run(_base, _want, _pb)
assert run.validate_run(_base, _want, None)[0] == "unverified"                       # no plan -> never "ok"
assert run.validate_run(_base, dict(_want, ckpt_hash="other"), _pb)[0] == "invalid"   # other checkpoint
assert run.validate_run(_base, dict(_want, seed=1), _pb)[0] == "invalid"              # other job
_m = _json.load(open(_base + ".json"))
assert _m["status"] == "ok" and _m["precision"] == "amp" and _m["nonfinite_amp"] == 0 and _m["runner_version"] == run.RUNNER_VERSION
assert _m["device_type"] == "cpu" and _m["torch"] == torch.__version__ and "torchvision" in _m and _m["cstats_sha1"] == run.tensors_sha1(E1, E2)
def _put(m): _json.dump(m, open(_base + ".json", "w"))
_put(dict(_m, code_hash="deadbeef0000")); assert run.validate_run(_base, _want, _pb)[0] == "invalid"
_put(_m)
_csv = open(_base + ".csv").read(); open(_base + ".csv", "w").write(_csv.replace(",lac,0,0,", ",lac,0,0,", 1) + "\n")
assert run.validate_run(_base, _want, _pb)[0] == "invalid", "edited log accepted"                  # log hash
open(_base + ".csv", "w").write(_csv)
_legacy = {k: v for k, v in _m.items() if k not in ("log_sha1", "n_batches", "n_samples", "plan_sha1", "pool_sha1")}
_put(_legacy); assert run.validate_run(_base, _want, _pb)[0] == "invalid", "legacy manifest accepted"   # no legacy reuse
_put(dict(_m, runner_version=4)); assert "runner 4" in run.validate_run(_base, _want, _pb)[1]           # earlier runner
for _k in run.REQUIRED_FIELDS + ("cstats_sha1",):                                                       # every field required
    _put({k: v for k, v in _m.items() if k != _k}); assert run.validate_run(_base, _want, _pb)[0] == "invalid", _k
_put(dict(_m, status="nonfinite")); assert run.validate_run(_base, _want, _pb)[0] == "invalid"           # status vs counts
_put(dict(_m, precision="fp32-fallback")); assert run.validate_run(_base, _want, _pb)[0] == "invalid"    # precision vs AMP count
assert run.validate_run(_base, dict(_want, cstats_sha1="0" * 16), _pb)[0] == "invalid"                   # other class moments
_d = _pd.read_csv(_base + ".csv"); _d.iloc[:-1].to_csv(_base + ".csv", index=False)
_put(dict(_m, log_sha1=run.sha1_file(_base + ".csv"))); assert run.validate_run(_base, _want, _pb)[0] == "invalid", "truncated log accepted"
_d2 = _d.copy(); _d2.loc[0, "n"] = 15; _d2.loc[0, "correct"] = min(_d2.loc[0, "correct"], 15); _d2.to_csv(_base + ".csv", index=False)
_put(dict(_m, log_sha1=run.sha1_file(_base + ".csv")))
assert "batch sequence" in run.validate_run(_base, _want, _pb)[1] or "samples" in run.validate_run(_base, _want, _pb)[1]
_put(_m); open(_base + ".csv", "w").write(_csv)
assert run.validate_run(_base, _want, _pb) == ("ok", "")
_again = run.run_one(_ctx, "TT", "lac", 0, _out); assert _again.equals(_pd.read_csv(_base + ".csv"))   # reused, not rerun
open(f"{_out}/orphan__lac__seed0.csv", "w").write("x\n1\n")
_R = run.summarize(_out, _pb, {("resnet50", "resisc45"): "ck0000000000"})
assert len(_R) == 2 and set(_R.status) == {"ok"}, _R
_rej = _pd.read_csv(f"{_out}/REJECTED.csv"); assert "orphan__lac__seed0.csv" in set(_rej.run), _rej
_R2 = run.summarize(_out, _pb, {("resnet50", "resisc45"): "zz"}); assert len(_R2) == 0                  # wrong checkpoint: all rejected
assert len(_pd.read_csv(f"{_out}/summary.csv")) == 0, "stale summary kept"                              # empty summary written
_st = run.job_status(_out, [("resnet50", "resisc45", "TT", "lac", 0), ("resnet50", "resisc45", "TT", "lac", 1)], _pb,
                     {("resnet50", "resisc45"): "ck0000000000"})
assert _st.status.tolist() == ["ok", "missing"], _st
print("fail-closed validation (identity, code hash, runner version, required fields, status / precision, class moments, "
      "checkpoint, log hash, exact plan, reuse, orphans, job status): ok")

# 4. selection refuses incomplete tuning; profiles are deterministic and need the selection
import suite as _suite
_so = f"{_t}/sel"; os.makedirs(_so)
try: _suite.select(_so, planbook=_pb); raise AssertionError("selection made without tuning runs")
except RuntimeError as e: assert "refused" in str(e)
assert not os.path.exists(f"{_so}/selection.json")
try: _suite._sel(_so); raise AssertionError("missing selection not detected")
except RuntimeError: pass
_D = {f: c[0] for f, c in _suite.TUNE.items()}
_T = _suite.tune() if hasattr(_suite, "tune") else _suite.TUNE
_n_tune = sum(len(c) for c in _T.values()) * sum(len(_suite.VAL_SEEDS[s]) for s in list(_suite.VAL) + ["RV"]) \
    if hasattr(_suite, "VAL_SEEDS") else sum(len(c) for c in _T.values()) * (len(_suite.VAL) + 3)
assert len(_suite.profile_tune_jobs()) == _n_tune == len(set(_suite.profile_tune_jobs())), (len(_suite.profile_tune_jobs()), _n_tune)
assert len(_suite.profile_jobs("minimal", _D)) == len(set(_suite.profile_jobs("minimal", _D)))
_nc = sorted({j[3] for j in _suite.profile_tune_jobs() + _suite.profile_jobs("minimal", _D) if run.canonical_spec(j[3]) != j[3]})
assert not _nc, f"suite plans non-canonical specs (file names / selection would not match): {_nc[:5]}"
assert not any(j[1] == "pnet" for j in _suite.profile_jobs("minimal", _D)), "minimal profile must skip PatternNet as the source"
print("selection fails closed; profiles: ok")
shutil.rmtree(_t, ignore_errors=True)
del _S.STREAMS["TT"], _S.STREAMS["TT-pi"]
