"""Runner checks on a fake context (CPU, no data): the float32 fallback for non-finite runs, the status of runs that stay
non-finite, the fail-closed summary (stale outputs removed, non-ok runs never reported as ok, environment and class-moment
checks). Fake methods stand in for real ones; they become non-finite only while lac.precision.amp_enabled() (as an AMP
overflow would), or always. python tests/test_runner_failclosed.py"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
import torch

import run
from lac import precision, streams as S

K = 6


def raises(f, exc=RuntimeError, has=""):
    try: f()
    except exc as e:
        assert has in str(e), (has, str(e)); return
    raise AssertionError(f"did not raise {exc.__name__}")


# ---- 0. what counts as a non-finite output row
o = torch.tensor([[0.0, -float("inf"), -1.0], [float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0], [-float("inf")] * 3])
assert run.nonfinite_rows(o).tolist() == [False, True, True, True]
print("non-finite rows: NaN anywhere, +inf anywhere or all -inf; a -inf log-probability alone is fine: ok")


# ---- fake methods and context
class Fake:
    """Log-probabilities with a legitimate -inf column. mode: fake_ok (finite), fake_amp (NaN at batch 2 while AMP is
    enabled), fake_nan (NaN at batch 2 always), fake_unpatched (NaN while a plain torch.autocast(..., enabled=True) is
    really active, i.e. a helper that does not ask lac.precision)."""
    def __init__(self, mode): self.mode, self.n = mode, 0

    def __call__(self, x):
        self.n += 1; g = torch.Generator().manual_seed(1000 + self.n)
        out = torch.randn(x.shape[0], K, generator=g).log_softmax(1); out[:, 0] = -float("inf")
        nan = (self.mode == "fake_amp" and precision.amp_enabled()) or self.mode == "fake_nan"
        if self.mode == "fake_unpatched":
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                nan = (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
        if nan and self.n == 2: out[0, 1] = float("nan")
        return out


FAKES = ("fake_ok", "fake_amp", "fake_nan", "fake_unpatched", "fake_cs")
for n in FAKES: run._FAMILY[n] = "base"
run.CSTATS_METHODS.add("fake_cs")                    # behaves like fake_ok, but is a "LAC-family" method (class moments)
_make = run.make_method
calls = []


def make_method(spec, src, cstats, ctx=None, batch_size=None):
    name, kw = run.parse_spec(spec)
    if name in FAKES:
        assert batch_size == S.STREAMS["TT"].batch_size, batch_size   # the runner passes the stream's nominal batch size
        calls.append((name, precision.amp_enabled())); return Fake("fake_ok" if name == "fake_cs" else name)
    return _make(spec, src, cstats, ctx, batch_size)


run.make_method = make_method
S.STREAMS["TT"] = S.Stream(domains=("real:ucm", "real:pnet+haze"), rounds=2, n_per_domain=24, batch_size=16, real=("ucm", "pnet"))


class Ctx:
    def __init__(self, cache):
        self.arch, self.source, self.dataset, self.cache, self.ckpt_hash = "resnet50", "resisc45", "resisc45", cache, "ck0000000000"
        self.names = [str(i) for i in range(K)]; self.dev = torch.device("cpu"); self.src = None
        self.cstats = ([torch.zeros(K, 2)], [torch.ones(K, 2)]); self.cstats_sha1 = "a" * 16
        g = torch.Generator().manual_seed(0)
        self.X = (torch.rand(60, 3, 32, 32, generator=g) * 255).to(torch.uint8); self.Y = torch.arange(60) % K
        self.dom = np.array(["ucm"] * 30 + ["pnet"] * 30)

    def pool(self, st):
        mp = run.poolmeta_path(self.cache, self.dataset, st)
        if not os.path.exists(mp): run.write_poolmeta(mp, self.Y.numpy(), self.dom, hashlib.sha1(self.X.numpy().tobytes()).hexdigest())
        return self.X, self.Y, self.dom

    def meta(self, st): self.pool(st); return run.read_poolmeta(run.poolmeta_path(self.cache, self.dataset, st))


t = tempfile.mkdtemp(); out = f"{t}/runs"; os.makedirs(f"{t}/cache"); ctx = Ctx(f"{t}/cache")
EXP = {("resnet50", "resisc45"): "ck0000000000"}


def man(spec, seed=0): return json.load(open(run.run_base(out, "TT", spec, seed) + ".json"))


try:
    # ---- 1. float32 fallback
    run.run_one(ctx, "TT", "fake_ok", 0, out)
    m = man("fake_ok"); assert (m["status"], m["precision"], m["nonfinite"], m["nonfinite_amp"]) == ("ok", "amp", 0, 0), m
    assert calls == [("fake_ok", True)], calls                                  # one attempt, a -inf column is not an error
    calls.clear(); log = run.run_one(ctx, "TT", "fake_amp", 0, out)
    assert calls == [("fake_amp", True), ("fake_amp", False)], calls           # whole run repeated from a fresh method
    m = man("fake_amp"); assert (m["status"], m["precision"], m["nonfinite"], m["nonfinite_amp"]) == ("ok", "fp32-fallback", 0, 1), m
    assert int(log.nonfinite.sum()) == 0 and "runtime_amp_s" in m and precision.amp_enabled()
    assert torch.autocast is torch.amp.autocast_mode.autocast and torch.amp.GradScaler is torch.amp.grad_scaler.GradScaler   # restored
    calls.clear(); run.run_one(ctx, "TT", "fake_unpatched", 0, out)            # an unpatched autocast helper is covered too
    m = man("fake_unpatched"); assert (m["status"], m["precision"], m["nonfinite_amp"]) == ("ok", "fp32-fallback", 1), m
    calls.clear(); log = run.run_one(ctx, "TT", "fake_nan", 0, out)
    m = man("fake_nan"); assert (m["status"], m["precision"], m["nonfinite"], m["nonfinite_amp"]) == ("nonfinite", "fp32-fallback", 1, 1), m
    assert int(log.nonfinite.sum()) == 1 and len(calls) == 2
    base = run.run_base(out, "TT", "fake_nan", 0); pb = run.PlanBook([f"{out}/_poolmeta"])
    want = run.make_manifest("TT", "fake_nan", 0, "resnet50", "resisc45", "ck0000000000")
    assert run.validate_run(base, want, pb)[0] == "nonfinite" and run.is_finished(base, want, pb)
    calls.clear(); run.run_one(ctx, "TT", "fake_nan", 0, out); assert calls == []        # finished: not rerun
    run.run_one(ctx, "TT", "fake_cs", 0, out); run.run_one(ctx, "TT", "fake_cs", 1, out)
    assert man("fake_cs")["cstats_sha1"] == "a" * 16 and "cstats_sha1" not in man("fake_ok")
    ctx.cstats_sha1 = "b" * 16
    calls.clear(); run.run_one(ctx, "TT", "fake_cs", 0, out); assert calls == [("fake_cs", True)]   # other moments: rerun
    ctx.cstats_sha1 = "a" * 16; run.run_one(ctx, "TT", "fake_cs", 0, out, force=True)
    print("float32 fallback: AMP non-finite -> whole run rerun in float32 (also for unpatched autocast helpers); "
          "still non-finite -> status nonfinite, finished but never ok: ok")

    # ---- 2. summary: non-ok runs marked, stale outputs removed, always written
    for f in ("summary.csv", "SUITE_SUMMARY.md", "REJECTED.csv"): open(f"{out}/{f}", "w").write("stale\n")
    R = run.summarize(out, pb, EXP)
    assert set(zip(R.method, R.status)) == {("fake_ok", "ok"), ("fake_amp", "ok"), ("fake_unpatched", "ok"), ("fake_nan", "nonfinite"),
                                            ("fake_cs", "ok")}, R[["method", "status"]]
    assert R.set_index("method").loc["fake_amp", "precision"] == "fp32-fallback" and not os.path.exists(f"{out}/SUITE_SUMMARY.md")
    assert pd.read_csv(f"{out}/summary.csv").shape[0] == len(R) and pd.read_csv(f"{out}/REJECTED.csv").shape[0] == 0
    assert not [f for f in os.listdir(out) if f.endswith(".tmp")]
    for f in ("SUITE_SUMMARY.md",): open(f"{out}/{f}", "w").write("stale\n")
    R0 = run.summarize(out, pb, {("resnet50", "resisc45"): "other"})        # everything rejected: empty summary, still written
    assert len(R0) == 0 and pd.read_csv(f"{out}/summary.csv").shape[0] == 0 and list(pd.read_csv(f"{out}/summary.csv").columns) == run.SUMMARY_COLS
    assert pd.read_csv(f"{out}/REJECTED.csv").shape[0] == 6 and not os.path.exists(f"{out}/SUITE_SUMMARY.md")
    R1 = run.summarize(out, pb, EXP, write=False); assert len(R1) == 6
    print("summary: stale summary / SUITE_SUMMARY / REJECTED removed, written atomically even when empty, non-ok runs marked: ok")

    # ---- 3. environment and class moments
    def edit(spec, seed=0, **kw):
        p = run.run_base(out, "TT", spec, seed) + ".json"; m = json.load(open(p)); m.update(kw); json.dump(m, open(p, "w"))
    edit("fake_ok", device_type="cuda", torch="2.8.0+cu128")
    R = run.summarize(out, pb, EXP); rej = pd.read_csv(f"{out}/REJECTED.csv")
    assert "fake_ok" not in set(R.method) and rej.reason.str.contains("environment").sum() == 1, rej
    R = run.summarize(out, pb, EXP, expected_env={"device_type": "cuda", "torch": "2.8.0+cu128"}); assert set(R.method) == {"fake_ok"}
    edit("fake_ok", device_type="cpu", torch=torch.__version__)
    edit("fake_cs", 1, cstats_sha1="c" * 16)
    open(f"{out}/summary.csv", "w").write("stale\n")
    raises(lambda: run.summarize(out, pb, EXP), has="class-moment")                    # strict: two moment tensors
    assert not os.path.exists(f"{out}/summary.csv"), "stale summary survived a failed summarize"
    R = run.summarize(out, pb, EXP, expected_cstats={("resnet50", "resisc45"): "a" * 16})
    assert len(R[R.method == "fake_cs"]) == 1 and pd.read_csv(f"{out}/REJECTED.csv").reason.str.contains("class moments").sum() == 1
    edit("fake_cs", 1, cstats_sha1=None)
    R = run.summarize(out, pb, EXP); assert len(R[R.method == "fake_cs"]) == 1         # LAC-family run without moments hash: invalid
    edit("fake_cs", 1, cstats_sha1="a" * 16)
    edit("fake_ok", method="fake_ok:")                                                  # non-canonical / invalid spec in a manifest
    R = run.summarize(out, pb, EXP); assert "fake_ok" not in set(R.method)
    print("summary: other environment and other class moments rejected (or an error), invalid specs rejected: ok")

    # ---- 4. job status counts nonfinite as finished
    js = run.job_status(out, [("resnet50", "resisc45", "TT", "fake_nan", 0), ("resnet50", "resisc45", "TT", "fake_amp", 0)], pb, EXP)
    assert js.status.tolist() == ["nonfinite", "ok"], js
    print("job status: ok")
finally:
    run.make_method = _make; run.CSTATS_METHODS.discard("fake_cs")
    for n in FAKES: run._FAMILY.pop(n, None)
    S.STREAMS.pop("TT", None); shutil.rmtree(t, ignore_errors=True)
