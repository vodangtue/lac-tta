"""CPU checks of the driver pieces: selection rule and fail-closed selection file, crash-safe claims with a memory
budget, CIFAR log validation.  python tests/test_pipeline_driver.py   (also runs under pytest)"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests")); sys.path.insert(0, os.path.join(ROOT, "cifar"))
import suite  # noqa: E402


def _err(scores):
    """Validation errors giving exactly the candidate scores in `scores` (others: +10)."""
    e = {}
    for f, cands in suite.tune().items():
        for m in cands:
            sc = scores.get(m, 60.0)
            for s in suite.VAL: e[m, s, 0] = sc
            for sd in suite.SEEDS: e[m, "RV", sd] = sc
    return e


def test_rule():
    T = suite.tune(); d, a, b = T["tribe"]
    sel, rows, miss = suite.choose(_err({d: 30.0, a: 29.7, b: 31.0}))           # exactly 0.3 better (float noise) -> replaced
    assert sel["tribe"] == a and not miss, sel
    sel, *_ = suite.choose(_err({d: 30.0, a: 29.71, b: 31.0})); assert sel["tribe"] == d       # 0.29 -> default kept
    sel, *_ = suite.choose(_err({d: 30.0, a: 29.0, b: 29.0})); assert sel["tribe"] == a        # tie -> list order
    # per family: a missing / non-finite run blocks only its own family
    e = _err({}); del e[(b, "RV", 2)]
    sel, rows, miss = suite.choose(e); assert "tribe" not in sel and miss == [("RV", b, 2)] and set(sel) == set(suite.TUNE) - {"tribe"}
    e = _err({}); e[(b, "V3", 0)] = float("nan"); assert "tribe" not in suite.choose(e)[0]
    try: suite.selection_record(e, {}); raise AssertionError("selection made with a missing run")
    except RuntimeError as x: assert "refused" in str(x)
    # LAC is fixed: never selected from its candidates, never blocked by them
    L0, L1 = T["lac"][0], T["lac"][1]
    sel, rows, miss = suite.choose(_err({L0: 30.0, L1: 20.0})); assert sel["lac"] == L0 == "lac" and not miss
    assert [r["selected"] for r in rows if r["method"] in (L0, L1)] == [True, False] and all(r["fixed"] for r in rows if r["family"] == "lac")
    e = _err({}); del e[(L1, "V3", 0)]; sel, rows, miss = suite.choose(e); assert sel["lac"] == "lac" and not miss and suite.is_complete(sel)
    # templates
    S = suite.assumed_selection()
    assert suite.resolve("@lac/state_p=em,amax=4", S) == suite.canon("lac:amax=4,state_p=em")
    assert suite.resolve("@lac>lac_oracle/oracle=both", S) == "lac_oracle:oracle=both" and suite.resolve("@caster/gate=0", S) == "caster:gate=0"
    S2 = dict(S, lac=suite.canon("lac:alpha=16"))         # a LAC candidate in a selection is ignored: LAC is fixed
    assert suite.resolve("@lac>lac_log", S2) == "lac_log" and suite.resolve("@lac/prior=0", S2) == suite.canon("lac:prior=0")
    assert suite.resolve("@lac", {}) == "lac" and suite.template_family("@lac/prior=0") is None and suite.template_family("@tribe") == "tribe"
    print("selection rule (margin 0.3 with rounding, ties, per-family fail-closed, LAC fixed), spec templates: ok")


def _used(err, ck="5cea7ab58893"):
    return {f"{s}|{m}|{sd}": dict(log_sha1="x", ckpt_hash=ck, code_hash="c", status="ok", precision="amp") for (m, s, sd) in err}


def test_partial_selection():
    """Item 7: a missing candidate run blocks only that family; its selected jobs are skipped (listed), the others proceed."""
    T = suite.tune(); b = T["tribe"][2]
    e = _err({}); del e[(b, "V1L", 0)]
    try: suite.selection_record(e, _used(e)); raise AssertionError("strict selection made with a blocked family")
    except RuntimeError as x: assert "tribe" in str(x)
    R = suite.selection_record(e, _used(e), partial=True)
    assert not R["complete"] and R["pending_families"] == ["tribe"] and "tribe" not in R["selected"] and R["missing"] == [["V1L", b, 0]]
    assert not any(k.split("|")[1].startswith("tribe") for k in R["runs"])
    blocked = []; J = suite.phase_jobs("final-selected", R["selected"], blocked=blocked)
    assert blocked == [("tribe", "@tribe")] and J and not any(suite.family(j[2]) == "tribe" for j in J)
    full = suite.phase_jobs("final-selected", dict(R["selected"], tribe="tribe"))
    assert set(J) == {j for j in full if suite.family(j[2]) != "tribe"}
    try: suite.phase_jobs("final-selected", R["selected"]); raise AssertionError("blocked family resolved without a list")
    except KeyError: pass
    try: suite.selection_record({}, {}, partial=True); raise AssertionError("selection without any run")
    except RuntimeError as x: assert "refused" in str(x)
    # the files: partial accepted only with partial=True; --selection PATH is loaded as is (any file name)
    t = tempfile.mkdtemp(prefix="lac_psel_")
    try:
        p = f"{t}/selection_from_4090.json"; json.dump(R, open(p, "w"))
        S = suite.load_selection_file(p); assert S["selected"] == R["selected"]
        try: suite.load_selection_file(p, partial=False); raise AssertionError("partial accepted as complete")
        except RuntimeError as x: assert "incomplete" in str(x)
        bad = dict(R, selected=dict(R["selected"], lac=suite.canon("lac:alpha=16"))); json.dump(bad, open(f"{t}/bad.json", "w"))
        try: suite.load_selection_file(f"{t}/bad.json"); raise AssertionError("fixed family changed")
        except RuntimeError as x: assert "fixed" in str(x)
    finally:
        shutil.rmtree(t, ignore_errors=True)
    print("partial selection: blocked family only, its jobs skipped and listed, --selection file loaded as is: ok")


def test_big_jobs():
    """Item 1: R50 TRIBE with batch > 16 on every RESISC45-pool stream is big (A100); X / H / XC TRIBE stays on the 4090."""
    T = suite.tune()
    for s in ("S1", "S3", "D1", "D2", "D3", "D4-i", "D4-s64", "V1L", "V3", "V5"):
        assert suite.is_big(("R50", s, "tribe", 0)) and suite.is_big(("R50", s, T["tribe"][1], 0)), s
    for s in ("S4", "D4-s16", "V4", "RV", "X1", "X3", "X4", "H1", "H3", "XC-iid", "XC-sorted"):
        assert not suite.is_big(("R50", s, "tribe", 0)), s
    assert not suite.is_big(("R18", "S1", "tribe", 0)) and not suite.is_big(("R50", "S1", "lac", 0))
    assert suite.mem_gb(("R50", "V3", "tribe", 0)) == suite.MEM_BIG_GB > 24
    big_val = [j for j in suite.validation_jobs() if suite.is_big(j)]
    assert sorted({j[1] for j in big_val}) == ["V1L", "V3", "V5"] and len(big_val) == 9
    print("big jobs: R50 TRIBE batch > 16 on RESISC45-pool streams (incl. V3, V5, D1, D2): ok")


def test_selection_file():
    import test_pipeline_tables as TT
    t = tempfile.mkdtemp(prefix="lac_sel_")
    try:
        TT.make_results(f"{t}/r", 5); runs = f"{t}/r/runs"
        S = suite.load_selection(runs, expected_ckpt=TT.H["R50"]); assert S["selected"] == TT.TARGET
        try: suite.load_selection(runs, expected_ckpt="000000000000"); raise AssertionError("checkpoint not checked")
        except RuntimeError: pass
        k = next(iter(S["runs"])); s, m, sd = k.split("|")
        import run as RUN
        p = RUN.run_base(runs, s, m, int(sd)) + ".csv"; open(p, "a").write("1,16,3\n")      # a validation log changed afterwards
        suite._SEL_CACHE.clear()
        try: suite.load_selection(runs); raise AssertionError("changed validation log not detected")
        except RuntimeError as e: assert "changed" in str(e)
        # select() deletes the old file first and writes nothing on failure
        os.makedirs(f"{t}/empty"); json.dump({}, open(f"{t}/empty/selection.json", "w"))
        try: suite.select(f"{t}/empty"); raise AssertionError("selection without runs")
        except RuntimeError as e: assert "refused" in str(e)
        assert not os.path.exists(f"{t}/empty/selection.json")
        try: suite._sel(f"{t}/empty"); raise AssertionError("missing selection not detected")
        except RuntimeError: pass
        print("selection file: verified by checkpoint and log SHA-1; old file deleted; nothing written on failure: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_claims():
    import run_all as RA
    t = tempfile.mkdtemp(prefix="lac_claims_")
    try:
        C = RA.Claims(t, budget_gb=22, stale_s=900)
        assert C.try_claim("a", 15) == (True, "") and C.try_claim("a", 1) == (False, "busy")
        assert C.try_claim("b", 10) == (False, "memory") and C.try_claim("c", 5) == (True, "")
        json.dump(dict(tag="dead", pid=2 ** 22 + 12345, host=C.host, boot=C.boot, mem=20, t0="x"), open(f"{t}/dead.claim", "w"))
        assert {c["tag"] for c in C.live()} == {"a", "c"}, "claim of a dead process not removed"
        json.dump(dict(tag="old", pid=os.getpid(), host="other-host", boot="x", mem=1, t0="x"), open(f"{t}/old.claim", "w"))
        os.utime(f"{t}/old.claim", (1, 1)); assert "old" not in {c["tag"] for c in C.live()}, "claim with an old heartbeat not removed"
        C.release("a"); assert C.try_claim("b", 10) == (True, "")
        C.add_attempt("b", "oom"); assert C.attempts("b") == ["oom"]
        print("claims: exclusive, memory budget, stale (dead process / old heartbeat) takeover, attempts: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_cifar_npz():
    import run_cifar as RC
    t = tempfile.mkdtemp(prefix="lac_cifar_")
    try:
        base = dict(batch=np.repeat(np.arange(3), 4), pred=np.zeros(12, int), label=np.zeros(12, int), domain=np.zeros(12, int),
                    accepted=-np.ones(3, int), time_per_sample=np.ones(12), seed=np.array(RC.SEED0), adapter=np.array("lac"))
        base.update(nonfinite=np.zeros(12, bool), lac_spec=np.array("lac"))      # arrays of the round-2 log format
        np.savez(f"{t}/ok.npz", **base); assert RC.check_npz(f"{t}/ok.npz", "lac", 0)[0]
        np.savez(f"{t}/len.npz", **dict(base, pred=np.zeros(11, int))); ok, why, _ = RC.check_npz(f"{t}/len.npz", "lac", 0)
        assert not ok and "lengths" in why[0]
        np.savez(f"{t}/gap.npz", **dict(base, batch=np.array([0] * 4 + [1] * 4 + [3] * 4))); ok, why, _ = RC.check_npz(f"{t}/gap.npz", "lac", 0)
        assert not ok and any("contiguous" in w for w in why)
        assert not RC.done(t, ("C1", "lac", 0)) and "lame" in RC.METHODS and "note" not in RC.METHODS and "caster" not in RC.METHODS
        print("CIFAR: unequal lengths and batch gaps rejected without a crash; methods of the paper only: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def _layout(t, *extra):
    import run_all as RA
    a = RA.parse_args(["--out", t] + list(extra)); L = RA.Layout(a); L.mk()
    return RA, a, L


def test_attempts():
    """Item 3: attempts recorded at start, infrastructure errors not counted, reset; OOM / last attempt alone; stale claims
    removed only under the lock; failure classes."""
    t = tempfile.mkdtemp(prefix="lac_att_")
    try:
        RA, a, L = _layout(t)
        C = RA.Claims(f"{L.claims}/validation", budget_gb=22, stale_s=900); j = ("R50", "S4", "bn", 0); tg = RA.tag(j)
        assert RA.mem_need(L, j, C, "validation") < 22                                   # first attempt: the estimate
        C.add_attempt(tg, "start"); assert C.n_attempts(tg) == 1 and not C.given_up(tg, 2)
        C.add_attempt(tg, "infra"); assert C.n_attempts(tg) == 0                         # infrastructure: not counted
        C.add_attempt(tg, "start"); C.add_attempt(tg, "error")
        assert RA.mem_need(L, j, C, "validation") == 22, "the last attempt must run alone"
        C.add_attempt(tg, "start"); assert C.n_attempts(tg) == 2 and C.given_up(tg, 2)    # a start without outcome counts (killed)
        C.add_attempt(tg, "ctxfail"); assert C.n_attempts(tg) == 2                      # Context failure: logged only
        assert C.reset(tg) and C.attempts(tg) == [] and glob_one(f"{L.claims}/validation/attempts/{tg}.txt.reset-*")
        j2 = ("R50", "S4", "tent", 0); C.add_attempt(RA.tag(j2), "start"); C.add_attempt(RA.tag(j2), "oom")
        assert RA.mem_need(L, j2, C, "final-fixed") == 22, "out-of-memory retry must run alone"
        assert RA.mem_need(L, ("R50", "S4", "lac", 0), C, "validation-big") == 22       # alone phase
        # stale claims: live_view never deletes; try_claim (under the lock) does
        json.dump(dict(tag="dead", pid=2 ** 22 + 12345, host=C.host, boot=C.boot, mem=20, t0="x"), open(f"{C.d}/dead.claim", "w"))
        assert "dead" not in {c["tag"] for c in C.live_view()} and os.path.exists(f"{C.d}/dead.claim")
        assert C.try_claim("x", 1) == (True, "") and not os.path.exists(f"{C.d}/dead.claim")
        # failure classes (broader OOM detection; infrastructure errors)
        for msg in ("torch.OutOfMemoryError: CUDA out of memory. Tried", "RuntimeError: cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
                    "CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate", "RuntimeError: Unable to find a valid cuDNN algorithm to run convolution"):
            assert RA.classify_failure(msg) == "oom", msg
        assert RA.classify_failure("huggingface_hub.errors.LocalEntryNotFoundError: offline") == "infra"
        assert RA.classify_failure("OSError: [Errno 28] No space left on device") == "infra"
        assert RA.classify_failure("ValueError: shapes do not match") == "error"
        now = 1_800_000_000.0; d = RA.parse_deadline("23:59", now); assert now < d <= now + 86400
        print("attempts: start recorded, infra not counted, reset, OOM and last attempt alone, stale claims under the lock, "
              "OOM patterns: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def glob_one(pattern):
    import glob
    return len(glob.glob(pattern)) == 1


def test_worker_attempts():
    """Item 3 in the worker: a Context failure is not an attempt (backoff), an OOM failure is recorded after 'start' and
    retried alone, a job that succeeds is not retried."""
    import run as RUN
    t = tempfile.mkdtemp(prefix="lac_wrk_")
    saved = dict(Context=RUN.Context, run_one=RUN.run_one, record_failure=RUN.record_failure)
    RA, a, L = _layout(t, "--max-attempts", "2")
    saved_ra = dict(phase_jobs=RA.phase_jobs, Done=RA.Done, INFRA_BACKOFF_S=RA.INFRA_BACKOFF_S)
    try:
        jobs = [("R50", "S4", "bn", 0), ("R50", "X4", "bn", 0)]; ok = set(); calls = []; ctx_fail = [1]
        json.dump({"R50": dict(path="x", sha1_12="h50", sha1="h")}, open(f"{t}/CKPTS.json", "w"))

        class FakeCtx:
            def __init__(self, *a, **k):
                if ctx_fail[0]: ctx_fail[0] -= 1; raise OSError("huggingface hub unreachable")
                self.ckpt_hash = "h50"

        def run_one(ctx, s, spec, seed, out):
            calls.append((s, spec)); n = sum(1 for c in calls if c == (s, spec))
            if s == "S4" and n == 1: raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            ok.add(("R50", s, spec, seed))

        class FakeDone:
            def __init__(self, L): pass
            def __call__(self, j): return j in ok
            def base(self, j): return f"{t}/{RA.tag(j)}"

        RUN.Context, RUN.run_one, RUN.record_failure = FakeCtx, run_one, lambda *x: None
        RA.phase_jobs, RA.Done, RA.INFRA_BACKOFF_S = (lambda L, ph, S=None, blocked=None: list(jobs)), FakeDone, 0.01
        RA.worker(L, "validation", 0)
        C = RA.Claims(f"{L.claims}/validation", a.mem_gb)
        assert ok == set(jobs), ok
        att = {RA.tag(j): C.attempts(RA.tag(j)) for j in jobs}
        assert att[RA.tag(jobs[0])].count("start") == 2 and att[RA.tag(jobs[0])].index("oom") == att[RA.tag(jobs[0])].index("start") + 1, att
        assert att[RA.tag(jobs[0])].count("oom") == 1 and C.n_attempts(RA.tag(jobs[0])) == 2
        first = [k for k, v in att.items() if "ctxfail" in v]; assert len(first) == 1 and att[first[0]].index("ctxfail") == 0, att
        assert all(C.n_attempts(k) == v.count("start") for k, v in att.items())
        print("worker: Context failure not counted (backoff), OOM recorded after start and retried alone: ok")
    finally:
        RUN.Context, RUN.run_one, RUN.record_failure = saved["Context"], saved["run_one"], saved["record_failure"]
        RA.phase_jobs, RA.Done, RA.INFRA_BACKOFF_S = saved_ra["phase_jobs"], saved_ra["Done"], saved_ra["INFRA_BACKOFF_S"]
        shutil.rmtree(t, ignore_errors=True)


def test_restart():
    """Items 3 / 4: at a restart a STOP of an earlier run is moved away, the deadline file is rewritten (or removed), and
    given-up jobs get their attempts back (not with --no-retry-failed)."""
    t = tempfile.mkdtemp(prefix="lac_rst_")
    try:
        RA, a, L = _layout(t, "--budget-hours", "100")
        open(f"{t}/STOP", "w").write("x"); json.dump(dict(soft=1.0, hard=2.0), open(f"{L.progress}/deadline.json", "w"))
        assert RA.stop_requested(L)
        C = RA.Claims(f"{L.claims}/final-fixed", 22)
        for k in ("start", "error", "start", "oom"): C.add_attempt("gaveup", k)
        C.add_attempt("once", "start")
        D = RA.Driver(a); D.clear_stop(); D.set_deadline()
        assert not os.path.exists(f"{t}/STOP") and os.path.exists(f"{t}/STOP.previous") and any("STOP" in n for n in D.notes)
        dl = json.load(open(f"{L.progress}/deadline.json")); assert abs(dl["soft"] - D.t0 - 100 * 3600) < 1
        assert RA.stop_requested(L) == ""
        assert D.reset_given_up() == 1 and C.attempts("gaveup") == [] and C.attempts("once") == ["start"]
        RA2, a2, _ = _layout(t, "--no-retry-failed"); D2 = RA.Driver(a2)
        for k in ("start", "start"): C.add_attempt("again", k)
        assert D2.reset_given_up() == 0 and C.given_up("again", 2)
        D2.set_deadline(); assert not os.path.exists(f"{L.progress}/deadline.json"), "deadline of an earlier run inherited"
        print("restart: STOP moved to STOP.previous, deadline rewritten / removed, given-up jobs reset (--no-retry-failed keeps them): ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_phases_continue():
    """Item 8: a failing auxiliary phase (cifar raises, cpu exits) never skips a later phase; final-selected still runs;
    selection incomplete -> exit code 4."""
    t = tempfile.mkdtemp(prefix="lac_ph_")
    import run_all as RA
    fin = RA.finish
    try:
        RA_, a, L = _layout(t, "--cifar-data", t)
        calls = []

        class FD(RA.Driver):
            def prep(self): calls.append("prep"); return True
            def run_jobs(self, ph): calls.append(ph); return True
            def cifar(self): calls.append("cifar"); raise RuntimeError("cifar broke")
            def analysis(self): calls.append("analysis"); return True
            def cpu(self): calls.append("cpu"); raise SystemExit("cpu broke")
            def select(self): calls.append("selection"); return False
            def final_selected(self): calls.append("final-selected"); return True
            def audit(self): calls.append("audit"); return True
            def bench(self): calls.append("bench"); return True
        RA.finish = lambda L, m, code=0, notes=(): code
        sup = RA.audit_supported; RA.audit_supported = lambda: True
        try: D = FD(a); code = D.run()
        finally: RA.audit_supported = sup
        assert calls == RA.PHASES["4090"], calls
        assert code == 4, code
        P = json.load(open(f"{t}/PROGRESS.json")); assert P["cifar"]["state"] == "failed" and P["cpu"]["state"] == "failed", P
        assert os.path.exists(f"{t}/HEARTBEAT") and "pgid" in open(f"{t}/HEARTBEAT").read() and json.load(open(f"{L.progress}/driver.json"))["phases"] == calls
        print("phases: failures of cifar / cpu recorded, every later phase (final-selected, audit, bench) still runs, exit 4: ok")
    finally:
        RA.finish = fin
        shutil.rmtree(t, ignore_errors=True)


def test_finish():
    """Items 5 / 6 / 8: finish returns 3 while a planned phase is not done, packs the checkpoints into ckpts_<machine>.zip
    (DONE: ckpt_zip, run_id), and --finish-only --import Z imports Z."""
    import zipfile
    t = tempfile.mkdtemp(prefix="lac_fin_")
    try:
        RA, a, L = _layout(t)
        json.dump(dict(run_id="r1", phases=["cpu"]), open(f"{L.progress}/driver.json", "w"))
        json.dump({"cpu": {"state": "failed"}}, open(f"{t}/PROGRESS.json", "w"))
        json.dump({"R50": dict(path="x", sha1_12="5cea7ab58893", sha1="y")}, open(f"{t}/CKPTS.json", "w"))
        open(f"{L.ckpt}/source_resnet50_iabn_224.pt", "wb").write(b"iabn")
        open(f"{L.ckpt}/source_resnet50_recal_from_5cea7ab58893.pt", "wb").write(b"recal")
        json.dump({"recal_sha1": "z"}, open(f"{L.ckpt}/source_resnet50_recal_from_5cea7ab58893.pt.json", "w"))
        assert RA.finish(L, "4090", 0, []) == 3
        D = json.load(open(f"{t}/DONE")); assert D["exit_code"] == 3 and D["phases_not_done"] == ["cpu"] and D["run_id"] == "r1"
        names = sorted(zipfile.ZipFile(D["ckpt_zip"]).namelist())
        assert names == ["CKPTS.json", "ckpt/source_resnet50_iabn_224.pt", "ckpt/source_resnet50_recal_from_5cea7ab58893.pt",
                         "ckpt/source_resnet50_recal_from_5cea7ab58893.pt.json"], names
        assert not any(n.endswith(".pt") for n in zipfile.ZipFile(D["zip"]).namelist())
        json.dump({"cpu": {"state": "done"}}, open(f"{t}/PROGRESS.json", "w"))
        assert RA.finish(L, "4090", 0, []) == 0
        z = f"{t}/results_a100_test.zip"
        with zipfile.ZipFile(z, "w") as f: f.writestr("runs/README.txt", "nothing")
        try: RA.main(["--out", t, "--finish-only", "--import", z]); raise AssertionError("finish-only must exit")
        except SystemExit: pass
        imp = json.load(open(f"{L.progress}/imported.json")); assert [v["file"] for v in imp.values()] == ["results_a100_test.zip"], imp
        print("finish: exit 3 while a phase is not done, checkpoint zip in DONE, --finish-only --import imports: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_kit_and_host():
    """Items 6 / 10: the A100 kit comparison (torch build, code hashes, commit) and the GPU budget."""
    import run_all as RA
    import copy
    mine = dict(env=RA.env_now(), code=RA.code_hashes(), git=dict(commit="abc", dirty=False))
    assert len(mine["code"]["family"]) > 10 and mine["code"]["cstats"]
    K = copy.deepcopy(mine); assert RA.compare_kit(K, mine) == ([], [])
    K = copy.deepcopy(mine); K["code"]["family"]["tribe"] = "000000000000"; e, w = RA.compare_kit(K, mine); assert e and "tribe" in e[0]
    K = copy.deepcopy(mine); K["code"]["cstats"] = "x"; assert RA.compare_kit(K, mine)[0]
    K = copy.deepcopy(mine); K["env"] = dict(device_type="cuda", torch="0.0"); assert RA.compare_kit(K, mine)[0]
    K = copy.deepcopy(mine); K["git"]["commit"] = "def"; assert RA.compare_kit(K, mine)[0]
    os.environ["LACTTA_KIT_ALLOW_COMMIT_MISMATCH"] = "1"
    try: e, w = RA.compare_kit(K, mine); assert not e and w
    finally: del os.environ["LACTTA_KIT_ALLOW_COMMIT_MISMATCH"]
    K = copy.deepcopy(mine); del K["code"]; assert RA.compare_kit(K, mine)[0]                  # old kit: refused
    # GPU budget: 4090 refused below 23 GB free; A100 40 / 80 GB
    p = lambda f, t, n="NVIDIA GeForce RTX 4090": dict(free_gb=f, total_gb=t, name=n, count=1)
    assert RA.gpu_budget("4090", p(23.4, 23.6))[:2] == (3, 21.4)
    assert RA.gpu_budget("4090", p(23.6, 23.6))[:2] == (3, 21.6) and RA.gpu_budget("4090", p(23.6, 23.6), 2, 18)[:2] == (2, 18)
    for bad in (p(20.0, 23.6), None):
        try: RA.gpu_budget("4090", bad); raise AssertionError("4090 accepted")
        except SystemExit: pass
    assert RA.gpu_budget("a100", p(78.9, 79.3, "A100-SXM4-80GB"))[:2] == (2, 70.0)
    assert RA.gpu_budget("a100", p(39.0, 39.4, "A100-SXM4-40GB"))[:2] == (1, 36.0)
    try: RA.gpu_budget("a100", p(23.0, 23.6)); raise AssertionError("24-GB card accepted as A100")
    except SystemExit: pass
    print("kit: torch build / code hashes / commit compared; GPU budget 4090 / A100 40 / 80 GB: ok")


def test_equivalence_parse():
    """Item 12: max |differences| of the equivalence tests -> equivalence.json {test: {method: max_abs_diff}}."""
    import run_all as RA
    out = "\n".join([
        "A corruptions: mismatches []", "C lac4-none-tr100-a4-w1-x2: max |log p diff| over 25 batches = 4.77e-07",
        "D class stats max diff: 0.0", "E MemBN / alpha-BN bs64: max |log p diff| = 0.00e+00, MemBN resets 1 vs 1",
        "tent: max |diff| over 12 batches = 1.19e-07", "UniTTA cofa=True gamma=0.05 max_domains=5: 40 batches, max |log p diff| = 2.4e-07; domains",
        "TRIBE (H0 = 0.4, official get_tta_transforms, seed 0): samples passing the entropy filter per batch [3, 0]; "
        "max |log p diff| = 1.0e-06, max |parameter diff| = 2.0e-08; empty-mask batches [1]",
        "  init: |init_style diff| = 0.00e+00, threshold 0.1 vs 0.1"])
    D = RA.parse_max_diffs(out)
    assert D == {"lac4-none-tr100-a4-w1-x2": 4.77e-07, "class stats": 0.0, "MemBN / alpha-BN bs64": 0.0, "tent": 1.19e-07,
                 "UniTTA cofa=True gamma=0.05 max_domains=5": 2.4e-07, "TRIBE (H0 = 0.4, official get_tta_transforms, seed 0)": 1.0e-06,
                 "TRIBE (H0 = 0.4, official get_tta_transforms, seed 0) [parameter diff]": 2.0e-08}, D
    print("equivalence record: max differences parsed: ok")


if __name__ == "__main__":
    test_rule(); test_partial_selection(); test_big_jobs(); test_claims(); test_attempts(); test_worker_attempts(); test_restart()
    test_phases_continue(); test_finish(); test_kit_and_host(); test_equivalence_parse(); test_cifar_npz(); test_selection_file()
