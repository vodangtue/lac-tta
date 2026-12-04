"""CPU checks of the 3-machine split (no GPU, no datasets): the deterministic partition of the final jobs (shard_of),
phase_jobs per machine, the shard machine's wait for the main machine's selection, the kit (write / read on a shard), the
GPU budget on 24 / 40 / 48 / 80 GB, the worker exit after a sticky CUDA error and the job watchdog.
python tests/test_pipeline_shard.py   (also runs under pytest)"""
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import suite  # noqa: E402

os.environ.pop("LACTTA_FETCH_CMD", None)          # never fetch a real selection into a test inbox
import run_all as RA  # noqa: E402

H50 = "5cea7ab58893"


def _layout(t, *extra):
    a = RA.parse_args(["--out", t] + list(extra)); L = RA.Layout(a); L.mk()
    return a, L


def _hours(J): return sum(suite.est_hours(j) for j in J)


def test_partition():
    """Deterministic, disjoint, union = every non-big job, big jobs only in shard 1, weights respected, order-independent;
    final-selected split per family (a partial selection gives the same split of every selected family)."""
    J = suite.phase_jobs("final-fixed", {}); small = {j for j in J if not suite.is_big(j)}; big = {j for j in J if suite.is_big(j)}
    assert big and small
    for n, w in ((3, None), (3, [1, 5, 5]), (2, [2, 1]), (4, None)):
        parts = [RA.shard_of(J, k, n, w) for k in range(1, n + 1)]
        sh = list(J); random.Random(n).shuffle(sh)
        assert [set(RA.shard_of(sh, k, n, w)) for k in range(1, n + 1)] == [set(p) for p in parts], "depends on the input order"
        assert parts == [RA.shard_of(J, k, n, w) for k in range(1, n + 1)]
        nb = [set(p) - big for p in parts]
        assert sum(len(p) for p in nb) == len(small) and set().union(*nb) == small, "not a partition of the non-big jobs"
        assert big <= set(parts[0]) and not any(big & set(p) for p in parts[1:]), "big jobs outside shard 1"
        ww = w or [1] * n; tot = _hours(small)
        for p, x in zip(nb, ww):
            share = _hours(p) / tot; want = x / sum(ww)
            assert abs(share - want) < 0.03, (n, w, share, want)
    assert RA.shard_of(J, 1, 1) == J
    # final-selected: per family; dropping a family (partial selection) leaves the split of the others unchanged
    S = suite.assumed_selection(); g = RA.shard_group("final-selected")
    full = suite.phase_jobs("final-selected", S); blocked = []
    part = suite.phase_jobs("final-selected", {f: v for f, v in S.items() if f != "tribe"}, blocked=blocked)
    assert blocked and set(part) < set(full)
    for k in (1, 2, 3):
        a = {j for j in RA.shard_of(full, k, 3, [1, 5, 5], g) if suite.family(j[2]) != "tribe"}
        assert a == set(RA.shard_of(part, k, 3, [1, 5, 5], g)), "partial selection changes the split"
    assert not set(suite.phase_jobs("final-fixed", {})) & set(full), "final-fixed and final-selected overlap"
    # weight 0 (main machine on an expensive GPU): only the big jobs; the others split as with weights 1,1 on shards 2-3
    for ph, JJ, gg in (("final-fixed", J, None), ("final-selected", full, g)):
        p0 = [RA.shard_of(JJ, k, 3, [0, 1, 1], gg) for k in (1, 2, 3)]
        assert set(p0[0]) == {j for j in JJ if suite.is_big(j)}, ph
        assert set(p0[1]) | set(p0[2]) == {j for j in JJ if not suite.is_big(j)} and not set(p0[1]) & set(p0[2]), ph
        assert p0 == [RA.shard_of(list(reversed(JJ)), k, 3, [0, 1, 1], gg)[::-1] for k in (1, 2, 3)], ph
        assert abs(_hours(p0[1]) - _hours(p0[2])) < 0.05 * _hours(p0[1] + p0[2]), ph
    for k in (2, 3):
        a = {j for j in RA.shard_of(full, k, 3, [0, 1, 1], g) if suite.family(j[2]) != "tribe"}
        assert a == set(RA.shard_of(part, k, 3, [0, 1, 1], g)), "partial selection changes the weight-0 split"
    print("partition: deterministic, order-independent, disjoint, complete, big jobs in shard 1, weights, per-family split: ok")


def test_phase_jobs_shards():
    t = tempfile.mkdtemp(prefix="lac_shj_")
    try:
        aM, LM = _layout(f"{t}/m", "--run-big-here", "--shard", "1/3", "--shard-weights", "1,5,5")
        L2 = _layout(f"{t}/b", "--machine", "shard", "--shard", "2/3", "--shard-weights", "1,5,5")[1]
        L3 = _layout(f"{t}/c", "--machine", "shard", "--shard", "3/3", "--shard-weights", "1,5,5")[1]
        L0 = _layout(f"{t}/u", "--run-big-here")[1]
        S = suite.assumed_selection()
        for ph, s in (("final-fixed", None), ("final-selected", S)):
            allj = RA.phase_jobs(L0, ph, s); parts = [RA.phase_jobs(L, ph, s) for L in (LM, L2, L3)]
            assert sorted(sum(parts, [])) == sorted(allj) and sum(len(p) for p in parts) == len(allj), ph
            assert not any(suite.is_big(j) for j in parts[1] + parts[2]), ph
            assert {j for j in allj if suite.is_big(j)} <= set(parts[0]) and (ph != "final-fixed" or any(suite.is_big(j) for j in parts[0])), ph
            assert all(not set(parts[i]) & set(parts[k]) for i in range(3) for k in range(i + 1, 3)), ph
            assert parts[0] == RA.phase_jobs(LM, ph, s) and [suite.est_hours(j) for j in parts[1]] == sorted((suite.est_hours(j) for j in parts[1]), reverse=True)
        assert RA.phase_jobs(LM, "validation") == RA.phase_jobs(L0, "validation")          # validation is not split
        assert len(RA.phase_jobs(LM, "final-fixed", shard=False)) == len(RA.phase_jobs(L0, "final-fixed"))
        assert RA.PHASES["shard"] == ["prep", "final-fixed", "final-selected"] and RA.MACHINE["shard"]["concurrency"] == 3
        assert "--shard" in RA.Driver(L2.a).passthrough() and L2.a.min_disk_gb == 60 and aM.min_disk_gb == 150
        assert RA.parse_args(["--out", t, "--shard", "1/3", "--shard-weights", "0,1,1"]).shard_weights == [0, 1, 1]
        for bad in (["--machine", "shard"], ["--shard", "2/3"], ["--shard", "1/3", "--shard-weights", "1,2"], ["--shard", "4/3"],
                    ["--shard", "1/3", "--shard-weights", "0,0,0"], ["--shard", "1/3", "--shard-weights", "-1,1,1"],
                    ["--machine", "shard", "--shard", "2/3", "--shard-weights", "1,0,1"]):
            try: RA.parse_args(["--out", t] + bad); raise AssertionError(f"accepted {bad}")
            except SystemExit: pass
        TM, _, _ = RA.status_table(LM, "4090")                       # --run-big-here: no extra "a100" block (big jobs once)
        assert "a100" not in set(TM.phase) and len(TM) == len(set(map(tuple, TM[[c for c in TM.columns if c != "phase"]].astype(str).values))), "duplicate rows"
        assert len(TM) == len(RA.phase_jobs(LM, "validation")) + len(RA.phase_jobs(LM, "final-fixed")), len(TM)
        print("phase_jobs: main / shard machines see disjoint splits whose union is the whole phase; validation unsplit: ok")
    finally:
        shutil.rmtree(t, ignore_errors=True)


def _selection_record(ck=H50, drop=()):
    e, used = {}, {}
    for f, cands in suite.tune().items():
        for m in cands:
            for s in suite.VAL: e[m, s, 0] = 60.0
            for sd in suite.SEEDS: e[m, "RV", sd] = 60.0
    for k in list(e):
        if suite.family(k[0]) in drop: del e[k]
    used = {f"{s}|{m}|{sd}": dict(log_sha1="x", ckpt_hash=ck, code_hash="c", status="ok", precision="amp") for (m, s, sd) in e}
    return suite.selection_record(e, used, partial=True)


def test_shard_selection():
    """A shard refuses final-selected without a selection file (after waiting), accepts one dropped into the inbox, keeps it
    out of runs/ (selection_used.json), the workers' selection(L) reads it, and DONE records shard and digest."""
    t = tempfile.mkdtemp(prefix="lac_shs_"); poll = RA.SELECTION_POLL_S; fin = RA.finish
    try:
        a, L = _layout(t, "--machine", "shard", "--shard", "2/3", "--wait-selection-hours", str(1.5 / 3600))
        json.dump({"R50": dict(path="x", sha1_12=H50, sha1="y")}, open(f"{t}/CKPTS.json", "w"))
        RA.SELECTION_POLL_S = 0.2; ran = []

        class D(RA.Driver):
            def run_jobs(self, ph): ran.append((ph, RA.selection(self.L))); return True
        d = D(a); t0 = time.time()
        assert d.final_selected() is False and not ran and time.time() - t0 >= 1.4
        assert json.load(open(f"{L.progress}/final-selected.json"))["state"] == "refused"
        # a wrong selection (other checkpoint) is rejected; the right one dropped later into the inbox is accepted
        json.dump(_selection_record(ck="000000000000"), open(f"{L.inbox}/selection.json", "w"))
        R = _selection_record(drop=("tribe",))
        def drop(): time.sleep(0.6); json.dump(R, open(f"{L.inbox}/selection.json.tmp", "w")); os.replace(f"{L.inbox}/selection.json.tmp", f"{L.inbox}/selection.json")
        th = threading.Thread(target=drop); th.start()
        a.wait_selection_hours = 30 / 3600; d = D(a)
        assert d.final_selected() is True; th.join()
        assert ran and ran[0][0] == "final-selected" and ran[0][1] == R["selected"] and "tribe" not in ran[0][1]
        assert os.path.exists(f"{t}/selection_used.json") and not os.path.exists(f"{L.runs}/selection.json")
        assert any("rejected" in n for n in d.notes)
        # --selection PATH (any name) is used before the inbox
        json.dump(_selection_record(), open(f"{t}/sel_from_main.json", "w"))
        a2, L2 = _layout(t, "--machine", "shard", "--shard", "2/3", "--selection", f"{t}/sel_from_main.json")
        assert D(a2).wait_selection()["selected"] == _selection_record()["selected"] and RA.selection(L2) == _selection_record()["selected"]
        # finish: zip name, DONE with machine, shard, weights and the digest of the selection used
        json.dump(dict(run_id="r", phases=["final-fixed", "final-selected"], shard=[2, 3], shard_weights=[1, 5, 5]), open(f"{L.progress}/driver.json", "w"))
        import pandas as pd
        RA.status_table = lambda L, m: (pd.DataFrame(), "x", [])        # no runs here; the job list is tested above
        try: code = RA.finish(L2, "shard", 0, [])
        finally: RA.status_table = st_saved
        D_ = json.load(open(f"{t}/DONE"))
        assert D_["machine"] == "shard" and D_["shard"] == "2/3" and D_["zip"].endswith("results_shard_2of3.zip") and "ckpts_shard_2of3" in (D_["ckpt_zip"] or "ckpts_shard_2of3")
        assert D_["selection_digest"] == suite.selection_digest(_selection_record()["selected"]) and D_["selection_file"] == "selection_used.json"
        assert code == 3                                              # phases not done (PROGRESS has no 'done')
        # --finish-only without --shard takes the shard of driver.json
        try: RA.main(["--machine", "shard", "--out", t, "--finish-only"]); raise AssertionError("finish-only must exit")
        except SystemExit: pass
        assert os.path.exists(f"{t}/results_shard_2of3.zip")
        print("shard selection: refused after the wait, wrong checkpoint rejected, inbox file accepted (selection_used.json, "
              "not runs/), --selection first, DONE with shard / digest, zip names: ok")
    finally:
        RA.SELECTION_POLL_S = poll; RA.finish = fin
        shutil.rmtree(t, ignore_errors=True)


st_saved = RA.status_table


def test_kit():
    """write_kit carries the class moments / CASTER statistics of every pinned checkpoint, the pool metadata of runs/ and
    runs_iabn/, the IABN / RECAL checkpoints (+ provenance) and every pin; read_kit on a shard unpacks it and pins R18
    (--ckpt18), IABN and RECAL after checking them against the kit; another R18 is refused; the A100 skips the checkpoints."""
    t = tempfile.mkdtemp(prefix="lac_kit_"); pinned = dict(suite.PINNED)
    try:
        suite.PINNED.clear()                                          # fake checkpoint files
        aM, LM = _layout(f"{t}/main")
        os.makedirs(LM.ckpt, exist_ok=True); os.makedirs(f"{t}/ck", exist_ok=True)
        for n, b in (("r50.pt", b"r50"), ("r18.pt", b"r18"), ("r18_other.pt", b"r18x")): open(f"{t}/ck/{n}", "wb").write(b)
        LM.pin("R50", f"{t}/ck/r50.pt"); LM.pin("R18", f"{t}/ck/r18.pt"); h50 = LM.hashes()["R50"]
        open(f"{LM.ckpt}/source_resnet50_iabn_224.pt", "wb").write(b"iabn"); LM.pin("IABN", f"{LM.ckpt}/source_resnet50_iabn_224.pt", recipe="train_iabn.py")
        rp = f"{LM.ckpt}/source_resnet50_recal_from_{h50}.pt"; open(rp, "wb").write(b"recal"); json.dump({"x": 1}, open(rp + ".json", "w"))
        LM.pin("RECAL", rp, parent=h50); H = LM.hashes()
        for ck, h in H.items():
            open(f"{LM.cache}/cstats_{h}_code_pc100.pt", "wb").write(ck.encode())
            if ck in ("R50", "R18"): open(f"{LM.cache}/caster_{h}_code.pt", "wb").write(ck.encode())
        open(f"{LM.cache}/cstats_ffffffffffff_code_pc100.pt", "wb").write(b"not pinned")
        for sub in ("runs", "runs_iabn"): os.makedirs(f"{LM.out}/{sub}/_poolmeta", exist_ok=True); open(f"{LM.out}/{sub}/_poolmeta/{sub}.npz", "wb").write(b"pm")
        RA.Driver(aM).write_kit(); z = f"{LM.out}/a100_kit.zip"; names = set(zipfile.ZipFile(z).namelist())
        want = {f"cache/cstats_{h}_code_pc100.pt" for h in H.values()} | {f"cache/caster_{H[c]}_code.pt" for c in ("R50", "R18")} | \
            {"runs/_poolmeta/runs.npz", "runs_iabn/_poolmeta/runs_iabn.npz", "ckpt/source_resnet50_iabn_224.pt",
             f"ckpt/source_resnet50_recal_from_{h50}.pt", f"ckpt/source_resnet50_recal_from_{h50}.pt.json", "KIT.json"}
        assert names == want, names ^ want
        K = json.loads(zipfile.ZipFile(z).read("KIT.json")); assert set(K["ckpts"]) == {"R50", "R18", "IABN", "RECAL"} and K["code"] and K["env"]
        # shard: unpack + pins
        aS, LS = _layout(f"{t}/s2", "--machine", "shard", "--shard", "2/3", "--kit", z, "--ckpt", f"{t}/ck/r50.pt", "--ckpt18", f"{t}/ck/r18.pt")
        RA.Driver(aS).read_kit()
        assert LS.hashes() == H and LS.pins()["RECAL"]["parent"] == h50 and LS.pins()["IABN"]["recipe"] == "train_iabn.py"
        assert os.path.exists(f"{LS.ckpt}/source_resnet50_recal_from_{h50}.pt.json") and os.path.exists(f"{LS.runs_iabn}/_poolmeta/runs_iabn.npz")
        assert all(os.path.exists(f"{LS.cache}/cstats_{h}_code_pc100.pt") for h in H.values()) and json.load(open(f"{LS.out}/ENV.json")) == K["env"]
        aX, LX = _layout(f"{t}/s3", "--machine", "shard", "--shard", "3/3", "--kit", z, "--ckpt", f"{t}/ck/r50.pt", "--ckpt18", f"{t}/ck/r18_other.pt")
        try: RA.Driver(aX).read_kit(); raise AssertionError("another R18 accepted")
        except SystemExit as e: assert "R18" in str(e)
        # A100: the same kit, without the checkpoints
        aA, LA = _layout(f"{t}/a100", "--machine", "a100", "--kit", z, "--ckpt", f"{t}/ck/r50.pt")
        RA.Driver(aA).read_kit(); assert not os.listdir(LA.ckpt) and LA.hashes() == {"R50": h50}
        assert os.path.exists(f"{LA.runs}/_poolmeta/runs.npz")
        print("kit: statistics of every pinned checkpoint, pool metadata of runs/ and runs_iabn/, IABN / RECAL files and pins; "
              "shard unpacks and pins them, another R18 refused; A100 reads the same kit: ok")
    finally:
        suite.PINNED.clear(); suite.PINNED.update(pinned)
        shutil.rmtree(t, ignore_errors=True)


def test_gpu_budget():
    p = lambda f, t, n: dict(free_gb=f, total_gb=t, name=n, count=1)
    conc = min(5, max(2, (os.cpu_count() or 6) // 3))
    assert RA.gpu_budget("4090", p(23.6, 23.6, "NVIDIA GeForce RTX 4090"))[:2] == (3, 21.6)              # unchanged
    assert RA.gpu_budget("4090", p(23.6, 23.6, "NVIDIA GeForce RTX 4090"), big_here=True)[:2] == (3, 21.6)
    assert RA.gpu_budget("shard", p(23.6, 23.6, "NVIDIA GeForce RTX 4090"))[:2] == (3, 21.6)
    for f, tot, n in ((39.0, 39.4, "NVIDIA A100-SXM4-40GB"), (44.0, 44.4, "NVIDIA L40S"), (79.0, 79.3, "NVIDIA A100-SXM4-80GB")):
        c, b, notes = RA.gpu_budget("4090", p(f, tot, n), big_here=True)
        assert (c, b) == (conc, round(f - 2, 2)) and b >= suite.MEM_BIG_GB, (n, c, b)
        assert RA.gpu_budget("4090", p(f, tot, n), 4, 30)[:2] == (4, 30)
    try: RA.gpu_budget("4090", p(39.0, 39.4, "A100"), None, 20, big_here=True); raise AssertionError("big jobs not admitted")
    except SystemExit: pass
    try: RA.gpu_budget("4090", p(10.0, 39.4, "A100")); raise AssertionError("busy GPU accepted")
    except SystemExit: pass
    try: RA.gpu_budget("4090", p(20.0, 23.6, "NVIDIA GeForce RTX 4090")); raise AssertionError("4090 with 20 GB free accepted")
    except SystemExit: pass
    print("GPU budget: 4090 / shard unchanged on 24 GB; main on 40 / 48 / 80 GB: free - 2 GB, concurrency min(5, CPUs // 3), "
          "big jobs admitted: ok")


def test_sticky_cuda_and_watchdog():
    for m in ("RuntimeError: CUDA error: an illegal memory access was encountered", "CUDA error: device-side assert triggered",
              "cuDNN error: CUDNN_STATUS_EXECUTION_FAILED", "RuntimeError: CUDA error: an illegal instruction was encountered"):
        assert RA.sticky_cuda(m) and RA.classify_failure(m) == "error", m
    for m in ("torch.OutOfMemoryError: CUDA out of memory.", "RuntimeError: CUDA error: out of memory", "ValueError: shapes"):
        assert not RA.sticky_cuda(m), m
    j_small, j_big = ("R50", "X4", "bn", 0), ("R50", "S1", "sar", 0)
    now = 1_800_000_000.0
    assert RA.watchdog_overdue(dict(t0_epoch=now - 3500), j_small, 1.25, now) < 0                      # min 1 h
    assert RA.watchdog_overdue(dict(t0_epoch=now - 3700), j_small, 1.25, now) > 0
    lim = RA.WATCHDOG_FACTOR * suite.est_hours(j_big) * 1.25 * 3600; assert lim > 3600
    assert RA.watchdog_overdue(dict(t0_epoch=now - lim + 60), j_big, 1.25, now) < 0 < RA.watchdog_overdue(dict(t0_epoch=now - lim - 60), j_big, 1.25, now)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - 7200))
    assert RA.watchdog_overdue(dict(t0=t0), j_small, 1.0, now) > 0 and RA.watchdog_overdue(dict(t0="?"), j_small, 1.0, now) <= 0
    # worker: a sticky CUDA error -> exit 6 after the attempt is recorded; two failed jobs in a row -> exit 6
    import run as RUN
    t = tempfile.mkdtemp(prefix="lac_cuda_")
    saved = dict(Context=RUN.Context, run_one=RUN.run_one, record_failure=RUN.record_failure); saved_ra = dict(phase_jobs=RA.phase_jobs, Done=RA.Done)
    try:
        a, L = _layout(t)
        json.dump({"R50": dict(path="x", sha1_12="h50", sha1="h")}, open(f"{t}/CKPTS.json", "w"))
        jobs = [("R50", "S4", "bn", 0), ("R50", "X4", "bn", 0), ("R50", "X3", "bn", 0)]; msg = ["CUDA error: an illegal memory access was encountered"]

        class FakeCtx:
            def __init__(self, *a, **k): self.ckpt_hash = "h50"

        def run_one(ctx, s, spec, seed, out): raise RuntimeError(msg[0])

        class FakeDone:
            def __init__(self, L): pass
            def __call__(self, j): return False
            def base(self, j): return f"{t}/{RA.tag(j)}"
        RUN.Context, RUN.run_one, RUN.record_failure = FakeCtx, run_one, lambda *x: None
        RA.phase_jobs, RA.Done = (lambda L, ph, S=None, blocked=None: list(jobs)), FakeDone
        try: RA.worker(L, "final-fixed", 0); raise AssertionError("worker went on after a sticky CUDA error")
        except SystemExit as e: assert e.code == RA.WORKER_RESPAWN_EXIT
        C = RA.Claims(f"{L.claims}/final-fixed", a.mem_gb)
        att = [C.attempts(RA.tag(j)) for j in jobs]; assert att[0] == ["start", "error"] and att[1] == att[2] == [], att
        assert not os.listdir(L.claims + "/final-fixed") or not [f for f in os.listdir(L.claims + "/final-fixed") if f.endswith(".claim")]
        msg[0] = "ValueError: shapes do not match"
        try: RA.worker(L, "final-fixed", 1); raise AssertionError("worker went on after 2 failed jobs")
        except SystemExit as e: assert e.code == RA.WORKER_RESPAWN_EXIT
        n = sum(C.attempts(RA.tag(j)).count("error") for j in jobs); assert n == 3, n          # 1 before + 2 in a row
        print("sticky CUDA errors (not OOM) and 2 failed jobs in a row end the worker (exit 6) after recording the attempt; "
              "watchdog limit max(1 h, 6 x estimate x speed): ok")
    finally:
        RUN.Context, RUN.run_one, RUN.record_failure = saved["Context"], saved["run_one"], saved["record_failure"]
        RA.phase_jobs, RA.Done = saved_ra["phase_jobs"], saved_ra["Done"]
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    test_partition(); test_phase_jobs_shards(); test_gpu_budget(); test_sticky_cuda_and_watchdog(); test_kit(); test_shard_selection()
