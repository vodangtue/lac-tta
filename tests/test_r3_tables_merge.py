"""merge_results.py for the sharded rerun (audit round 3): three synthetic result zips (main machine + two shard machines)
are merged and the merged folder builds every table strictly.   python tests/test_r3_tables_merge.py   (pytest too; CPU)

Unlike tests/test_pipeline_tables.py (summary rows only), every run here is a REAL run file pair that passes
run.validate_run: tiny synthetic image pools (pool metadata only), logs that follow the exact batch plan, complete
manifests. Layout as the driver writes it:
  main zip    every validation run, runs/selection.json (made by suite.select; LF line endings as on Linux), shard 1 of
              the final runs and every big TRIBE job, cifar/, analysis/, bench/, refcheck/, equivalence.json,
              sweep_label_stats.json, CKPTS.json
  shard zips  their shard of the final runs (runs/, runs_iabn/), CKPTS.json with the same pins, selection_used.json (the
              selection they used; one of them serialized differently: same digest), no runs/selection.json
Checked: selection.json is copied byte for byte; duplicates are reported and resolved (the copy selection.json references
wins whatever the order of the sources, else the first valid one); a shard's differing equivalence.json does not stop the
merge (the main copy is kept); the strict table build works (tab_cost: bench digest, tab_r18: selected UniTTA row,
tab_selection: caption says LAC is fixed); a shard with another selection, a shard without the main results and
conflicting checkpoint pins are refused; pins fall back to suite.PINNED.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "paper_tools")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import run as RUN  # noqa: E402
import suite  # noqa: E402
import merge_results as MR  # noqa: E402
import test_pipeline_tables as TP  # noqa: E402

CS = "c5" * 8                                           # class-moment hash of the LAC-family runs (one per checkpoint)
ENV = dict(torch="2.8.0", torchvision="0.23.0", device_type="cuda", device_name="synthetic", gpu="synthetic")


def write_pools(d, streams):
    """Tiny synthetic pools (metadata only): 45 classes x 4 images per split, 150 images per real dataset."""
    os.makedirs(d, exist_ok=True); rng = np.random.default_rng(0)
    for s in streams:
        st = RUN.STREAMS[s]; p = RUN.poolmeta_path(d, "resisc45", st)
        if os.path.exists(p): continue
        if st.real: lab = rng.integers(0, 45, 150 * len(st.real)); dom = np.repeat(list(st.real), 150)
        else: lab, dom = np.repeat(np.arange(45), 4), None
        RUN.write_poolmeta(p, lab, dom, "images-" + RUN.pool_key(st))


def write_run(res, job, err, pb, rng):
    """One finished run (log + manifest, valid for run.validate_run) of `job` with error `err` (%) in its runs folder."""
    from make_tables import MECH_COLS
    ck, s, m, sd = job; arch, src, sub = suite.CKPTS[ck]; os.makedirs(f"{res}/{sub}", exist_ok=True)
    pl = pb.plan("resisc45", s, sd); rows = pl["rows"]; n = np.array([r[3] for r in rows]); N = int(n.sum())
    c = int(np.clip(round((1 - err / 100) * N), 1, N - 1)); cor = np.floor(n * c / N).astype(int)
    cor[np.where(cor < n)[0][:c - int(cor.sum())]] += 1; assert cor.sum() == c and (cor <= n).all()
    d = pd.DataFrame(dict(stream=s, method=m, seed=sd, step=np.arange(len(n)), round=[r[0] for r in rows], domain=[r[1] for r in rows],
                          batch=[r[2] for r in rows], n=n, correct=cor, nonfinite=0, runtime_s=1.0, arch=arch))
    if suite.family(m) == "caster": d["accepted"] = rng.random(len(n)) < 0.6             # gate decisions (run.summarize)
    if suite.family(m) == "lac_log":
        for col in MECH_COLS: d[col] = rng.uniform(0, 1, len(n))
    b = RUN.run_base(f"{res}/{sub}", s, m, sd, arch, src); d.to_csv(b + ".csv", index=False)
    man = RUN.make_manifest(s, m, sd, arch, src, TP.H[ck], cstats_sha1=CS if suite.family(m) in RUN.CSTATS_METHODS else None)
    man.update(runner_version=RUN.RUNNER_VERSION, status="ok", precision="amp", nonfinite=0, nonfinite_amp=0, n_batches=pl["n_batches"],
               n_samples=pl["n_samples"], plan_sha1=pl["plan_sha1"], pool_sha1=pl["pool_sha1"], log_sha1=RUN.sha1_file(b + ".csv"),
               runtime_s=1.0, finished="2026-12-02T00:00:00", **ENV)
    json.dump(man, open(b + ".json", "w"), indent=1)
    return b


def zip_dir(d):
    with zipfile.ZipFile(d + ".zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for r, _, fs in os.walk(d):
            for f in fs: z.write(os.path.join(r, f), os.path.relpath(os.path.join(r, f), d))
    return d + ".zip"


def make_sources(tmp, seed=11):
    """The three result folders (main, shard2, shard3) and what the test needs to know about them."""
    rng = np.random.default_rng(seed); main, s2, s3 = (f"{tmp}/{k}" for k in ("main", "shard2", "shard3"))
    TP.make_results(f"{tmp}/fake", seed)                                  # the non-run inputs (cifar, bench, analysis, ...)
    J = suite.all_jobs(TP.TARGET); V = suite.validation_jobs(); final = [j for j in J if j not in set(V)]
    for res in (main, s2, s3):
        for sub in ("runs", "runs_iabn"): write_pools(f"{res}/{sub}/_poolmeta", sorted({j[1] for j in J}))
    pb = RUN.PlanBook([f"{main}/runs/_poolmeta"])
    # main machine: validation, then the selection by the real rule on the real run files
    err = TP.val_errors(rng)
    for j in V: write_run(main, j, float(np.clip(err[j[2], j[1], j[3]], 1, 99)), pb, rng)
    sel = suite.select(f"{main}/runs", planbook=pb, expected_ckpt={("resnet50", "resisc45"): TP.H["R50"]})
    assert sel == TP.TARGET, (sel, TP.TARGET)
    p = f"{main}/runs/selection.json"; raw = open(p, "rb").read().replace(b"\r\n", b"\n"); open(p, "wb").write(raw)   # as written on Linux
    # final runs: shard 1 (and every big job) on the main machine, shards 2 and 3 on the shard machines
    k = 0; where = {}
    for j in final:
        res = main if suite.is_big(j) else (main, s2, s3)[k % 3]; k += not suite.is_big(j)
        where[j] = res; write_run(res, j, float(rng.uniform(3, 95)), pb, rng)
    for rel in ("cifar", "bench", "analysis", "refcheck"): shutil.copytree(f"{tmp}/fake/{rel}", f"{main}/{rel}")
    shutil.copy(f"{tmp}/fake/sweep_label_stats.json", main)
    pins = json.load(open(f"{tmp}/fake/CKPTS.json"))
    for res, root in ((main, "/root/results"), (s2, "/workspace/shard2"), (s3, "/workspace/shard3")):   # same pins, other paths
        json.dump({k_: dict(v, path=f"{root}/ckpt/{k_}.pt") for k_, v in pins.items()}, open(f"{res}/CKPTS.json", "w"))
    json.dump(dict(max_diff=1e-6), open(f"{main}/equivalence.json", "w")); json.dump(dict(max_diff=2e-6), open(f"{s2}/equivalence.json", "w"))
    open(f"{s2}/selection_used.json", "wb").write(raw)                                       # a byte copy
    S = json.loads(raw); open(f"{s3}/selection_used.json", "wb").write(json.dumps(S, indent=4, sort_keys=True).replace("\n", "\r\n").encode())
    # duplicates: (a) a validation run again in shard 2 with ANOTHER log (the selection references the main copy);
    # (b) a final run of shard 2 copied into shard 3 (identical); (c) a final run of the main machine again in shard 3, other log
    dup_a = V[0]; write_run(s2, dup_a, 50.0, pb, rng)
    dup_b = next(j for j in final if where[j] == s2 and j[0] == "R50")
    for ext in (".csv", ".json"): shutil.copy(RUN.run_base(f"{s2}/runs", *dup_b[1:]) + ext, f"{s3}/runs")
    dup_c = next(j for j in final if where[j] == main and j[0] == "R50" and not suite.is_big(j))
    keep_c = RUN.sha1_file(RUN.run_base(f"{main}/runs", *dup_c[1:]) + ".csv"); write_run(s3, dup_c, 50.0, pb, rng)
    return dict(main=main, s2=s2, s3=s3, raw=raw, jobs=J, dup=(dup_a, dup_b, dup_c), keep_c=keep_c)


def expect_exit(fn, *words):
    try: fn()
    except SystemExit as e:
        assert all(w in str(e) for w in words), (words, str(e)); return
    raise AssertionError(f"no SystemExit containing {words}")


def test_merge_three_zips():
    from make_tables import build_all
    tmp = tempfile.mkdtemp(prefix="r3merge_")
    try:
        Q = make_sources(tmp); zips = {k: zip_dir(Q[k]) for k in ("main", "s2", "s3")}
        buf = io.StringIO(); before = set(os.listdir(tempfile.gettempdir()))
        with contextlib.redirect_stdout(buf): MR.main([f"{tmp}/merged", zips["s2"], zips["main"], zips["s3"]])     # a shard given first
        out = buf.getvalue(); M = f"{tmp}/merged"
        # selection.json: the main machine's bytes (LF), not re-serialized; both selection_used.json accepted
        assert open(f"{M}/runs/selection.json", "rb").read() == Q["raw"] and b"\r\n" not in Q["raw"]
        assert "selection_used.json of" in out and "agree" in out
        # every job exactly once, all valid
        R, I = pd.read_csv(f"{M}/runs/summary.csv"), pd.read_csv(f"{M}/runs_iabn/summary.csv")
        assert len(R) + len(I) == len(Q["jobs"]) and set(R.status) | set(I.status) == {"ok"}, (len(R), len(I), len(Q["jobs"]))
        assert not len(pd.read_csv(f"{M}/runs/REJECTED.csv"))
        # duplicates reported and resolved
        a, b, c = Q["dup"]; name = lambda j: os.path.basename(RUN.run_base("x", *j[1:])) + ".json"
        assert "3 duplicate runs" in out, out[:2000]
        la = next(l for l in out.splitlines() if name(a) in l); assert "DIFFERENT logs" in la and "selection.json references" in la and "replaces" in la, la
        lb = next(l for l in out.splitlines() if name(b) in l); assert "identical logs" in lb and "first valid copy" in lb, lb
        lc = next(l for l in out.splitlines() if name(c) in l); assert "DIFFERENT logs" in lc and "first valid copy" in lc and "main" in lc, lc
        Sm = json.loads(Q["raw"]); ka = f"{a[1]}|{a[2]}|{a[3]}"
        assert RUN.sha1_file(RUN.run_base(f"{M}/runs", *a[1:]) + ".csv") == Sm["runs"][ka]["log_sha1"]
        assert RUN.sha1_file(RUN.run_base(f"{M}/runs", *c[1:]) + ".csv") == Q["keep_c"]
        # the shard's differing equivalence.json: the main copy is kept (logged), CKPTS merged (same pins)
        assert json.load(open(f"{M}/equivalence.json")) == dict(max_diff=1e-6) and "kept the main source's" in out
        P = json.load(open(f"{M}/CKPTS.json")); assert {k: v["sha1_12"] for k, v in P.items()} == TP.H and len(P["R50"]["_sources"]) == 3
        left = {x for x in os.listdir(tempfile.gettempdir()) if x.startswith("merge_")} - before
        assert not left, f"temporary extraction folders left: {left}"
        # the merged folder builds every table strictly (cost table: bench digest of the selection, not of the file bytes)
        written, failed, problems = build_all(M, f"{tmp}/tables", allow=False)
        assert not failed and not problems and len([w for w in written if w.endswith(".tex")]) == 21, (failed, problems, written)
        r18 = open(f"{tmp}/tables/tab_r18.tex", encoding="utf-8").read()
        assert r"\uni{}" in r18 and "UniTTA (BDN + COFA)" in r18, "tab_r18: default and selected UniTTA"
        sel = open(f"{tmp}/tables/tab_selection.tex", encoding="utf-8").read()
        assert r"The configuration of \method{} is fixed, not selected" in sel and "transparency" in sel
        # a re-serialized selection.json (CRLF, other indentation: what the merge wrote on Windows before) still builds tab_cost
        p = f"{M}/runs/selection.json"; open(p, "wb").write(json.dumps(json.loads(Q["raw"]), indent=1).replace("\n", "\r\n").encode())
        w, f, pr = build_all(M, f"{tmp}/tables2", allow=False, only=["cost"]); assert w == ["tab_cost.tex"] and not f and not pr
        print(f"merge of 3 zips: {len(R)} + {len(I)} runs, selection byte for byte, duplicates resolved, 21 tables built strictly ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_refusals_and_pins():
    tmp = tempfile.mkdtemp(prefix="r3merge_")
    try:
        S = dict(selected=suite.assumed_selection(), runs={})
        pin = lambda h: {"R50": dict(path="/x", sha1_12=h)}
        os.makedirs(f"{tmp}/main/runs"); json.dump(S, open(f"{tmp}/main/runs/selection.json", "w")); json.dump(pin(suite.PINNED["R50"]), open(f"{tmp}/main/CKPTS.json", "w"))
        os.makedirs(f"{tmp}/bad"); json.dump(dict(selected=dict(S["selected"], unitta="unitta")), open(f"{tmp}/bad/selection_used.json", "w"))
        expect_exit(lambda: MR.main([f"{tmp}/o1", f"{tmp}/main", f"{tmp}/bad"]), "merge refused", "selection_used.json", "unitta", "another selection")
        expect_exit(lambda: MR.main([f"{tmp}/o2", f"{tmp}/bad"]), "merge refused", "main machine's results are missing")
        os.makedirs(f"{tmp}/ck"); json.dump(pin("ffffffffffff"), open(f"{tmp}/ck/CKPTS.json", "w"))
        expect_exit(lambda: MR.main([f"{tmp}/o3", f"{tmp}/main", f"{tmp}/ck"]), "CKPTS.json", "R50")
        # pins for the summary: CKPTS.json, else suite.PINNED for R50 / R18; no pin at all: one checkpoint per role or refuse
        os.makedirs(f"{tmp}/r")
        assert MR.expected_ckpts(f"{tmp}/r", "runs", dict(suite.PINNED)) == {("resnet50", "resisc45"): suite.PINNED["R50"], ("resnet18", "resisc45"): suite.PINNED["R18"]}
        for i, h in enumerate(("aaaaaaaaaaaa", "aaaaaaaaaaaa")): json.dump(dict(stream="V3", source="recal", ckpt_hash=h), open(f"{tmp}/r/{i}.json", "w"))
        assert MR.expected_ckpts(f"{tmp}/r", "runs", dict(suite.PINNED))[("resnet50", "recal")] == "aaaaaaaaaaaa"
        assert MR.expected_ckpts(f"{tmp}/r", "runs", dict(suite.PINNED, RECAL="bbbbbbbbbbbb"))[("resnet50", "recal")] == "bbbbbbbbbbbb"
        json.dump(dict(stream="V3", source="recal", ckpt_hash="cccccccccccc"), open(f"{tmp}/r/2.json", "w"))
        expect_exit(lambda: MR.expected_ckpts(f"{tmp}/r", "runs", dict(suite.PINNED)), "several checkpoints", "no pin")
        print("merge refusals (other selection on a shard, shard without the main results, conflicting pins) and pin fallback ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_refusals_and_pins(); test_merge_three_zips()
