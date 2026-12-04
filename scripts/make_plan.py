"""Job plan of the full rerun, generated from the definitions in suite.py and reconciled with the paper inventory.

  python scripts/make_plan.py                       # writes plans/paper_full/{jobs.csv,tasks.csv,plan.json,PLAN.md}
  python scripts/make_plan.py --dry-run             # prints job counts per phase and estimated GPU-hours, writes nothing
  python scripts/make_plan.py --selection RES/runs/selection.json    # resolve the selection-dependent jobs with a real selection

Phases (in the order run_all.py executes them on the RTX 4090; the A100 phase runs on a separate machine):
  prep            host checks (GPU memory, RAM, disk), tests incl. data / runner tests and the equivalence tests (max
                  differences -> <out>/equivalence.json), checkpoint pins (R50, R18), image pools / class statistics / CASTER
                  statistics, IABN source (train_iabn.py), BN-recalibrated checkpoint (scripts/build_recal.py, built once,
                  pinned), reference checks (run.py --refcheck for R50, R18, IABN, RECAL), GPU smoke tests, A100 kit
  validation      every candidate of suite.TUNE on V1L, V3, V4, V5 (seed 0) and RV (seeds 0-2); LAC's candidates are
                  reported only (LAC is fixed: suite.FIXED)
  final-fixed     table runs whose spec does not depend on the selection (literal rows and rows of the fixed LAC; they run
                  while the selection is pending)
  cifar           CIFAR-100-C in the official UniTTA code (6 methods x C1-C4 x seeds 0-2)
  analysis        analysis.py (affine residual, code spread) for ResNet-50 and ResNet-18, seeds 0-2
  cpu             sweep label statistics (scripts/sweep_label_stats.py), fig_corruptions.png (scripts/render_corruptions.py)
  selection       suite.select --partial -> runs/selection.json (per family: a missing validation run blocks only its
                  family's selected jobs); waits for the A100 validation runs, then runs missing big ones alone here
  final-selected  table runs of the selected configurations (resolved with selection.json)
  audit           audit/grad_audit.py, audit/bbn_audit.py, audit/caster_controls.py with the selected specs -> <out>/audit
  bench           bench.py alone on the GPU (cost table)
  finish          summaries, STATUS, paper tables, results zip, DONE marker
  a100            ResNet-50 TRIBE jobs with batch size > 16 on RESISC45-pool streams (suite.is_big: S1, S3, D1-D4, V1L, V3,
                  V5), which need more than 24 GB (separate A100 session)
The selection-dependent phase is resolved with ASSUMED_SELECTION (the paper's current selection) unless --selection is given.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import suite  # noqa: E402

INVENTORY = os.path.join(HERE, "plans", "paper_full_jobs.csv")
OUTDIR = os.path.join(HERE, "plans", "paper_full")
# 4090 vs A100 (assumption, not measured): time per image on one 4090 = 1.25 x A100; three concurrent jobs give ~1.3x the
# throughput of one job on the same GPU (overlap of CPU work, small kernels).
SPEED_4090 = 1.25
CONCURRENCY_GAIN = 1.3
TASKS = [  # (phase, task, gpu, A100-hours estimate, command template)
    ("prep", "host checks: free GPU memory (4090 >= 23 GB; A100 40 / 80 GB), RAM >= 48 GB, disk >= 150 GB", False, 0.0, "run_all.py"),
    ("prep", "unit, pipeline, data, runner tests", False, 0.0, "tests/test_units.py, test_pipeline_*, test_data_*, test_runner_*, test_r2orch_*"),
    ("prep", "equivalence tests (official code, research code) -> equivalence.json", False, 0.0, "tests/equivalence_*.py, tests/test_baselines_aug.py"),
    ("prep", "pin checkpoints R50 / R18", False, 0.0, "run_all.py (sha1 prefixes 5cea7ab58893 / 8142a42d3495)"),
    ("prep", "pools, class statistics, CASTER statistics (R50, R18)", True, 0.5, "suite.py --prep ..."),
    ("prep", "IABN source for NOTE", True, 0.5, "train_iabn.py --out <out>/ckpt/source_resnet50_iabn_224.pt"),
    ("prep", "BN-recalibrated checkpoint (built once, pinned)", True, 0.05, "scripts/build_recal.py --ckpt R50 --out <out>/ckpt"),
    ("prep", "reference checks R50, R18, IABN, RECAL (clean accuracy, BN agreement)", True, 0.1, "run.py --refcheck -> <out>/refcheck"),
    ("prep", "GPU smoke tests (all families, fp32 retry) + CIFAR smoke", True, 0.2, "smoke.py; cifar/run_cifar.py --check / --smoke"),
    ("selection", "validation selection", False, 0.0, "suite.py --select"),
    ("cifar", "CIFAR-100-C, 6 methods x C1-C4 x 3 seeds (72 runs)", True, 4.0, "cifar/run_cifar.py"),
    ("analysis", "analysis.py R50 + R18 x seeds 0-2 (6 runs)", True, 1.2, "analysis.py --arch A --seed k"),
    ("cpu", "sweep label statistics", False, 0.0, "scripts/sweep_label_stats.py"),
    ("cpu", "fig_corruptions.png", False, 0.0, "scripts/render_corruptions.py"),
    ("audit", "gradient / Balanced-BN / CASTER audits with the selected specs", True, 0.1, "audit/*.py --out <out>/audit --spec ..."),
    ("bench", "cost benchmark (alone on the GPU)", True, 0.4, "bench.py --runs <out>/runs"),
    ("finish", "summaries, STATUS, tables, zip, DONE", False, 0.0, "run_all.py --finish-only"),
]


def tables_of_jobs(S):
    """job -> sorted list of the tables that use it."""
    use = defaultdict(set)
    for j in suite.validation_jobs(): use[j].add("selection")
    for t, blocks in suite.TABLES.items():
        for ck, rows, streams in blocks:
            for r in rows:
                spec = suite.resolve(r, S)
                if spec == "note_iabn": continue
                for s in streams:
                    for sd in suite.SEEDS: use[(ck, s, spec, sd)].add(t)
    return {k: sorted(v) for k, v in use.items()}


def build(S, assumed):
    use = tables_of_jobs(S); rows = []
    for ph in ("validation", "final-fixed", "final-selected"):
        for j in suite.phase_jobs(ph, S):
            ck, s, spec, sd = j
            rows.append(dict(phase="a100" if suite.is_big(j) else ph, origin_phase=ph, ck=ck, arch=suite.CKPTS[ck][0], source=suite.CKPTS[ck][1],
                             runs_dir=suite.CKPTS[ck][2], stream=s, spec=spec, seed=sd, big_gpu=suite.is_big(j),
                             depends_on_selection=(ph == "final-selected"), spec_assumed=assumed and ph == "final-selected",
                             tables=";".join(use.get(j, [])), est_a100_h=round(suite.est_hours(j), 4)))
    return rows


def reconcile(rows):
    """Compare with the inventory (plans/paper_full_jobs.csv): required blocks, lac_mem removed."""
    import pandas as pd
    if not os.path.exists(INVENTORY): return dict(note="inventory not found")
    inv = pd.read_csv(INVENTORY)
    inv = inv[(inv.tool == "run.py") & ~inv.block.str.startswith("OPT")]
    ckmap = lambda c: "R50" if c.startswith("R50") else "R18" if c.startswith("R18") else "IABN" if c.startswith("IABN") else "RECAL"
    I = {(ckmap(r.ckpt), r.stream, suite.canon(r.method) if suite.family(r.method) != "lac_mem" else r.method, int(r.seed))
         for r in inv.itertuples()}
    P = {(r["ck"], r["stream"], r["spec"], r["seed"]) for r in rows}
    only_inv, only_plan = sorted(I - P), sorted(P - I)
    why = Counter()
    for j in only_inv:
        why["lac_mem (variant dropped)" if suite.family(j[2]) == "lac_mem" else
            "RoTTA optimizer profile (RoTTA official only)" if j[2].startswith("rotta:") else "other (CHECK)"] += 1
    add = Counter()
    for j in only_plan:
        add["V-fix seeds 1-2 for tab_2x2 (three seeds in every cell)" if j[1] == "V5" and j[3] in (1, 2) else
            "selected UniTTA on ResNet-18 for tab_r18 (the paper's UniTTA-dagger row)" if _r18_unitta(j) else
            "EATA d_margin 0.4 candidate (official 0.05 is the default)" if _eata_dm(j) else
            "SAR without model recovery candidate (official reset constant 0.2 is the default)" if _sar_rc(j) else "other (CHECK)"] += 1
    return dict(inventory_required=len(I), plan=len(P), only_in_inventory=dict(why), only_in_plan=dict(add),
                unexplained=[list(j) for j in only_inv + only_plan if
                             not (suite.family(j[2]) == "lac_mem" or j[2].startswith("rotta:") or (j[1] == "V5" and j[3] in (1, 2))
                                  or _r18_unitta(j) or _eata_dm(j) or _sar_rc(j))][:50])


def _sar_rc(j):
    """SAR's model-recovery candidate (suite.TUNE): reset_constant 0 never resets (official default 0.2)."""
    return j[2] == suite.canon("sar:reset_constant=0")


def _eata_dm(j):
    """EATA's d_margin candidate (suite.TUNE): the official default is 0.05, the research code used 0.4."""
    return j[2] == suite.canon("eata:d_margin=0.4")


def _r18_unitta(j):
    """tab_r18 shows the selected UniTTA ("@unitta" in suite.R18_ROWS; the inventory had only the default one there)."""
    return j[0] == "R18" and suite.family(j[2]) == "unitta" and j[2] != suite.canon("unitta") and j[1] in suite.R18_STREAMS


def spec_check(specs):
    """Specs that the current run.py cannot build (method name unknown to make_method, or option not parseable)."""
    import re
    src = open(os.path.join(HERE, "run.py"), encoding="utf-8").read()
    names = set(re.findall(r'name == "([a-z_0-9]+)"', src)) | {n for grp in re.findall(r'name in \(([^)]*)\)', src) for n in re.findall(r'"([a-z_0-9]+)"', grp)}
    try:
        import run as RUN
        parse = RUN.parse_spec
    except Exception:
        parse = None
    bad = {}
    for sp in sorted(set(specs)):
        n = suite.family(sp)
        if n not in names and n != "note_iabn": bad[sp] = "method not in run.make_method"; continue
        if parse:
            try: parse(sp)
            except Exception as e: bad[sp] = f"run.parse_spec fails ({type(e).__name__}: {e})"
    return bad


def summarize(rows, speed=SPEED_4090, gain=CONCURRENCY_GAIN):
    by = defaultdict(lambda: [0, 0.0])
    for r in rows: by[r["phase"]][0] += 1; by[r["phase"]][1] += r["est_a100_h"]
    T = {ph: dict(jobs=n, a100_h=round(h, 2)) for ph, (n, h) in by.items()}
    for ph, task, gpu, h, _ in TASKS:
        d = T.setdefault(ph, dict(jobs=0, a100_h=0.0)); d["a100_h"] = round(d["a100_h"] + h, 2); d.setdefault("tasks", []).append(task)
    T["cifar"]["jobs"] = len(suite.CIFAR["scen"]) * len(suite.CIFAR["methods"]) * len(suite.CIFAR["seeds"])
    T["analysis"]["jobs"] = 6
    g4090 = sum(v["a100_h"] for k, v in T.items() if k != "a100")
    return T, dict(gpu_h_4090_a100_equiv=round(g4090, 1), gpu_h_4090=round(g4090 * speed, 1), wall_h_4090=round(g4090 * speed / gain, 1),
                   gpu_h_a100=round(T.get("a100", {}).get("a100_h", 0.0), 1), speed_4090_vs_a100=speed, concurrency_gain=gain)


ORDER = ["prep", "validation", "final-fixed", "cifar", "analysis", "cpu", "selection", "final-selected", "audit", "bench", "finish", "a100"]


def report(T, tot, rec, bad, assumed, S):
    L = ["# Full-rerun plan (generated by scripts/make_plan.py; do not edit)", "",
         f"Selection used to resolve the selection-dependent jobs: {'ASSUMED (the paper' + chr(39) + 's current selection)' if assumed else 'selection.json'}: "
         + ", ".join(f"{k}={v}" for k, v in S.items() if v != suite.default_selection()[k]) + " (other families: default).", "",
         "| Phase | Jobs | A100-equivalent GPU-h | Tasks |", "|---|---:|---:|---|"]
    for ph in ORDER:
        if ph in T: L.append(f"| {ph} | {T[ph]['jobs']} | {T[ph]['a100_h']:.2f} | {'; '.join(T[ph].get('tasks', []))} |")
    L += ["", f"* RTX 4090 machine: {tot['gpu_h_4090_a100_equiv']} A100-equivalent GPU-h; assuming a 4090 needs {tot['speed_4090_vs_a100']}x the "
          f"A100 time per image: **{tot['gpu_h_4090']} GPU-h**, about **{tot['wall_h_4090']} h wall time** with 3 concurrent jobs "
          f"(assumed throughput gain {tot['concurrency_gain']}x; not measured).",
          f"* A100 phase (TRIBE, ResNet-50, batch > 16, RESISC45-pool streams {sorted(suite.big_streams())}): "
          f"**{tot['gpu_h_a100']} A100 GPU-h** (two jobs at a time on an 80-GB card, one on a 40-GB card).",
          f"* LAC is fixed ({suite.FIXED}); its design candidates run on validation for the report only.",
          "* Contingency: if TRIBE's selection is not the default, the selected TRIBE spec adds its big jobs (a second A100 "
          "session with --selection) and about 9 h on the 4090; other families add 1-3 h.", "",
          "## Reconciliation with plans/paper_full_jobs.csv (required blocks)", "", "```", json.dumps(rec, indent=1), "```", "",
          "## Candidates of the inventory that were dropped", ""]
    L += [f"* {f}: {c} -- {w}" for f, c, w in suite.TUNE_DROPPED]
    L += ["", "## Specs the current run.py cannot build yet (ported by other work packages)", ""]
    L += [f"* `{k}`: {v}" for k, v in bad.items()] or ["* none"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--selection", default=None)
    ap.add_argument("--out", default=OUTDIR); ap.add_argument("--speed", type=float, default=SPEED_4090)
    a = ap.parse_args()
    if a.selection:
        S = suite.load_selection_file(a.selection, partial=False)["selected"]; assumed = False
    else:
        S = suite.assumed_selection(); assumed = True
    rows = build(S, assumed); T, tot = summarize(rows, a.speed)
    rec = reconcile(rows); bad = spec_check([r["spec"] for r in rows])
    txt = report(T, tot, rec, bad, assumed, S)
    if a.dry_run:
        print(txt); return T, tot, rec
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "jobs.csv"), index=False)
    pd.DataFrame([dict(phase=p, task=t, gpu=g, est_a100_h=h, command=c) for p, t, g, h, c in TASKS]).to_csv(os.path.join(a.out, "tasks.csv"), index=False)
    json.dump(dict(order=ORDER, phases=T, totals=tot, reconciliation=rec, unbuildable_specs=bad, selection=S, selection_assumed=assumed,
                   grid_sha1=suite.tune_grid_sha1(), tune=suite.TUNE, dropped=suite.TUNE_DROPPED), open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    open(os.path.join(a.out, "PLAN.md"), "w", encoding="utf-8").write(txt)
    print(txt)
    return T, tot, rec


if __name__ == "__main__":
    main()
