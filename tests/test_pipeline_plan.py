"""Dry run of the plan generator (CPU, no data): job counts per phase, estimated GPU-hours, reconciliation with the
paper inventory (plans/paper_full_jobs.csv), coverage of every table cell, A100 jobs.
  python tests/test_pipeline_plan.py     (also runs under pytest)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import suite  # noqa: E402
import make_plan as MP  # noqa: E402


def test_plan():
    S = suite.assumed_selection()
    rows = MP.build(S, True); T, tot = MP.summarize(rows)
    rec = MP.reconcile(rows)
    assert rec.get("unexplained") == [], rec
    assert rec["only_in_inventory"] == {"lac_mem (variant dropped)": 107, "RoTTA optimizer profile (RoTTA official only)": 28}, rec
    assert rec["only_in_plan"] == {"V-fix seeds 1-2 for tab_2x2 (three seeds in every cell)": 8,
                                   "EATA d_margin 0.4 candidate (official 0.05 is the default)": 7,
                                   "SAR without model recovery candidate (official reset constant 0.2 is the default)": 7,
                                   "selected UniTTA on ResNet-18 for tab_r18 (the paper's UniTTA-dagger row)": 24}, rec
    n = {ph: d["jobs"] for ph, d in T.items()}
    assert sum(n[p] for p in ("validation", "final-fixed", "final-selected", "a100")) == rec["plan"] == 1909, n
    assert (n["validation"], n["final-fixed"], n["final-selected"]) == (376, 1000, 503), n
    # tab_r18 shows the selected UniTTA (the paper's UniTTA-dagger): 8 streams x 3 seeds on ResNet-18, selection-dependent
    r18u = [r for r in rows if r["ck"] == "R18" and r["spec"] == S["unitta"] and "r18" in r["tables"].split(";")]
    assert "@unitta" in suite.R18_ROWS and len(r18u) == 24 and all(r["phase"] == "final-selected" for r in r18u)
    assert {r["stream"] for r in r18u} == set(suite.R18_STREAMS)
    assert abs(T["final-selected"]["a100_h"] - 19.89) < 0.01 and abs(tot["gpu_h_4090"] - 93.9) < 0.05, (T["final-selected"], tot)
    assert n["validation"] + sum(1 for r in rows if r["origin_phase"] == "validation" and r["big_gpu"]) == len(suite.validation_jobs()) == 385
    big = [r for r in rows if r["big_gpu"]]
    assert len(big) == n["a100"] == 30 and all(r["spec"].startswith("tribe") and r["arch"] == "resnet50" for r in big)
    # big = ResNet-50 TRIBE, batch > 16, RESISC45-pool stream (V3 / V5 ran out of memory on a 4090); real-image TRIBE stays
    from lac.streams import STREAMS
    assert {r["stream"] for r in big} == suite.big_streams() == {"S1", "S3", "D1", "D2", "D3", "D4-i", "D4-s64", "V1L", "V3", "V5"}
    assert all(STREAMS[r["stream"]].batch_size > 16 and not STREAMS[r["stream"]].real for r in big)
    assert not any(r["big_gpu"] for r in rows if r["stream"] in ("X1", "X3", "H1", "H3", "XC-iid", "S4", "V4", "RV"))
    assert sum(1 for r in big if r["origin_phase"] == "validation") == 9
    # LAC is fixed: its templates do not depend on the selection (final-fixed), its candidates are still on validation
    assert not any(r["depends_on_selection"] and suite.family(r["spec"]) in ("lac", "lac_log", "lac_oracle") for r in rows)
    assert sum(1 for r in rows if r["origin_phase"] == "validation" and r["spec"].startswith("lac")) == len(suite.TUNE["lac"]) * 7
    assert n["cifar"] == 72 and n["analysis"] == 6
    # no lac_mem anywhere; three seeds for every table cell; every table cell is planned
    assert not any(r["spec"].startswith("lac_mem") for r in rows)
    planned = {(r["ck"], r["stream"], r["spec"], r["seed"]) for r in rows}
    for t, blocks in suite.TABLES.items():
        for ck, temps, streams in blocks:
            for tp in temps:
                spec = suite.resolve(tp, S)
                for s in streams:
                    for sd in suite.SEEDS: assert (ck, s, spec, sd) in planned, (t, ck, s, spec, sd)
    # selection-dependent jobs follow the selection: another TRIBE lr adds its runs (and big jobs)
    S2 = dict(S, tribe=suite.canon("tribe:lr=0.0005")); rows2 = MP.build(S2, True)
    extra = {(r["ck"], r["stream"], r["spec"], r["seed"]) for r in rows2} - planned
    assert extra and all(j[2] == suite.canon("tribe:lr=0.0005") for j in extra) and sum(1 for r in rows2 if r["big_gpu"]) == 30 + 21
    # a LAC candidate in the selection changes nothing (LAC is fixed)
    S3 = dict(S, lac=suite.canon("lac:alpha=16"))
    assert {(r["ck"], r["stream"], r["spec"], r["seed"]) for r in MP.build(S3, True)} == planned
    for ph in ("validation", "final-fixed", "final-selected", "a100"): assert T[ph]["a100_h"] > 0
    print("plan: jobs per phase", {k: v["jobs"] for k, v in T.items()})
    print("plan: A100-equivalent GPU-h per phase", {k: v["a100_h"] for k, v in T.items()})
    print(f"plan: 4090 {tot['gpu_h_4090']} GPU-h (~{tot['wall_h_4090']} h wall, assumed speed {tot['speed_4090_vs_a100']}x A100); "
          f"A100 phase {tot['gpu_h_a100']} GPU-h; reconciliation with the inventory ok")


if __name__ == "__main__":
    test_plan()
