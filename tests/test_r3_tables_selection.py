"""Paper tables with a PARTIAL selection and without CKPTS.json (audit round 3).   python tests/test_r3_tables_selection.py
(also under pytest; CPU, synthetic results of tests/test_pipeline_tables.py)

1. A selection.json in which one family (TRIBE) is still blocked: the strict build refuses it; with --allow-incomplete
   every table is built, the rows of the blocked family are \\pend ("TRIBE (selection pending)"), and MISSING.md names
   the blocked family.
2. Without CKPTS.json the pins fall back to suite.PINNED (R50, R18): the strict build still works, and a run summary or a
   refcheck record of another ResNet-18 checkpoint is refused.
3. The cost table compares suite.selection_digest (not the bytes of selection.json).
"""
import json
import os
import shutil
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "paper_tools")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import suite  # noqa: E402
import test_pipeline_tables as TP  # noqa: E402


def test_partial_selection_and_pins():
    from make_tables import build_all
    tmp = tempfile.mkdtemp(prefix="r3sel_")
    try:
        TP.make_results(f"{tmp}/base", 9)
        fresh = lambda name: shutil.copytree(f"{tmp}/base", f"{tmp}/{name}")
        # ---- 1. partial selection: TRIBE blocked by a missing validation run
        res = fresh("partial"); p = f"{res}/runs/selection.json"; S = json.load(open(p))
        del S["selected"]["tribe"]; S.update(complete=False, pending_families=["tribe"], missing=[["V3", "tribe", 0]])
        S["runs"] = {k: v for k, v in S["runs"].items() if k not in suite._family_runs("tribe")}
        json.dump(S, open(p, "w"), indent=1)
        try: build_all(res, f"{tmp}/strict"); raise AssertionError("partial selection accepted by the strict build")
        except (RuntimeError, SystemExit) as e: assert "incomplete selection" in str(e), str(e)
        written, failed, problems = build_all(res, f"{tmp}/inc", allow=True)
        # every run-based table is written (pending rows are \pend); the cost table is not: its bench belongs to another selection
        assert list(failed) == ["tab_cost.tex"] and "another selection.json" in failed["tab_cost.tex"], failed
        assert {"tab_lac_main.tex", "tab_main_short.tex", "tab_r18.tex", "tab_selection.tex", "tab_heldout.tex", "tab_seeds.tex"} <= set(written)
        miss = open(f"{tmp}/inc/MISSING.md").read()
        assert "selection.json is partial" in miss and "['tribe']" in miss and "tribe:selection=pending" in miss, miss[:500]
        main = open(f"{tmp}/inc/tab_lac_main.tex", encoding="utf-8").read()
        row = next(l for l in main.split("\n") if l.startswith("TRIBE (selection pending)")); assert row.count(r"\pend") == 12, row
        assert r"TRIBE$^\ast$" in main and r"\uni{}" in main and "Selection pending: TRIBE." in main      # the other rows are complete
        assert "tribe" not in json.load(open(f"{tmp}/inc/BUILD.json"))["selection"]
        # the selected rows of the other families are complete: no problem mentions them
        assert not [x for x in problems if "unitta" in x or "caster" in x or "lame" in x], problems
        # ---- 2. no CKPTS.json: pins fall back to suite.PINNED
        res = fresh("nopins"); os.remove(f"{res}/CKPTS.json")
        w, f, pr = build_all(res, f"{tmp}/np1", only=["refcheck", "cost", "r18"]); assert len(w) == 3 and not f and not pr
        j = f"{res}/refcheck/resnet18-R18.json"; rec = json.load(open(j)); rec["ckpt_sha1"] = "f" * 40; json.dump(rec, open(j, "w"))
        try: build_all(res, f"{tmp}/np2", only=["refcheck"]); raise AssertionError("refcheck of another checkpoint accepted")
        except SystemExit as e: assert "pinned " + suite.PINNED["R18"] in str(e), str(e)
        res = fresh("nopins2"); os.remove(f"{res}/CKPTS.json"); R = pd.read_csv(f"{res}/runs/summary.csv")
        R.loc[R.arch == "resnet18", "ckpt_hash"] = "eeeeeeeeeeee"; R.to_csv(f"{res}/runs/summary.csv", index=False)
        try: build_all(res, f"{tmp}/np3", only=["r18"]); raise AssertionError("runs of an unpinned ResNet-18 checkpoint accepted")
        except SystemExit as e: assert "resnet18" in str(e) and "pinned " + suite.PINNED["R18"] in str(e), str(e)
        # ---- 3. bench digest: independent of the serialization of selection.json, sensitive to the selection
        B = pd.read_csv(f"{tmp}/base/bench/bench_resnet50.csv"); S = json.load(open(f"{tmp}/base/runs/selection.json"))
        assert set(B.selection_sha1) == {suite.selection_digest(S["selected"])}
        assert suite.selection_digest(dict(reversed(list(S["selected"].items())))) == suite.selection_digest(S["selected"])
        assert suite.selection_digest(dict(S["selected"], tribe="tribe:lr=0.0001")) != suite.selection_digest(S["selected"])
        print("tables: partial selection (--allow-incomplete, MISSING.md), pin fallback to suite.PINNED, bench selection digest ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_partial_selection_and_pins()
