"""Robustness of the paper generators (audit round 2), on the synthetic results of tests/test_pipeline_tables.py: a missing
main-table cell gives the clean "incomplete" exit (main statistics computed inside the job), non-finite values are missing
cells (summary errors, bench times, CASTER gate statistics), the same logical job twice stops the build, a bench made with
another selection.json is refused, refcheck records are required.
  python tests/test_r2tab_tables.py   (also under pytest; CPU, no data)"""
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "paper_tools")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_pipeline_tables as TP  # noqa: E402
from make_tables import build_all  # noqa: E402


def expect_exit(fn, *words):
    try: fn()
    except SystemExit as e:
        for w in words: assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f"no SystemExit (expected {words})")


def test_robustness():
    tmp = tempfile.mkdtemp(prefix="r2tab_"); n = [0]

    def fresh(name):
        res = f"{tmp}/{name}"; shutil.copytree(f"{tmp}/base", res); return res

    def out():
        n[0] += 1; return f"{tmp}/out{n[0]}"

    def summary(res, fn):
        R = pd.read_csv(f"{res}/runs/summary.csv"); fn(R); R.to_csv(f"{res}/runs/summary.csv", index=False)
    try:
        TP.make_results(f"{tmp}/base", 7)
        sel = lambda R: (R.method == "bn") & (R.stream == "S1") & (R.seed == 1)
        res = fresh("miss"); R = pd.read_csv(f"{res}/runs/summary.csv"); R[~sel(R)].to_csv(f"{res}/runs/summary.csv", index=False)
        expect_exit(lambda: build_all(res, out(), only=["lac_main"]), "tab_lac_main.tex: incomplete", "bn S1 seeds [1]")
        w, f, p = build_all(res, out(), allow=True, only=["lac_main", "main_short"]); assert len(p) == 1, p          # problems de-duplicated
        res = fresh("nan"); summary(res, lambda R: R.__setitem__("err", R.err.where(~sel(R), np.nan)))
        expect_exit(lambda: build_all(res, out(), only=["lac_main"]), "incomplete")
        res = fresh("dup"); R = pd.read_csv(f"{res}/runs/summary.csv"); pd.concat([R, R.iloc[[10]]]).to_csv(f"{res}/runs/summary.csv", index=False)
        expect_exit(lambda: build_all(res, out(), only=["seeds"]), "more than once")
        res = fresh("bench"); B = pd.read_csv(f"{res}/bench/bench_resnet50.csv"); B.loc[3, "ms_per_image"] = np.inf
        B.to_csv(f"{res}/bench/bench_resnet50.csv", index=False)
        expect_exit(lambda: build_all(res, out(), only=["cost"]), "tab_cost.tex: incomplete", "ms_per_image")
        res = fresh("benchsel"); B = pd.read_csv(f"{res}/bench/bench_resnet50.csv"); B["selection_sha1"] = "0" * 40
        B.to_csv(f"{res}/bench/bench_resnet50.csv", index=False)
        expect_exit(lambda: build_all(res, out(), only=["cost"]), "another selection.json")
        res = fresh("caster"); summary(res, lambda R: R.__setitem__("accept_rate", R.accept_rate.where(~((R.stream == "X3") & (R.seed == 0)), np.nan)))
        expect_exit(lambda: build_all(res, out(), only=["caster_accept"]), "tab_caster_accept.tex: incomplete", "accept_rate")
        res = fresh("ref"); os.remove(f"{res}/refcheck/resnet18-R18.json")
        expect_exit(lambda: build_all(res, out(), only=["refcheck"]), "tab_refcheck.tex: incomplete", "--refcheck --role R18")
        print("make_tables robustness: incomplete exits, non-finite values, duplicates, bench selection, CASTER statistics, refcheck ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_robustness()
