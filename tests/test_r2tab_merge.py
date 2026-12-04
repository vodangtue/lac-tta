"""merge_results.py (audit round 2): CKPTS.json merged per key, extra folders / files merged with conflict checks, zip
extraction folders removed.   python tests/test_r2tab_merge.py   (also under pytest; CPU, no data)"""
import json
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "paper_tools"))
import merge_results as MR  # noqa: E402

SHA = {"R50": "5cea7ab58893" + "1" * 28, "R18": "8142a42d3495" + "2" * 28, "IABN": "c0ffee000000" + "3" * 28, "RECAL": "deadbeef0000" + "4" * 28}
PIN_4090 = {k: dict(path=f"/root/results/ckpt/{k}.pt", sha1_12=v[:12], sha1=v, pinned="2026-12-02 03:10:11", **({"recal_of": "R50"} if k == "RECAL" else {}))
            for k, v in SHA.items()}
PIN_A100 = {"R50": dict(path="/workspace/ckpt/source_resnet50_hf_224.pt", sha1_12=SHA["R50"][:12], sha1=SHA["R50"], pinned="2026-12-03 18:00:00")}


def test_ckpts_union_and_conflict():
    M = MR.merge_ckpts([("4090", PIN_4090), ("a100", PIN_A100)])
    assert set(M) == {"R50", "R18", "IABN", "RECAL"}
    assert M["R50"]["path"] == PIN_4090["R50"]["path"] and M["R50"]["_sources"] == ["4090", "a100"]   # first source kept
    assert MR.merge_ckpts([("a100", PIN_A100), ("4090", PIN_4090)])["R18"]["sha1_12"] == SHA["R18"][:12]
    only12 = {"R50": dict(path="/x", sha1_12=SHA["R50"][:12])}                       # a record with only sha1_12 is compatible
    assert MR.merge_ckpts([("a", only12), ("b", PIN_A100)])["R50"]["sha1"] == SHA["R50"]
    bad = {"R50": dict(PIN_A100["R50"], sha1="5cea7ab58893" + "9" * 28)}               # same prefix, other full hash
    for P in (bad, {"R50": dict(PIN_A100["R50"], sha1_12="ffffffffffff", sha1="ffffffffffff" + "0" * 28)}):
        try: MR.merge_ckpts([("4090", PIN_4090), ("a100", P)]); raise AssertionError("conflicting pins accepted")
        except SystemExit as e: assert "R50" in str(e)


def _src(d, pins, files):
    os.makedirs(d, exist_ok=True); json.dump(pins, open(f"{d}/CKPTS.json", "w"))
    for rel, txt in files.items():
        os.makedirs(os.path.dirname(f"{d}/{rel}"), exist_ok=True); open(f"{d}/{rel}", "w").write(txt)


def test_main_extras_and_zip():
    tmp = tempfile.mkdtemp(prefix="merge_test_")
    try:
        _src(f"{tmp}/a", PIN_4090, {"cifar/cifar100c_runs.csv": "x\n1\n", "bench/bench_resnet50.csv": "b\n", "analysis/resnet50_seed0/DONE": "{}",
                                    "audit/grad_audit.json": "{}", "refcheck/resnet50-R50.json": "{}", "equivalence.json": "{}",
                                    "sweep_label_stats.json": "{\"a\": 1}"})
        _src(f"{tmp}/b", PIN_A100, {"sweep_label_stats.json": "{\"a\": 1}", "audit/caster_controls.json": "{\"c\": 2}"})   # identical + new
        zp = f"{tmp}/b.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for r, _, fs in os.walk(f"{tmp}/b"):
                for f in fs: z.write(os.path.join(r, f), os.path.relpath(os.path.join(r, f), f"{tmp}/b"))
        before = set(os.listdir(tempfile.gettempdir()))
        MR.main([f"{tmp}/out", f"{tmp}/a", zp])
        after = {x for x in os.listdir(tempfile.gettempdir()) if x.startswith("merge_")} - before
        assert not after, f"temporary extraction folders left: {after}"
        P = json.load(open(f"{tmp}/out/CKPTS.json")); assert set(P) == {"R50", "R18", "IABN", "RECAL"}
        for rel in ("cifar/cifar100c_runs.csv", "bench/bench_resnet50.csv", "analysis/resnet50_seed0/DONE", "audit/grad_audit.json",
                    "audit/caster_controls.json", "refcheck/resnet50-R50.json", "equivalence.json", "sweep_label_stats.json"):
            assert os.path.exists(f"{tmp}/out/{rel}"), rel
        open(f"{tmp}/b/sweep_label_stats.json", "w").write("{\"a\": 2}")                      # conflicting content
        try: MR.main([f"{tmp}/out2", f"{tmp}/a", f"{tmp}/b"]); raise AssertionError("conflicting file accepted")
        except SystemExit as e: assert "sweep_label_stats.json" in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_ckpts_union_and_conflict(); test_main_extras_and_zip(); print("merge_results: CKPTS union / conflicts, extra files, zip cleanup ok")
