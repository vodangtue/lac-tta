"""CPU end-to-end check of the paper generators on synthetic results (no GPU, no data):

  python tests/test_pipeline_tables.py        (also runs under pytest)

1. A synthetic results folder is written with a fake run for EVERY cell the plan requires (suite.all_jobs under a fixed
   selection, plus every validation run): summary rows, validation manifests + logs (so that selection.json is verified
   by its log SHA-1s), seed-0 per-batch logs for fig_time, lac_log logs for tab_mechlog, CIFAR, bench, analysis and sweep
   statistics files. selection.json is made by the real rule (suite.choose / suite.selection_record).
2. Every table and figure must build WITHOUT --allow-incomplete (so the plan covers every cell).
3. No static number: the tables are built from three independent synthetic data sets with the same selection; every
   numeric token in every table body (row labels excluded) must change between them (a number that is equal in all three
   builds is static). Ranks and layer ids are data too.
4. Marks: one run with status "nonfinite" and one with precision "fp32-fallback" must show up as superscripts d / f with
   their caption text.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "paper_tools"))
import run as RUN  # noqa: E402
import suite  # noqa: E402

TARGET = dict(suite.assumed_selection(), tribe=suite.canon("tribe:lr=0.0005"))   # one non-default TRIBE too (dagger rows)
H = {"R50": "5cea7ab58893", "R18": "8142a42d3495", "IABN": "aaaaaaaaaaaa", "RECAL": "bbbbbbbbbbbb"}
ARCH = {"R50": "resnet50", "R18": "resnet18", "RECAL": "resnet50/recal", "IABN": "resnet50"}
NONFIN = ("R50", "D4-s16", suite.canon("lac:amax=4"), 1)
FP32 = ("R50", "S4", suite.canon("lac:state_p=em"), 2)


def sha1(p): return hashlib.sha1(open(p, "rb").read()).hexdigest()


def val_errors(rng):
    """Validation errors whose selection is TARGET (default + margins), values random."""
    err = {}
    for f, cands in suite.tune().items():
        base = rng.uniform(15, 60)
        score = {m: base + (rng.uniform(0.6, 6) if i else 0.0) for i, m in enumerate(cands)}
        if TARGET[f] != cands[0]: score[TARGET[f]] = base - rng.uniform(0.6, 3)
        for m in cands:
            v = {s: score[m] + rng.uniform(-4, 4) for s in suite.VAL}
            rv = score[m] * 5 - sum(v.values())                                   # mean over the five = score
            offs = rng.uniform(-1, 1, 3); offs -= offs.mean()
            for s in suite.VAL: err[m, s, 0] = v[s]
            for sd, o in zip(suite.SEEDS, offs): err[m, "RV", sd] = rv + o
    return err


def make_results(res, seed):
    rng = np.random.default_rng(seed)
    os.makedirs(f"{res}/runs/_poolmeta", exist_ok=True); os.makedirs(f"{res}/runs_iabn", exist_ok=True)
    err = val_errors(rng); used = {}; rows, irows = [], []
    for ck, s, m, sd in suite.validation_jobs():               # validation runs with manifests and logs (verified by _sel)
        b = RUN.run_base(f"{res}/runs", s, m, sd)
        pd.DataFrame(dict(step=range(3), n=[16] * 3, correct=rng.integers(0, 16, 3))).to_csv(b + ".csv", index=False)
        man = dict(stream=s, method=m, seed=sd, arch="resnet50", ckpt_hash=H["R50"], code_hash="c0de", log_sha1=sha1(b + ".csv"), precision="amp")
        json.dump(man, open(b + ".json", "w"))
        used[f"{s}|{m}|{sd}"] = dict(log_sha1=man["log_sha1"], ckpt_hash=H["R50"], code_hash="c0de", status="ok", precision="amp")
        rows.append(dict(stream=s, method=m, seed=sd, arch="resnet50", ckpt_hash=H["R50"], err=err[m, s, sd]))
    S = suite.selection_record(err, used, H["R50"]); assert S["selected"] == TARGET, (S["selected"], TARGET)
    json.dump(S, open(f"{res}/runs/selection.json", "w"), indent=1)
    base = {}
    for ck, s, m, sd in suite.all_jobs(S["selected"]):
        if ck == "R50" and (s, m, sd) in {(x[1], x[2], x[3]) for x in suite.validation_jobs()}: continue
        k = (ck, s, m); base.setdefault(k, rng.uniform(3, 95))
        r = dict(stream=s, method=m, seed=sd, arch=ARCH[ck], ckpt_hash=H[ck], err=base[k] + rng.uniform(-3, 3))
        (irows if ck == "IABN" else rows).append(r)
    for R in (rows, irows):
        for r in R:
            r.update(code_hash="c0de", err_return=r["err"], nonfinite=0, n_total=1, status="ok", precision="amp", nonfinite_amp=0,
                     device_type="cuda", torch="2.8.0")
            if r["method"].startswith("caster"):                         # CASTER gate statistics (run.summarize)
                r.update(accept_rate=rng.uniform(5, 95), err_accepted=rng.uniform(5, 90), err_rejected=rng.uniform(5, 90))
            key = ({"resnet50": "R50", "resnet18": "R18", "resnet50/recal": "RECAL"}[r["arch"]], r["stream"], r["method"], r["seed"])
            if key == NONFIN and R is rows: r.update(status="nonfinite", nonfinite=7)
            if key == FP32 and R is rows: r.update(precision="fp32-fallback", nonfinite_amp=3)
    pd.DataFrame(rows).to_csv(f"{res}/runs/summary.csv", index=False); pd.DataFrame(irows).to_csv(f"{res}/runs_iabn/summary.csv", index=False)
    # per-batch logs: fig_time (seed 0) and tab_mechlog (lac_log, seeds 0-2)
    Sel = S["selected"]
    for s, temps in suite.TIME_PANELS:
        for t in temps:
            m = suite.resolve(t, Sel); n = 60
            pd.DataFrame(dict(step=range(n), n=[16] * n, correct=rng.integers(0, 16, n), domain=np.repeat(["a", "b", "c"], 20))).to_csv(
                RUN.run_base(f"{res}/runs", s, m, 0) + ".csv", index=False)
    lac_log = suite.resolve(suite.MECHLOG_ROWS[0], Sel)
    from make_tables import MECH_COLS
    for s in suite.CTRL:
        for sd in suite.SEEDS:
            pd.DataFrame({c: rng.uniform(0, 1, 20) for c in MECH_COLS}).to_csv(RUN.run_base(f"{res}/runs", s, lac_log, sd) + ".csv", index=False)
    # CIFAR, bench, analysis, sweep statistics
    C = suite.CIFAR; os.makedirs(f"{res}/cifar", exist_ok=True)
    pd.DataFrame([dict(scenario=sc, method=m, seed=sd, err=rng.uniform(10, 80)) for sc in C["scen"] for m in C["methods"] for sd in C["seeds"]]).to_csv(
        f"{res}/cifar/cifar100c_runs.csv", index=False)
    os.makedirs(f"{res}/bench", exist_ok=True); B = []; selsha = suite.selection_digest(Sel)      # as bench.py records it
    for t in suite.BENCH_ROWS:
        m = suite.resolve(t, Sel)
        for st, bs, dm in (("X3", 64, rng.uniform(0.05, 0.2)), ("X4", 16, rng.uniform(0.05, 0.2))):
            B.append(dict(stream=st, batch=bs, method=m, ms_per_image=rng.uniform(0.1, 30), spread_ms=0.01, peak_gb=rng.uniform(0.1, 12),
                          persistent_gb=0.1, images_timed=100, data_ms_per_image=dm, precision="fp32" if m == "note" else "amp-fp16",
                          gpu="NVIDIA GeForce RTX 4090", ckpt_hash=H["R50"], warmup=10, repeats=5, batches=30, selection_sha1=selsha))
    B = pd.DataFrame(B)
    for st in ("X3", "X4"): B.loc[B.stream == st, "data_ms_per_image"] = B[B.stream == st].data_ms_per_image.iloc[0]
    B.to_csv(f"{res}/bench/bench_resnet50.csv", index=False)
    for arch in ("resnet50", "resnet18"):
        # neg_scale_frac: disjoint ranges per build seed (0-8 / 10-18 / 20-28 %), so a rounded percentage cannot tie by chance
        # layer ids are data too: seed + 3k differs between the builds with seeds 1, 2, 3 at every position (no chance tie)
        layers = sorted((seed + 3 * rng.choice(np.arange(0, 19), 5, replace=False)).tolist())
        for sd in suite.SEEDS:
            d = f"{res}/analysis/{arch}_seed{sd}"; os.makedirs(d, exist_ok=True)
            pd.DataFrame([dict(domain=dm, layer=l, one_minus_r2_median=rng.uniform(0, 1), one_minus_r2_pos_median=rng.uniform(0, 1),
                               neg_scale_frac=rng.uniform(0.1 * (seed - 1), 0.1 * (seed - 1) + 0.08), var_rel_err_median=rng.uniform(0, 1))
                          for dm in ["clean", "haze", "gaussian_noise"] for l in layers]).to_csv(f"{d}/affine_residual.csv", index=False)
            cs = []
            for order in ("sorted", "iid"):
                for p in ("oracle", "mean", "em", "uniform"):
                    for l in layers:
                        lo = {"oracle": 0.05, "mean": 0.2, "em": 0.25, "uniform": 0.4}[p]
                        cs.append(dict(domain="haze", order=order, bs=64, inputs="oracle", p=p, layer=l, std_log_a=rng.uniform(lo, lo + 0.3),
                                       std_b=0.1, floor_active=np.nan))
            pd.DataFrame(cs).to_csv(f"{d}/code_spread.csv", index=False)
    Q = {s: dict(classes_per_batch=rng.uniform(1, 20), eff_classes_per_batch=rng.uniform(1, 20), max_class_frac=rng.uniform(0, 1),
                 lag1_same=rng.uniform(0, 1), batch_overlap=rng.uniform(0, 1), seeds=list(suite.SEEDS)) for s in suite.XC}
    json.dump(Q, open(f"{res}/sweep_label_stats.json", "w"))
    json.dump({k: dict(path=f"/x/{k}.pt", sha1_12=v) for k, v in H.items()}, open(f"{res}/CKPTS.json", "w"))
    os.makedirs(f"{res}/refcheck", exist_ok=True)                        # run.py --refcheck records
    for k, (arch, _) in RUN.REFCHECK_ROLES.items():
        json.dump(dict(role=k, arch=arch, ckpt_sha1=H[k] + "0" * 28, n_test=6300, acc_source=rng.uniform(0.8, 0.99), acc_source_ref=rng.uniform(0.1, 0.95),
                       bn_stats=dict(median_ratio=rng.uniform(0.3, 3), median_sym_ratio=rng.uniform(1, 3))), open(f"{res}/refcheck/{arch}-{k}.json", "w"))
    return S["selected"]


LABEL_COLS = {"tab_2x2.tex": 2, "tab_selection.tex": 2, "tab_recal.tex": 2, "tab_mech.tex": 1}


def body_tokens(tex, name):
    """Numeric tokens of the table body (after the header, label columns removed): {(row, col): [numbers]}."""
    L = tex.split("\n"); a = L.index(r"\toprule"); b = L.index(r"\bottomrule")
    body = L[a + 1:b]
    if name != "tab_mech.tex": body = body[body.index(r"\midrule") + 1:]
    out = {}
    for i, l in enumerate(body):
        if not l.endswith(r"\\") and r"\\" not in l: continue
        l = l.replace(r"$a<0$", "")                                     # label text of tab_mech
        if name == "tab_mech.tex" and ("true $p$" in l or "uniform $p$" in l) and "i.i.d." not in l:
            l = re.sub(r"& (100|0)\\%", "& ", l)                      # removed share: 100% / 0% by definition (reference rows)
        cols = l.split(r"\\")[0].split("&")[LABEL_COLS.get(name, 1):]
        for j, c in enumerate(cols):
            c = re.sub(r"\\mathrm\{[a-z]\}", "", c); c = re.sub(r"\\textbf|\\scriptsize|\\pm|\\%", " ", c)
            toks = re.findall(r"-?\d+(?:\.\d+)?", c)
            if toks: out[i, j] = toks
    return out


def build(seed, tmp):
    from make_tables import build_all
    res, out = f"{tmp}/res{seed}", f"{tmp}/out{seed}"
    make_results(res, seed)
    written, failed, problems = build_all(res, out, allow=False)
    assert not failed and not problems, (failed, problems)
    return out, written


def test_tables():
    tmp = tempfile.mkdtemp(prefix="lac_tables_")
    try:
        outs = []
        for seed in (1, 2, 3):
            out, written = build(seed, tmp); outs.append(out)
        texs = sorted(f for f in os.listdir(outs[0]) if f.endswith(".tex"))
        want = {"tab_lac_main.tex", "tab_main_short.tex", "tab_seeds.tex", "tab_sweep.tex", "tab_sweepstats.tex", "tab_heldout.tex", "tab_r18.tex",
                "tab_note.tex", "tab_controls.tex", "tab_mechlog.tex", "tab_2x2.tex", "tab_sens.tex", "tab_abl.tex", "tab_recal.tex",
                "tab_selection.tex", "tab_val.tex", "tab_cifar.tex", "tab_mech.tex", "tab_cost.tex", "tab_refcheck.tex", "tab_caster_accept.tex"}
        assert want <= set(texs), want - set(texs)
        for f in ("fig_time.pdf", "fig_sweep.pdf"): assert os.path.getsize(f"{outs[0]}/{f}") > 1000, f
        static = []
        for name in texs:
            T = [body_tokens(open(f"{o}/{name}", encoding="utf-8").read(), name) for o in outs]
            assert T[0], f"{name}: no numbers in the body"
            assert set(T[0]) == set(T[1]) == set(T[2]), f"{name}: table layout depends on the data"
            for k, v in T[0].items():
                if v == T[1][k] == T[2][k]: static.append((name, k, v))
        assert not static, f"static numbers (identical in three independent builds): {static[:20]}"
        main = open(f"{outs[0]}/tab_lac_main.tex", encoding="utf-8").read()
        abl = open(f"{outs[0]}/tab_2x2.tex", encoding="utf-8").read()
        assert r"$^{\mathrm{d}}$" in abl and "non-finite outputs remained" in abl
        assert r"$^{\mathrm{f}}$" in abl and "rerun entirely in float32" in abl
        assert r"TRIBE$^\dagger$" in main and r"TRIBE$^\ast$" in main and r"\uni{}" in main, "selected / default rows"
        short = open(f"{outs[0]}/tab_main_short.tex", encoding="utf-8").read()
        assert r"TRIBE$^\dagger$" in short and r"TRIBE$^\ast$" not in short, "the short table shows the selected TRIBE"
        assert r"$^{\mathrm{p}}$" in open(f"{outs[0]}/tab_cost.tex", encoding="utf-8").read(), "NOTE precision mark"
        # an incomplete results folder fails without --allow-incomplete and is reported with it
        res = f"{tmp}/res1"; R = pd.read_csv(f"{res}/runs/summary.csv"); R.iloc[5:].to_csv(f"{res}/runs/summary.csv", index=False)
        from make_tables import build_all
        try: build_all(res, f"{tmp}/inc1"); raise AssertionError("incomplete results accepted")
        except SystemExit as e: assert "incomplete" in str(e)
        _, failed, problems = build_all(res, f"{tmp}/inc2", allow=True); assert problems or failed
        try: build_all(res, outs[0]); raise AssertionError("wrote over an existing output folder")
        except SystemExit as e: assert "not empty" in str(e)
        print(f"tables: {len(texs)} tables + 2 figures built from synthetic results; no static number; marks, selected rows and "
              f"incomplete-folder handling ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_tables()
