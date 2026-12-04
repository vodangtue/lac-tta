"""Cost table (tab_cost.tex): time per image and peak memory from RES/bench/bench_resnet50.csv (bench.py, alone on one GPU),
errors on X-sort64 / X-sort16 from the summaries (mean of seeds 0-2; NOTE from its run with the IABN-trained source).
Rows: suite.BENCH_ROWS in the selected configurations; the bench must have been run with the current selection
(column selection_sha1 = suite.selection_digest of the selected specs) and every time / memory value must be finite. Built by make_tables.py (or: python paper_tools/make_cost.py RES OUT)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GRAD, Incomplete, fam, flag_caption, flags_of, fmt, label, need, row, show, suite, table  # noqa: E402


def tab_cost(Rz):
    p = f"{Rz.res}/bench/bench_resnet50.csv"
    if not os.path.exists(p): raise Incomplete(f"{p} missing (bench.py)")
    B = pd.read_csv(p); body, cells = [], []
    gpus = sorted(set(B.gpu)) if "gpu" in B else ["(GPU not recorded)"]
    if len(gpus) != 1: raise SystemExit(f"bench rows from several GPUs: {gpus}")
    if "ckpt_hash" in B and Rz.pin("R50") and set(B.ckpt_hash) != {Rz.pin("R50")}: raise SystemExit("bench used another checkpoint")
    sel = suite.selection_digest(Rz.S)      # digest of the selected specs (not of the file bytes: line endings / indentation do not matter)
    if "selection_sha1" not in B: raise Incomplete("bench CSV has no selection_sha1 column (rerun bench.py)")
    if set(B.selection_sha1.astype(str)) != {sel}:
        msg = "bench was run with another selection.json (selection_sha1 != suite.selection_digest of its selected specs): rerun bench.py"
        if Rz.allow: raise Incomplete(msg)                 # --allow-incomplete (e.g. a partial selection): table not written, listed
        raise SystemExit(msg)
    fp32 = set()
    for t in suite.BENCH_ROWS:
        spec = Rz.resolve(t); r3, r4 = B[(B.method == spec) & (B.stream == "X3")], B[(B.method == spec) & (B.stream == "X4")]
        if len(r3) != 1 or len(r4) != 1:
            msg = f"bench: no single row for {spec} on X3 / X4"
            if not Rz.allow: raise Incomplete(msg)
            Rz.problem(msg); continue
        for r in (r3, r4):
            for c in ("ms_per_image", "peak_gb", "data_ms_per_image"): need(r[c].iloc[0], f"bench {spec} {r.stream.iloc[0]} {c}")
        err_spec = "note_iabn" if spec == "note" else spec
        e3, e4 = Rz.cell("R50", err_spec, "X3"), Rz.cell("R50", err_spec, "X4"); cells += [e3, e4]
        lab = label(spec, Rz.S)
        prec = str(r3.precision.iloc[0]) if "precision" in r3 else "amp-fp16"
        if prec == "fp32": lab += r"$^{\mathrm{p}}$"; fp32.add(spec)
        mark = r"$^{\mathrm{a}}$" if spec == "note" else ""
        body.append(row([lab, "yes" if fam(spec) in GRAD else "no", fmt(r3.ms_per_image.iloc[0], 2), fmt(r4.ms_per_image.iloc[0], 2),
                         fmt(r3.peak_gb.iloc[0], 2), fmt(r4.peak_gb.iloc[0], 2), show(e3) + mark, show(e4) + mark]))
    d3, d4 = B[B.stream == "X3"].data_ms_per_image.iloc[0], B[B.stream == "X4"].data_ms_per_image.iloc[0]
    rep, nb, warm = (int(B[c].iloc[0]) if c in B else None for c in ("repeats", "batches", "warmup"))
    cap = (r"Inference cost on one dedicated " + gpus[0] + r" GPU (ResNet-50), on X-sort64 (batch size 64) and X-sort16 (batch size 16). "
           r"Time: model and adaptation time per image in ms, the median of " + str(rep) + r" repeats; each repeat uses a freshly initialized "
           r"method on the same first " + str(nb) + r" batches, after " + str(warm) + r" warm-up batches, and is divided by the number of images. "
           r"Memory: the method's peak GPU memory in GB, above the preloaded inputs and the shared source model. Error: \% on the same streams, "
           r"mean of seeds 0, 1, 2. Data preparation is excluded and takes " + fmt(d3, 2) + " and " + fmt(d4, 2) + r" ms per image. "
           r"All methods run with float16 mixed precision"
           + (r", except $^{\mathrm{p}}$NOTE, which runs in float32 by design (official implementation)" if fp32 else "") + ". "
           r"$^{\mathrm{a}}$NOTE's error with its IABN-trained source (Table~\ref{tab:note}); the timing does not depend on the source weights. "
           + flag_caption(flags_of(cells)))
    head = [r" & & \multicolumn{2}{c}{ms / image} & \multicolumn{2}{c}{peak GB} & \multicolumn{2}{c}{Error (\%)}\\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"Method & Backprop. & X-sort64 & X-sort16 & X-sort64 & X-sort16 & X-sort64 & X-sort16\\"]
    return table(cap, "tab:cost", "lccccccc", head, body, adjust=False)


if __name__ == "__main__":
    from common import Results
    Rz = Results(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True)
    out = f"{sys.argv[2]}/tab_cost.tex"
    if os.path.exists(out): raise SystemExit(f"{out} exists")
    open(out, "w", encoding="utf-8", newline="\n").write(tab_cost(Rz)); print("wrote", out)
