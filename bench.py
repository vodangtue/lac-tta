"""Inference-cost benchmark (run alone on a dedicated GPU): model time per image (data preparation excluded) and the
method's own GPU memory, on the X3 (batch 64) and X4 (batch 16) streams.

Protocol (audit 2026-11-30):
  * every method sees the same pre-corrupted batches (the first NB batches of the stream), already on the GPU;
  * every instance is prepared right after construction (a public prepare(batch_size) hook, e.g. ReservoirTTA's reservoir
    initialization, runs before the warm-up and before every timed repeat, never inside the timed region);
  * one throw-away instance runs WARM batches first (kernel selection, cuDNN autotuning), then each of REP repeats uses a
    FRESH instance (adaptation state reset) and times the same NB batches with torch.cuda.synchronize() around the repeat;
  * time per image = repeat time / actual number of images in the NB batches (not NB x nominal batch size); the median
    and the spread (max - min) over the repeats are reported;
  * memory: peak allocated during a repeat minus the memory allocated before the method was built (the stored batches and
    the shared source model are excluded), and the method's persistent memory after construction;
  * methods: every method of the paper's cost table (suite.BENCH_ROWS: Source, BN-Adapt, alpha-BN, MemBN, CASTER,
    UniTTA-BDN, UniTTA, NOTE, TRIBE, LAME, ROID, RoTTA, ReservoirTTA, LAC), each in the configuration selected on validation
    (read from <runs>/selection.json and verified; required unless --methods is given explicitly; the CSV column
    selection_sha1 holds suite.selection_digest of the selected specs, which the cost table compares);
  * precision: every method runs with float16 autocast on CUDA, except NOTE, which runs in float32 by design (official
    UniTTA code); the precision of every method is recorded in the CSV (column precision).
Data time (corruption + host-to-device copy) is measured separately per batch size.

  python bench.py --ckpt <ckpt> --cache <cache> --out bench --runs <results>/runs
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import run as RUN
from lac.corruptions import corrupt
from lac.streams import batches

WARM, REP, NB = 10, 5, 30
CUDA = torch.cuda.is_available()


PRECISION = {"note": "fp32"}          # NOTE: official UniTTA code in float32 (by design); all others: AMP float16 on CUDA


def precision_of(spec): return PRECISION.get(spec.partition(":")[0], "amp-fp16" if CUDA else "fp32")


def default_methods(runs, expected_ckpt=None):
    """Selected specs of the cost-table methods (verified selection.json of the runs folder)."""
    import suite
    S = suite._sel(runs, expected_ckpt=expected_ckpt)
    return [suite.resolve(t, S) for t in suite.BENCH_ROWS]


def free():
    gc.collect()
    if CUDA: torch.cuda.empty_cache()


def sync():
    if CUDA: torch.cuda.synchronize()


def prepare(ctx, sname, n):
    st = RUN.STREAMS[sname]; X, Y, dom = ctx.pool(st); labels = Y.numpy(); xs = []; t = []
    for k, (r, d, b, idx, bseed) in enumerate(batches(st, labels, 0, dom, sid=sname)):
        if k == n: break
        sync(); t0 = time.perf_counter()
        x = corrupt(X[torch.as_tensor(idx)].to(ctx.dev, non_blocking=True).float() / 255, d, st.severity, bseed)
        sync(); t.append(time.perf_counter() - t0); xs.append(x.half())
    return xs, 1e3 * float(np.sum(t)) / sum(len(x) for x in xs)


def build(spec, ctx, B):
    """A fresh method instance, prepared before any timing: a method with a public prepare(batch_size) hook
    (ReservoirTTA: reservoir initialization on training images) runs it here, never inside the timed region."""
    RUN.set_seed(0); m = RUN.make_method(spec, ctx.src, ctx.cstats, ctx)
    if hasattr(m, "prepare"): m.prepare(B)
    return m


def bench(ctx, spec, xs):
    B = xs[0].shape[0]
    warm = build(spec, ctx, B)
    for k in range(WARM): warm(xs[k % len(xs)].float())
    del warm; sync(); free()
    times, peaks, persist = [], [], []
    run_xs = xs[:NB]; n_img = sum(len(x) for x in run_xs)
    for _ in range(REP):
        free()
        if CUDA: sync(); before = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        m = build(spec, ctx, B)                                                          # fresh, prepared adaptation state
        if CUDA: sync(); persist.append((torch.cuda.memory_allocated() - before) / 2 ** 30)
        sync(); t0 = time.perf_counter()
        for x in run_xs: m(x.float())
        sync(); times.append(time.perf_counter() - t0)
        if CUDA: peaks.append((torch.cuda.max_memory_allocated() - before) / 2 ** 30)
        del m
    ms = [1e3 * t / n_img for t in times]
    return float(np.median(ms)), float(max(ms) - min(ms)), float(np.max(peaks)) if peaks else float("nan"), float(np.median(persist)) if persist else float("nan"), n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench"); ap.add_argument("--cache", default="cache"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--arch", default="resnet50"); ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--runs", default=None, help="runs folder with selection.json (required unless --methods is given)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ctx = RUN.Context(a.cache, a.ckpt, 2, arch=a.arch); rows, failed = [], []
    if a.methods is None:
        if not a.runs: raise SystemExit("bench: --runs (folder with selection.json) is required to benchmark the selected configurations")
        a.methods = default_methods(a.runs, ctx.ckpt_hash)
    a.methods = [RUN.canonical_spec(m) for m in a.methods]
    gpu = torch.cuda.get_device_name(0) if CUDA else "CPU"
    # selection used (paper_tools/make_cost.py checks it is the current one): digest of the selected specs, not of the file
    # bytes (suite.selection_digest: a merged / re-serialized selection.json with the same selection has the same digest)
    import suite
    sel_sha1 = suite.selection_digest(suite.load_selection(a.runs, expected_ckpt=ctx.ckpt_hash)["selected"]) if a.runs else ""
    for sname in ("X3", "X4"):
        xs, data_ms = prepare(ctx, sname, max(NB, WARM)); B = xs[0].shape[0]
        for spec in a.methods:
            try: ms, spread, peak, persist, n_img = bench(ctx, spec, xs)
            except Exception as e:
                failed.append((sname, spec)); print(f"{spec} {sname}: FAILED ({type(e).__name__}: {e})", flush=True); free(); continue
            rows.append(dict(stream=sname, batch=B, method=spec, ms_per_image=ms, spread_ms=spread, peak_gb=peak, persistent_gb=persist,
                             images_timed=n_img, data_ms_per_image=data_ms, precision=precision_of(spec), gpu=gpu, ckpt_hash=ctx.ckpt_hash,
                             warmup=WARM, repeats=REP, batches=NB, selection_sha1=sel_sha1))
            print(f"{sname} bs{B} {spec}: {ms:.3f} ms/img (spread {spread:.3f}), method peak {peak:.2f} GB, persistent {persist:.2f} GB", flush=True)
        del xs; free()
    R = pd.DataFrame(rows); R.to_csv(f"{a.out}/bench_{a.arch}.csv", index=False); R["col"] = R.stream + " bs" + R.batch.astype(str)
    T = R.pivot(index="method", columns="col", values="ms_per_image").reindex(a.methods)
    P = R.pivot(index="method", columns="col", values="peak_gb").reindex(a.methods)
    with open(f"{a.out}/BENCH_{a.arch}.md", "w") as f:
        f.write(f"# Inference cost, {a.arch}, {gpu}\n\nModel time per image in ms: median of {REP} repeats, each a fresh method "
                f"instance (state reset) on the same first {NB} batches, after {WARM} warm-up batches on a separate instance; per "
                f"image = time / actual images. Memory: method's peak GPU memory above what was allocated before it was built. "
                f"Data preparation excluded: {R.groupby('col').data_ms_per_image.first().round(3).to_dict()} ms/img.\n\n")
        f.write(pd.concat({"ms/img": T.round(3), "peak GB": P.round(2)}, axis=1).to_markdown() + "\n")
        f.write("\nPrecision: " + ", ".join(f"{m}: {precision_of(m)}" for m in a.methods) + " (NOTE runs in float32 by design).\n")
        if failed: f.write(f"\nFAILED: {failed}\n")
    print(open(f"{a.out}/BENCH_{a.arch}.md").read())
    if failed: raise SystemExit(f"bench: failures {failed}")


if __name__ == "__main__":
    main()
