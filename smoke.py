"""GPU smoke test before the long runs: every method family runs a few real batches of a class-sorted batch-64 stream (S3),
of the real-image batch-16 stream (X4) and of one per-image-corruption stream (XC-iid). Checks: output shape (B, K), finite
outputs, no exception; records the peak GPU memory (used by run_all.py for its memory budget) and the time per batch.
As in run.run_one, a case with non-finite outputs under AMP is repeated from scratch in float32 (lac.precision.fp32());
it fails only if the float32 outputs are non-finite too. SMOKE.json records the precision of every case ("amp" or
"fp32-fallback"). Exit code 1 on any failure, or if a family of REQUIRED_FAMILIES is not covered (--all).

  python smoke.py --ckpt source_resnet50_hf_224.pt --cache <cache> --out <out>/smoke --methods lac tribe note ... [--streams S3] [--all]
"""
import argparse
import gc
import json
import os
import time
import traceback

import torch

import run as RUN
from lac import precision
from lac.corruptions import corrupt, corrupt_images
from lac.streams import batches_with_seeds

SPEC = {"lac_oracle": "lac_oracle:oracle=both"}
# every method family of the paper; run_all.py passes these on the 4090 (with the families of the plan)
REQUIRED_FAMILIES = ("source", "source_ref", "bn", "alpha_bn", "tent", "eata", "sar", "roid", "reservoirtta", "rotta", "unmix", "lame",
                     "bbn_v5", "membn", "unitta_bdn", "unitta", "tribe", "caster", "note", "lac", "lac_log", "lac_oracle", "ema_bn")


class NonFinite(RuntimeError):
    pass


def run_case(ctx, sname, st, X, Y, labels, dom, spec, fam, n_batches, K):
    """A fresh method over the first n_batches of the stream; returns (peak GB, ms per image, batches). Raises NonFinite on
    non-finite outputs, RuntimeError on other problems."""
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    RUN.set_seed(0); m = RUN.make_method(spec, ctx.src, ctx.cstats, ctx, batch_size=st.batch_size); times, sizes = [], []
    try:
        for k, (r, d, b, idx, bs, iseeds) in enumerate(batches_with_seeds(st, labels, 0, dom, sid=sname)):
            if k == n_batches: break
            x = X[torch.as_tensor(idx)].to(ctx.dev).float() / 255
            x = corrupt(x, d, st.severity, bs) if iseeds is None else corrupt_images(x, d, st.severity, iseeds)
            y = Y[torch.as_tensor(idx)].to(ctx.dev)
            if hasattr(m, "set_labels"): m.set_labels(y)
            if hasattr(m, "set_batch_info"): m.set_batch_info(r, d, b)
            torch.cuda.synchronize(); t0 = time.perf_counter(); o = m(x); torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            if tuple(o.shape) != (len(y), K): raise RuntimeError(f"output shape {tuple(o.shape)}")
            if RUN.nonfinite_rows(o).any(): raise NonFinite(f"non-finite output in batch {k}")
            sizes.append(len(y))
            if fam == "lac_log" and not getattr(m, "diag", None): raise RuntimeError("lac_log logged nothing")
        peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
        ms_img = 1e3 * sum(times[2:]) / max(1, sum(sizes[2:])) if len(times) > 2 else float("nan")
        return peak, ms_img, len(times)
    finally:
        m = None; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", required=True); ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--streams", nargs="+", default=["S3", "X4", "XC-iid"])
    ap.add_argument("--all", action="store_true", help="also every family of REQUIRED_FAMILIES (fails if one cannot be built)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fams = list(dict.fromkeys(a.methods + (list(REQUIRED_FAMILIES) if a.all else [])))
    ctx = RUN.Context(a.cache, a.ckpt, 2); K = len(ctx.names); rows, failed, fell_back = [], [], []
    for sname in a.streams:
        st = RUN.STREAMS[sname]; X, Y, dom = ctx.pool(st); labels = Y.numpy()
        for fam in fams:
            spec = RUN.canonical_spec(SPEC.get(fam, fam)); prec = "amp"
            try:
                try: peak, ms_img, nb = run_case(ctx, sname, st, X, Y, labels, dom, spec, fam, a.batches, K)
                except NonFinite as e:
                    print(f"[warn] {sname} {spec}: {e} under AMP: repeating in float32", flush=True)
                    prec = "fp32-fallback"; fell_back.append((sname, spec))
                    with precision.fp32(): peak, ms_img, nb = run_case(ctx, sname, st, X, Y, labels, dom, spec, fam, a.batches, K)
                rows.append(dict(stream=sname, method=spec, ok=True, precision=prec, peak_gb=round(peak, 2), ms_per_image=round(ms_img, 3), batches=nb))
                print(f"[ok] {sname} {spec} [{prec}]: peak {peak:.2f} GB, {ms_img:.2f} ms/img", flush=True)
            except Exception as e:
                failed.append((sname, spec))
                rows.append(dict(stream=sname, method=spec, ok=False, precision=prec, error=f"{type(e).__name__}: {e}"[:300]))
                print(f"[FAILED] {sname} {spec} [{prec}]:\n{traceback.format_exc()}", flush=True)
    covered = {RUN.canonical_spec(SPEC.get(f, f)).partition(":")[0] for f in fams}
    missing = [f for f in (REQUIRED_FAMILIES if a.all else ()) if f not in covered]
    json.dump(rows, open(f"{a.out}/SMOKE.json", "w"), indent=1)
    json.dump(dict(fp32_fallback=[list(x) for x in fell_back], failed=[list(x) for x in failed], families=fams), open(f"{a.out}/SMOKE_SUMMARY.json", "w"), indent=1)
    import pandas as pd
    open(f"{a.out}/SMOKE.md", "w").write(f"# GPU smoke test ({torch.cuda.get_device_name(0)})\n\n" + pd.DataFrame(rows).to_markdown(index=False)
                                         + (f"\n\nFloat32 fallback (non-finite under AMP): {fell_back}\n" if fell_back else "\n"))
    if fell_back: print(f"float32 fallback used by {len(fell_back)} cases: {fell_back}", flush=True)
    if missing: raise SystemExit(f"smoke test does not cover the families {missing}")
    if failed: raise SystemExit(f"smoke test failed: {failed}")
    print("smoke test passed", flush=True)


if __name__ == "__main__":
    main()
