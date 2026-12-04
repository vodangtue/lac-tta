"""Measured label statistics of the label-correlation sweep streams (tab_sweepstats, x-axis of fig_sweep).

  python scripts/sweep_label_stats.py --runs RES/runs --out RES/sweep_label_stats.json

For every XC stream and seeds 0-2: lac.streams.label_stats on the labels and dataset keys of the stream's image pool (from
the pool metadata <runs>/_poolmeta, the same file that verifies the runs), with the stream id used by the runner; the
JSON holds the mean over seeds, the per-seed values and the pool SHA-1. CPU only.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run as RUN  # noqa: E402
import suite  # noqa: E402
from lac.streams import STREAMS, label_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    pb = RUN.PlanBook([f"{a.runs}/_poolmeta"] + ([a.cache] if a.cache else []))
    Q = {}
    for s in suite.XC:
        m = pb.meta("resisc45", STREAMS[s])
        if m is None: raise SystemExit(f"no pool metadata for {s} in {a.runs}/_poolmeta (run prep first)")
        labels, dom, psha = m
        per = [label_stats(STREAMS[s], labels, sd, dom, sid=s) for sd in suite.SEEDS]
        Q[s] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        Q[s].update(seeds=list(suite.SEEDS), per_seed=per, pool_sha1=psha)
    tmp = a.out + ".tmp"; json.dump(Q, open(tmp, "w"), indent=1); os.replace(tmp, a.out)
    for s, q in Q.items(): print(f"{s}: classes {q['classes_per_batch']:.1f}, eff {q['eff_classes_per_batch']:.1f}, lag1 {q['lag1_same']:.2f}")


if __name__ == "__main__":
    main()
