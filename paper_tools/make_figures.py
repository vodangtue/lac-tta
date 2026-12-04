"""Paper figures from the verified runs (built by make_tables.py).
fig_time.pdf : error over time (rolling window of 1,280 images; error = 1 - sum correct / sum n within the window), seed 0
               (single trajectories by design), on the panels of suite.TIME_PANELS; dotted lines mark domain changes
               (from the stream definition, not seen by any method). Only runs that passed the summary are drawn.
fig_sweep.pdf: label-correlation sweep (XC): error vs. the measured probability that consecutive images share their class
               (sweep_label_stats.json), mean +- sd over seeds 0-2.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Incomplete, fam, opts_text, stream_name, suite  # noqa: E402

W_IMG = 1280
XLIM = {"S4": 1600}
COLORS = ["k", "tab:red", "tab:gray", "tab:blue", "tab:purple", "tab:brown", "tab:olive", "tab:green", "tab:orange"]
PLAIN = {"lac": "LAC", "bn": "BN-Adapt", "unitta": "UniTTA", "tribe": "TRIBE", "ema_bn": "EMA-BN", "lame": "LAME", "membn": "MemBN",
         "unitta_bdn": "UniTTA-BDN"}


def plain_label(spec, S):
    f = fam(spec); base = PLAIN.get(f, f)
    if f == "lac" and spec != S["lac"]: return "LAC, " + opts_text(spec).replace(r"$a_{\max}$", "$a_{max}$") + " (rejected)"
    if f in S and spec == S[f] and spec != suite.default_selection()[f]: return base + r"$^\dagger$"
    return base


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8.5, "figure.dpi": 200})
    return plt


def fig_time(Rz, path):
    plt = _plt(); fig, axs = plt.subplots(1, len(suite.TIME_PANELS), figsize=(7.2, 3.2), sharey=True); col = {}
    for ax, (s, temps) in zip(axs, suite.TIME_PANELS):
        first = None
        for t in temps:
            spec = Rz.resolve(t); L = Rz.run_log("R50", spec, s, 0)
            if L is None:
                if not Rz.allow: raise Incomplete(f"fig_time: no valid seed-0 run of {spec} on {s}")
                Rz.problem(f"fig_time: no valid seed-0 run of {spec} on {s}"); continue
            W = max(1, int(round(W_IMG / L.n.iloc[0]))); c = L.correct.rolling(W, min_periods=1).sum(); n = L.n.rolling(W, min_periods=1).sum()
            lab = plain_label(spec, Rz.S); col.setdefault(lab, COLORS[len(col) % len(COLORS)])
            ax.plot(np.arange(len(L)), 100 * (1 - c / n), label=lab, color=col[lab], lw=1.4 if spec == Rz.S["lac"] else 0.9,
                    ls="--" if (fam(spec) == "lac" and spec != Rz.S["lac"]) else "-")
            first = L if first is None else first
        if first is not None:
            ch = np.where(first.domain.values[1:] != first.domain.values[:-1])[0] + 1
            for x in ch[ch < XLIM.get(s, len(first))]: ax.axvline(x, color="0.9", lw=0.3, ls=":", zorder=0)
            ax.set_xlim(0, XLIM.get(s, len(first)))
        ax.set_title(stream_name(s)); ax.set_xlabel("batch"); ax.set_ylim(0, 100)
    axs[0].set_ylabel("error (%), rolling 1,280 images")
    hl = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()): hl.setdefault(l, h)
    fig.legend(list(hl.values()), list(hl.keys()), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(path); plt.close(fig)
    return path


def fig_sweep(Rz, path):
    p = f"{Rz.res}/sweep_label_stats.json"
    if not os.path.exists(p): raise Incomplete(f"{p} missing")
    Q = json.load(open(p)); plt = _plt(); fig, ax = plt.subplots(figsize=(3.8, 2.4))
    for i, t in enumerate(suite.SWEEP_ROWS):
        spec = Rz.resolve(t); C = [Rz.cell("R50", spec, s) for s in suite.XC]
        if not all(c.ok for c in C): continue
        ax.errorbar([Q[s]["lag1_same"] for s in suite.XC], [c.mean for c in C], yerr=[c.sd for c in C], marker="o", ms=3, capsize=2,
                    color=COLORS[i % len(COLORS)], lw=1.4 if spec == Rz.S["lac"] else 0.9, label=plain_label(spec, Rz.S))
    ax.set_xlabel("P(consecutive images share their class), measured"); ax.set_ylabel("error (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=7)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path
