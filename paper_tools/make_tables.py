"""Every run-based table and figure of the paper, generated from the result summaries (no static rows, no reading of
earlier .tex files). Rows, streams and seeds come from suite.TABLES / suite.*_ROWS; selected configurations from the
verified runs/selection.json.

  python paper_tools/make_tables.py RES OUT [--allow-incomplete] [--only main seeds ...]

OUT must not exist or be empty (outputs are never written over earlier files). With --allow-incomplete, missing cells are
written as \\pend and listed in OUT/MISSING.md; without it, any missing or invalid cell stops the build.
Writes tab_lac_main.tex (tab:mainfull), tab_main_short.tex (tab:main), tab_seeds, tab_sweep, tab_sweepstats, tab_heldout,
tab_r18, tab_note, tab_controls, tab_mechlog, tab_2x2, tab_sens, tab_abl, tab_recal, tab_selection, tab_val, tab_cifar,
tab_mech, tab_cost, tab_refcheck (RES/refcheck/*.json), tab_caster_accept, fig_time.pdf, fig_sweep.pdf and BUILD.json (inputs and
their SHA-1). The short table shows the configurations selected on validation (TRIBE / CASTER included).
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (Cell, Incomplete, Results, best_rounded, flag_caption, flags_of, fmt, is_best, label, opts, opts_text,  # noqa: E402
                    need, row, selected_note, show, stream_name, suite, table, fam)

TEST12 = suite.TEST12
SEP_HEAD = [r" & \multicolumn{3}{c}{Standard} & \multicolumn{6}{c}{Disentangling} & \multicolumn{3}{c}{Real cross-dataset shift} & & \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-10}\cmidrule(lr){11-13}"]


def rows_of(Rz, templates, star_fams=()):
    """Resolved, de-duplicated rows: (spec, label)."""
    out, seen = [], set()
    D = suite.default_selection()
    for t in templates:
        spec = Rz.resolve(t)
        if spec in seen: continue
        seen.add(spec)
        star = (not t.startswith("@")) and fam(spec) in star_fams and spec == D.get(fam(spec))
        out.append((spec, label(spec, Rz.S, star=star)))
    return out


# ================================================================================================ main tables
def main_stats(Rz):
    rows = rows_of(Rz, suite.MAIN_ROWS, star_fams=("unitta", "tribe", "caster"))
    C = {spec: [Rz.cell("R50", spec, s) for s in TEST12] for spec, _ in rows}
    full = [spec for spec, _ in rows if all(c.ok for c in C[spec])]
    V = np.array([[c.mean for c in C[spec]] for spec in full]) if full else np.zeros((0, 12))
    ranks = np.array([pd.Series(V[:, j]).rank(method="average").values for j in range(12)]).T if len(full) else V
    stat = {spec: (float(V[i].mean()), float(ranks[i].mean())) for i, spec in enumerate(full)}
    return rows, C, stat


def tab_main(Rz, rows, C, stat, keep=None, short=False):
    shown = [(s, l) for s, l in rows if keep is None or s in keep]
    lac = Rz.S["lac"]
    best = [best_rounded([C[s][j] for s, _ in shown]) for j in range(12)]
    body = []
    for spec, lab in shown:
        if spec == lac: body.append(r"\midrule")
        cells = [show(C[spec][j], bold=is_best(C[spec][j], best[j])) for j in range(12)]
        m, k = stat.get(spec, (np.nan, np.nan))
        body.append(row([lab] + cells + [fmt(m), fmt(k, 2)]))
    fl = flags_of([c for s, _ in shown for c in C[s]])
    n_full = len(stat)
    if short:
        cap = (r"Error (\%) on the twelve test streams (ResNet-50, RESISC45 source) for the strongest methods; all methods in "
               r"Appendix Table~\ref{tab:mainfull}. Mean over the twelve streams and mean rank among the " + str(n_full) +
               r" methods of Table~\ref{tab:mainfull} evaluated on all twelve streams (computed from unrounded errors). Mean of three seeds (0, 1, 2) in every cell. "
               r"$^\ast$Default configuration of a tuned method. Best per column among the methods shown in bold (ties on the rounded value are all bold). "
               + selected_note(Rz.S))
        lab_ = "tab:main"
    else:
        cap = (r"All methods on the twelve test streams (ResNet-50, RESISC45 source; error \%, mean of three seeds (0, 1, 2) in every cell). "
               r"Mean over the twelve streams and mean rank (ties averaged) among the " + str(n_full) + r" methods evaluated on all twelve streams, "
               r"both from unrounded errors; best per column in bold (ties on the rounded value are all bold). $^\ast$Default configuration of a "
               r"method whose configuration was tuned on validation; \uni{}: full UniTTA (BDN + COFA) in its validation-selected configuration. "
               r"Balanced BN uses TRIBE's official update rule (\ref{app:baselines}). " + selected_note(Rz.S))
        lab_ = "tab:mainfull"
    cap += flag_caption(fl)
    head = SEP_HEAD + [row(["Method"] + [stream_name(s) for s in TEST12] + ["Mean", "Rank"])]
    return table(cap, lab_, "l" + "c" * 14, head, body, env="sidewaystable")


def tab_seeds(Rz):
    rows = rows_of(Rz, suite.SEEDS_ROWS); St = suite.SEEDS_STREAMS
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(St))]
    body = [row([l] + [show(C[s][j], sd=True, bold=is_best(C[s][j], best[j])) for j in range(len(St))]) for s, l in rows]
    cap = (r"Matched seeds on the four main class-sorted streams: error (\%), mean$\pm$sd over seeds 0, 1, 2 on identical streams "
           r"(baselines in their validation-selected configurations)." + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:seeds", "l" + "c" * len(St), [row(["Method"] + [stream_name(s) for s in St])], body)


# ================================================================================================ sweep
def tab_sweep(Rz):
    rows = rows_of(Rz, suite.SWEEP_ROWS); St = suite.XC
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(St))]
    body = [row([l] + [show(C[s][j], sd=True, bold=is_best(C[s][j], best[j])) for j in range(len(St))]) for s, l in rows]
    cap = (r"Label-correlation sweep on the real-image streams (X protocol, batch 64): the same visits and the same per-image haze in every "
           r"ordering; only the order changes. Error (\%), mean$\pm$sd over seeds 0, 1, 2. Measured label statistics in Table~\ref{tab:sweepstats}."
           + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:sweep", "l" + "c" * len(St), [row(["Method"] + [stream_name(s) for s in St])], body)


def tab_sweepstats(Rz):
    p = f"{Rz.res}/sweep_label_stats.json"
    if not os.path.exists(p): raise Incomplete(f"{p} missing (scripts/sweep_label_stats.py)")
    Q = json.load(open(p)); body = []
    for s in suite.XC:
        q = Q[s]
        if list(q.get("seeds", [])) != list(suite.SEEDS): raise Incomplete(f"sweep label statistics of {s}: seeds {q.get('seeds')}")
        body.append(row([stream_name(s), fmt(q["classes_per_batch"]), fmt(q["eff_classes_per_batch"]), fmt(q["max_class_frac"], 2),
                         fmt(q["lag1_same"], 2), fmt(q["batch_overlap"], 2)]))
    cap = (r"Measured label statistics of the sweep streams (within visits, batch 64, mean over seeds 0--2). Classes: classes present per batch; "
           r"Eff.: effective classes per batch ($\exp$ of the label entropy); Max.: largest class share of a batch; Lag 1: probability that two "
           r"consecutive images share their class; Overlap: histogram intersection of consecutive batches.")
    return table(cap, "tab:sweepstats", "lccccc", [row(["Order", "Classes", "Eff.", "Max.", "Lag 1", "Overlap"])], body, adjust=False)


# ================================================================================================ held-out, R18
def tab_heldout(Rz):
    rows = rows_of(Rz, suite.HELD_ROWS); lac = Rz.S["lac"]; cols = [(ck, s) for ck in ("R50", "R18") for s in suite.HELD]
    C = {s: [Rz.cell(ck, s, st) for ck, st in cols] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(cols))]
    body = []
    for s, l in rows:
        if s == lac: body.append(r"\midrule")
        if s == "source_ref": l = l + r"$^{\mathrm{a}}$"
        body.append(row([l] + [show(C[s][j], sd=True, small_sd=True, bold=is_best(C[s][j], best[j])) for j in range(len(cols))]))
    head = [r" & \multicolumn{3}{c}{ResNet-50} & \multicolumn{3}{c}{ResNet-18}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            row(["Method"] + [stream_name(s) for _, s in cols])]
    cap = (r"Held-out evaluation with the frozen method (error \%, mean $\pm$ sd over seeds 0, 1, 2). RESISC45 source; targets CLRS, "
           r"RSD46-WHU and RSI-CB256, no added corruption; H-iid: i.i.d., batch size 64; H-sort64/H-sort16: class-sorted, batch size 64/16. "
           r"None of these datasets was used during development. Every configuration was selected with ResNet-50 on validation and is "
           r"used unchanged with ResNet-18. " + selected_note(Rz.S) + flag_caption(flags_of([c for v in C.values() for c in v])))
    post = (r"\\[2pt]\parbox{\linewidth}{\scriptsize $^{\mathrm{a}}$Source with the balanced class moments of \method{} in place of the BN "
            r"running statistics (no adaptation); see \ref{app:recal}.}")
    return table(cap, "tab:heldout", "lcccccc", head, body, env="table*", post=post)


def tab_r18(Rz):
    rows = rows_of(Rz, suite.R18_ROWS); lac = Rz.S["lac"]; St = suite.R18_STREAMS
    C = {s: [Rz.cell("R18", s, st) for st in St] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(St))]
    body = []
    for s, l in rows:
        if s == lac: body.append(r"\midrule")
        body.append(row([l] + [show(C[s][j], bold=is_best(C[s][j], best[j])) for j in range(len(St))]))
    sds = [c.sd for v in C.values() for c in v if c.n >= 2 and np.isfinite(c.sd)]
    cap = (r"Second backbone: ResNet-18 trained with the same recipe, frozen \method{} configuration and the baseline configurations "
           r"selected with ResNet-50 (error \%, mean of seeds 0, 1, 2; the standard deviation over seeds is at most " + fmt(max(sds) if sds else np.nan)
           + r" points)." + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:r18", "l" + "c" * len(St), [row(["Method"] + [stream_name(s) for s in St])], body, env="table*")


# ================================================================================================ NOTE, controls, mechlog
def tab_note(Rz):
    St = suite.CTRL; rows = []
    for t in suite.NOTE_ROWS:
        s = Rz.resolve(t)
        rows.append((s, label(s, Rz.S)))
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(St))]
    body = [row([l] + [show(C[s][j], sd=True, bold=is_best(C[s][j], best[j])) for j in range(len(St))]) for s, l in rows]
    cap = (r"Targeted NOTE comparison: error (\%), mean$\pm$sd over seeds 0, 1, 2. NOTE: official implementation through the UniTTA code "
           r"with default settings, run with two source models: a ResNet-50 fine-tuned with instance-aware BN (IABN) as in the original "
           r"method (same recipe as our checkpoint), and our BN-trained checkpoint with its BN layers replaced by IABN at test time, as in "
           r"the UniTTA benchmark." + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:note", "lccc", [row(["Method"] + [stream_name(s) for s in St])], body)


def tab_controls(Rz):
    rows = rows_of(Rz, suite.CTRL_ROWS); St = suite.CTRL
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    best = [best_rounded([C[s][j] for s, _ in rows]) for j in range(len(St))]
    body = [row([l] + [show(C[s][j], sd=True, bold=is_best(C[s][j], best[j])) for j in range(len(St))]) for s, l in rows]
    cap = (r"Controls (error \%, mean$\pm$sd over seeds 0, 1, 2): \method{} with the true class proportions of each batch in both passes "
           r"(oracle, a diagnostic that uses labels), and EMA-BN, which moves the BN statistics towards each batch with \method{}'s step "
           r"size (no class model), with and without the output prior correction." + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:controls", "lccc", [row(["Method"] + [stream_name(s) for s in St])], body)


MECH_COLS = ["p_tv_state", "p_tv_out", "drift_inst_loga", "drift_stored_loga", "disp_inst_loga", "disp_true_loga", "disp_inst_b", "disp_stored_b"]


def tab_mechlog(Rz):
    spec = Rz.resolve(suite.MECHLOG_ROWS[0]); body = []
    for st in suite.CTRL:
        per = []
        for sd in suite.SEEDS:
            d = Rz.run_log("R50", spec, st, sd)
            if d is None or any(c not in d for c in MECH_COLS):
                msg = f"mechlog: no valid {spec} log for {st} seed {sd}"
                if not Rz.allow: raise Incomplete(msg)
                Rz.problem(msg); continue
            m = d[MECH_COLS].mean()
            bad = [c for c in MECH_COLS if not np.isfinite(m[c])]
            if bad:                                                   # a non-finite statistic is a missing cell, not "--"
                msg = f"mechlog: {spec} {st} seed {sd}: no finite value in {bad}"
                if not Rz.allow: raise Incomplete(msg)
                Rz.problem(msg); continue
            per.append(m)
        if len(per) != len(suite.SEEDS): body.append(row([stream_name(st)] + [r"\pend"] * len(MECH_COLS))); continue
        m = pd.concat(per, axis=1).mean(axis=1)
        body.append(row([stream_name(st)] + [fmt(m[c], 3) for c in MECH_COLS]))
    head = [r" & \multicolumn{2}{c}{Proportion TV} & \multicolumn{2}{c}{Drift, $\log a$} & \multicolumn{2}{c}{Dispersion, $\log a$} & \multicolumn{2}{c}{Dispersion, $b/\sigma$}\\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            r"Stream & running ($\bar p$) & output ($p_{\text{EM}}$) & single batch & running code & single batch (est.\ $p$) & single batch (true $p$) & single batch (est.\ $p$) & running code\\"]
    cap = (r"Mechanism statistics of \method{} (labels used for diagnosis only), averaged over batches, BN layers and channels, then over "
           r"seeds 0, 1, 2: total-variation error of the class proportions used for the running code ($\bar p$) and for the output code "
           r"($p_{\text{EM}}$); drift (change from the previous batch of the same visit) and dispersion (distance from the mean of the visit) of "
           r"the code of a single batch with estimated or true proportions and of the running code, in $|\log a|$ and $|b|/\sigma_s$.")
    return table(cap, "tab:mechlog", "l" + "c" * 8, head, body, env="sidewaystable", size=r"\small")


# ================================================================================================ LAC design tables
def _lac_defaults():
    import inspect
    from lac.method import LAC
    return {k: v.default for k, v in inspect.signature(LAC.__init__).parameters.items() if v.default is not inspect._empty}


def _lac_value(spec, key):
    v = opts(spec).get(key)
    return v if v is not None else str(_lac_defaults()[key])


def tab_2x2(Rz):
    rows = rows_of(Rz, suite.X2_ROWS); St = suite.X2_STREAMS; lac = Rz.S["lac"]
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    body = []
    for s, _ in rows:
        sp = _lac_value(s, "state_p"); am = f"{float(_lac_value(s, 'amax')):g}"
        lab = ("EM" if sp == "em" else sp) + " & " + am + (" (final)" if s == lac else "")
        body.append(lab + " & " + " & ".join(show(c, sd=True, small_sd=True, bold=(s == lac)) for c in C[s]) + r"\\")
    cap = (r"Running proportions $\times$ clip of the running scale (error \%, mean$\pm$sd over seeds 0, 1, 2). Only the proportion "
           r"estimate written into the running code and $a_{\max}$ change; output pass, momentum, prior correction, initialization, seeds and "
           r"streams are identical. The final configuration is set in bold; it is not the best on every stream."
           + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:2x2", "ll" + "c" * len(St), [row([r"State $p$", r"$a_{\max}$"] + [stream_name(s) for s in St])], body, env="table*")


def _diff_label(spec, base):
    o, b = opts(spec), opts(base); keys = [k for k in o if o.get(k) != b.get(k)] + [k for k in b if k not in o]
    if not keys: return None
    return ", ".join(opts_text(f"lac:{k}={o.get(k, str(_lac_defaults().get(k)))}") for k in keys)


def tab_sens(Rz):
    rows = rows_of(Rz, suite.SENS_ROWS); St = suite.SENS_STREAMS; lac = Rz.S["lac"]
    C = {s: [Rz.cell("R50", s, st) for st in St] for s, _ in rows}
    body = []
    for s, _ in rows:
        if s == lac:
            lab = f"$w = {float(_lac_value(s, 'w')):g}$, $a_{{\\max}} = {float(_lac_value(s, 'amax')):g}$ (final)"
        else: lab = _diff_label(s, lac) or "final"
        m = np.mean([c.mean for c in C[s]]) if all(c.ok for c in C[s]) else np.nan
        body.append(row([lab] + [show(c) for c in C[s]] + [fmt(m)]))
        if s == lac: body.append(r"\midrule")
    cap = (r"Sensitivity of the running proportions (error \%, mean of seeds 0, 1, 2). $w$: weight of the mean prediction in $\bar p$; "
           r"$a_{\max}$: clip of the running scale $a$. One setting is changed at a time from the final configuration."
           + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:sens", "l" + "c" * (len(St) + 1), [row([""] + [stream_name(s) for s in St] + ["Mean"])], body, adjust=False)


def tab_abl(Rz):
    rows = rows_of(Rz, suite.ABL_ROWS)
    C = {s: [Rz.cell("R50", s, st) for st in TEST12] for s, _ in rows}
    body = [row([stream_name(st)] + [show(C[s][j]) for s, _ in rows]) for j, st in enumerate(TEST12)]
    means = [np.mean([c.mean for c in C[s]]) if all(c.ok for c in C[s]) else np.nan for s, _ in rows]
    body += [r"\midrule", row(["Mean"] + [fmt(m) for m in means])]
    head = [r" & \method{} & -- prior & -- output code & uniform\\", r"Stream & (final) & correction & from EM & $p$\\"]
    cap = (r"Ablation (error \%, mean of seeds 0, 1, 2). One component is removed from the final model; all other settings unchanged."
           + flag_caption(flags_of([c for v in C.values() for c in v])))
    return table(cap, "tab:abl", "lcccc", head, body, adjust=False)


# ================================================================================================ recal
def tab_recal(Rz):
    rows = rows_of(Rz, suite.RECAL_ROWS); body = []; allc = []
    for ck, name in (("R50", "as trained"), ("RECAL", "BN recalibrated")):
        for s, l in rows:
            c3, cr = Rz.cell(ck, s, "V3"), Rz.cell(ck, s, "RV"); allc += [c3, cr]
            body.append(row([name, l, show(c3, sd=True), show(cr, sd=True)]))
    cap = (r"BN-recalibration diagnostic on validation streams: the paper checkpoint as trained, and with its BN running statistics "
           r"re-estimated once on the clean training images (weights unchanged; one pinned checkpoint). Error (\%), mean$\pm$sd over seeds 0, 1, 2."
           + flag_caption(flags_of(allc)))
    return table(cap, "tab:recal", "llcc", [row(["Checkpoint", "Method"] + [stream_name(s) for s in ("V3", "RV")])], body, adjust=False)


# ================================================================================================ selection
def val_cells(Rz, spec):
    return {s: Rz.cell("R50", spec, s, suite.VAL_SEEDS[s]) for s in suite.VAL + ["RV"]}


def _check_sel(Rz, spec, C):
    """The selection file and the summary must agree on every validation number."""
    rec = next(r for r in Rz.selection["candidates"] if r["method"] == spec)
    for s, c in C.items():
        if c.ok and abs(c.mean - rec["per_stream"][s]) > 1e-6:
            raise SystemExit(f"selection.json disagrees with the summary for {spec} on {s}: {rec['per_stream'][s]} vs {c.mean}")


def tab_selection(Rz):
    T = suite.tune(); St = suite.VAL + ["RV"]; body = []; allc = []
    groups = {suite.canon(c): g for g, cs in suite.LAC_GROUPS.items() for c in cs}
    for f, cands in T.items():
        for i, m in enumerate(cands):
            C = val_cells(Rz, m); _check_sel(Rz, m, C); allc += list(C.values())
            score = np.mean([C[s].mean for s in St]) if all(c.ok for c in C.values()) else np.nan
            b = m == Rz.S.get(f)                                       # None: family pending (partial selection)
            name = ("final configuration" if f == "lac" else "default") if i == 0 else (groups.get(m, "") + ": " if f == "lac" else "") + opts_text(m)
            if f == "lac" and i == 0: name = "final configuration"
            body.append(row([(r"\method{}" if f == "lac" else label(T[f][0])) if i == 0 else "", name]
                            + [show(C[s], d=1) for s in St] + [(r"\textbf{" + fmt(score, 2) + "}") if b else fmt(score, 2)]))
        body.append(r"\midrule")
    body = body[:-1]
    dropped = "; ".join(f"{f}: {c} ({w})" for f, c, w in suite.TUNE_DROPPED)
    cap = (r"Validation selection, one rule for every tuned method: score = mean error over V-iid, V-sort64, V-sort16, V-fix (seed 0) and V-real "
           r"(mean of seeds 0--2); the default (first row of each method) is replaced only if another candidate is better by at least "
           + f"{suite.MARGIN:g}" + r" points (ties by the order shown). Selected configurations in bold. The configuration of \method{} is fixed, not selected on "
           r"validation: its first row is the final configuration; its other candidates (one change at a time) are reported for "
           r"transparency only. Optimizer profiles of the gradient-based "
           r"baselines: SGD with lr $10^{-4}$ (default), $2.5\cdot10^{-4}$, $10^{-3}$, and Adam with lr $10^{-4}$, $10^{-3}$ (SAR: SGD only). "
           r"Candidates not run: " + dropped.replace("_", r"\_") + "." + flag_caption(flags_of(allc)))
    return table(cap, "tab:selection", "ll" + "c" * (len(St) + 1), [row(["Method", "Candidate"] + [stream_name(s) for s in St] + ["Score"])],
                 body, size=r"\scriptsize")


def tab_val(Rz):
    St = suite.VAL + ["RV"]; specs = [suite.canon(m) for m in ("lac", "lac:w=0.75", "lac:w=0.5")]; body = []; allc = []
    for m in specs:
        C = val_cells(Rz, m); allc += list(C.values()); score = np.mean([C[s].mean for s in St]) if all(c.ok for c in C.values()) else np.nan
        lab = f"$w = {float(_lac_value(m, 'w')):g}$" + (" (final)" if m == Rz.S["lac"] else "")
        body.append(row([lab] + [show(C[s]) for s in St] + [fmt(score, 2)]))
    cap = (r"Validation error (\%) of the running code for three values of $w$ (rows of Table~\ref{tab:selection}). V-real: mean of seeds "
           r"0--2; other streams: seed 0 (the selection protocol)." + flag_caption(flags_of(allc)))
    return table(cap, "tab:val", "l" + "c" * (len(St) + 1), [row([""] + [stream_name(s) for s in St] + ["Mean"])], body, adjust=False)


# ================================================================================================ CIFAR, mech
def tab_cifar(Rz):
    p = f"{Rz.res}/cifar/cifar100c_runs.csv"
    if not os.path.exists(p): raise Incomplete(f"{p} missing (cifar/run_cifar.py --summary)")
    D = pd.read_csv(p); M = suite.CIFAR["methods"]; Sc = suite.CIFAR["scen"]; C = {}
    for m in M:
        for sc in Sc:
            r = D[(D.method == m) & (D.scenario == sc)]
            if sorted(r.seed) != sorted(suite.CIFAR["seeds"]) or not np.isfinite(r.err.astype(float)).all():
                msg = f"CIFAR {m} {sc}: seeds {sorted(r.seed)}"
                if not Rz.allow: raise Incomplete(msg)
                Rz.problem(msg); C[m, sc] = Cell(); continue
            C[m, sc] = Cell(r.err.tolist())
    best = [best_rounded([C[m, sc] for m in M]) for sc in Sc]
    names = {"lac": r"\textbf{\method{}}", "bn": "BN-Adapt", "unitta": "UniTTA", "lame": "LAME", "tribe": "TRIBE", "source": "Source"}
    body = [row([names[m]] + [show(C[m, sc], sd=True, bold=is_best(C[m, sc], best[j])) for j, sc in enumerate(Sc)]) for m in M]
    cap = (r"CIFAR-100-C in the official UniTTA benchmark code (ResNeXt-29 AugMix, batch size 64, 15 corruptions at severity 5, balanced): "
           r"error (\%), mean$\pm$sd over seeds 0, 1, 2. Official settings (class correlation, domain correlation): C-iid = i1n1 (i.i.d., 0.85), "
           r"C-corr-seq = n111 (0.95, 1.0: each domain once, in sequence), C-corr-mix = n1i1 (0.95, i.i.d.: domains mixed within batches), "
           r"C-corr = n1n1 (0.95, 0.85). \method{} uses its frozen configuration (no re-tuning); the baselines, including LAME ($k$-NN affinity, "
           r"$k=5$), use the official configurations of the benchmark.")
    return table(cap, "tab:cifar", "l" + "c" * len(Sc), [row(["Method"] + [stream_name(s) for s in Sc])], body)


def _mech_seed(d):
    A = pd.read_csv(f"{d}/affine_residual.csv"); C = pd.read_csv(f"{d}/code_spread.csv")
    Ls = sorted(A.layer.unique()); cor = A[A.domain != "clean"]
    aff = dict(clean=[float(A[(A.domain == "clean") & (A.layer == l)].one_minus_r2_pos_median.iloc[0]) for l in Ls],
               corrupted=[float(cor[cor.layer == l].one_minus_r2_pos_median.median()) for l in Ls],
               neg=[100 * float(cor[cor.layer == l].neg_scale_frac.median()) for l in Ls])
    c = C[(C.inputs == "oracle") & (C.bs == 64)]; Lc = sorted(c.layer.unique())
    v = lambda o, p: c[(c.order == o) & (c.p == p)].groupby("layer").std_log_a.mean()
    u, o = v("sorted", "uniform"), v("sorted", "oracle")
    sp = {"iid_oracle": [float(v("iid", "oracle")[l]) for l in Lc]}
    for p in ("oracle", "mean", "em", "uniform"):
        x = v("sorted", p); sp[p] = [float(x[l]) for l in Lc]
        sp["removed_" + p] = 100 * float(np.mean([(u[l] - x[l]) / (u[l] - o[l]) for l in Lc]))
    return Ls, aff, Lc, sp


def tab_mech(Rz):
    T, allp = [], {}
    for arch, name in (("resnet50", "ResNet-50"), ("resnet18", "ResNet-18")):
        ds = [f"{Rz.res}/analysis/{arch}_seed{sd}" for sd in suite.SEEDS]
        miss = [d for d in ds if not (os.path.exists(f"{d}/affine_residual.csv") and os.path.exists(f"{d}/code_spread.csv"))]
        if miss: raise Incomplete(f"analysis outputs missing: {miss}")
        allp[name] = [_mech_seed(d) for d in ds]
    avg = lambda xs: list(np.mean(np.array(xs), axis=0))
    for name, P in allp.items():
        Ls = P[0][0]
        T.append(rf"\multicolumn{{3}}{{l}}{{{name}, affine fit, BN layer}} & " + " & ".join(map(str, Ls)) + r" & \\\midrule")
        for k, lab, d in (("clean", "clean", 2), ("corrupted", "corrupted", 2), ("neg", r"$a<0$ (\%)", 0)):
            T.append(r" & & " + lab + " & " + " & ".join(fmt(x, d) for x in avg([p[1][k] for p in P])) + r" & \\" + (r"\midrule" if k == "neg" else ""))
    for name, P in allp.items():
        Lc = P[0][2]
        T.append(rf"\multicolumn{{3}}{{l}}{{{name}, code spread, BN layer}} & " + " & ".join(map(str, Lc)) + r" & removed\\\midrule")
        T.append(r" & i.i.d. & true $p$ & " + " & ".join(fmt(x, 3) for x in avg([p[3]["iid_oracle"] for p in P])) + r" & \\")
        for p_, pn in (("oracle", "true $p$"), ("mean", "mean pred."), ("em", "EM"), ("uniform", "uniform $p$")):
            rem = np.mean([p[3]["removed_" + p_] for p in P])
            T.append((r" & sorted" if p_ == "oracle" else " & ") + f" & {pn} & " + " & ".join(fmt(x, 3) for x in avg([p[3][p_] for p in P]))
                     + f" & {fmt(rem, 0)}\\%" + r"\\")
        T.append(r"\midrule")
    T = T[:-1]
    cap = (r"Validity of the affine model (mean over three analysis seeds 0, 1, 2: images and corruption draws). Top: median $1-R^2$ of a "
           r"class-shared affine fit of the target class means to the source class means (scale $a \geq 0$), at five depths of the frozen "
           r"source network (clean: sampling floor; corrupted: median over the ten test corruptions at severity 5), and the median fraction of "
           r"channels whose best-fit scale is negative. Bottom: spread of the batch codes of one domain across batches (sd of $\log a$, mean "
           r"over channels and four domains; batch 64), with every estimator of $p$ applied to the same layer inputs; ``removed'' is the share "
           r"of the uniform-$p$ gap removed by each estimator, averaged over layers.")
    L = [r"\begin{table*}[t]", r"\centering\footnotesize", f"\\caption{{{cap}}}", r"\label{tab:mech}", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lllcccccc}", r"\toprule"] + T + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L) + "\n"


# ================================================================================================ short table, checks
def short_templates():
    """suite.SHORT_ROWS with every literal default of a tuned family (TRIBE, CASTER, ...) replaced by its selected spec
    ("@family"), unless the selected template is listed too: the short table shows the configurations selected on validation."""
    T = list(suite.SHORT_ROWS); fixed = getattr(suite, "FIXED", {"lac": "lac"})
    tuned = {f for f, c in suite.TUNE.items() if len(c) > 1 and f not in fixed}
    return [("@" + t) if (t in tuned and "@" + t not in T) else t for t in T]


REF_ROLES = [("R50", "ResNet-50 (paper checkpoint)"), ("R18", "ResNet-18"), ("IABN", "ResNet-50 with IABN (NOTE)"),
             ("RECAL", "ResNet-50, BN recalibrated")]


def refcheck_file(k):
    """File name of the record of role k written by run.py --refcheck: <arch>-<role>.json."""
    import run as RUN
    return f"{RUN.REFCHECK_ROLES[k][0]}-{k}.json"


def tab_refcheck(Rz):
    """Clean accuracy and BN-statistics agreement of every checkpoint (RES/refcheck/<arch>-<role>.json, run.py --refcheck)."""
    body, n = [], set()
    for k, name in REF_ROLES:
        p = f"{Rz.res}/refcheck/{refcheck_file(k)}"
        if not os.path.exists(p): raise Incomplete(f"{p} missing (run.py --refcheck --role {k})")
        j = json.load(open(p)); bs = j.get("bn_stats") or {}
        want = Rz.pin(k)
        if want and str(j.get("ckpt_sha1", ""))[:12] != want: raise SystemExit(f"{p}: checkpoint {j.get('ckpt_sha1')} != pinned {want}")
        vals = [need(j.get("acc_source"), f"refcheck {k} acc_source"), need(j.get("acc_source_ref"), f"refcheck {k} acc_source_ref"),
                need(bs.get("median_sym_ratio"), f"refcheck {k} median_sym_ratio"), need(bs.get("median_ratio"), f"refcheck {k} median_ratio")]
        n.add(int(need(j.get("n_test"), f"refcheck {k} n_test")))
        body.append(row([name, fmt(100 * vals[0]), fmt(100 * vals[1]), fmt(vals[2], 2), fmt(vals[3], 2)]))
    if len(n) != 1: raise SystemExit(f"refcheck: different numbers of test images {sorted(n)}")
    cap = (rf"Clean RESISC45 test accuracy (\%, all {n.pop():,} test images) of every source checkpoint with its BN running statistics "
           r"(Source) and with the balanced class moments that \method{} uses as reference statistics (reference statistics), and the "
           r"agreement of the two: $r$ = running variance / reference variance per channel; median over all BN channels of "
           r"$\max(r, 1/r)$ and of $r$.")
    head = [r" & \multicolumn{2}{c}{Clean accuracy (\%)} & \multicolumn{2}{c}{Variance ratio}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Checkpoint & Source & reference stat. & median $\max(r,1/r)$ & median $r$\\"]
    return table(cap, "tab:refcheck", "lcccc", head, body, adjust=False)


def tab_caster_accept(Rz):
    """CASTER in its selected configuration: gate acceptance rate per test stream and the error on accepted / rejected
    batches (summary columns accept_rate, err_accepted, err_rejected; mean over seeds; "--" only where the group is empty)."""
    spec = Rz.resolve("@caster"); body, empty, cells = [], False, []
    for s in TEST12:
        acc, ea, er = [], [], []
        for sd in suite.SEEDS:
            r = Rz.index.get(("resnet50", spec, s, sd))
            if r is None: raise Incomplete(f"caster acceptance: no run of {spec} on {s} seed {sd}")
            a = need(getattr(r, "accept_rate", np.nan), f"caster accept_rate {s} seed {sd}"); acc.append(a)
            if a > 0: ea.append(need(getattr(r, "err_accepted", np.nan), f"caster err_accepted {s} seed {sd}"))
            if a < 100: er.append(need(getattr(r, "err_rejected", np.nan), f"caster err_rejected {s} seed {sd}"))
        c = Rz.cell("R50", spec, s); cells.append(c); empty |= not (ea and er)
        body.append(row([stream_name(s), fmt(np.mean(acc)), fmt(np.mean(ea)) if ea else "--", fmt(np.mean(er)) if er else "--", show(c)]))
    cap = (r"CASTER (" + label(spec, Rz.S) + r", configuration of the tables): share of batches whose certificate accepts the transported "
           r"prediction (\%), and the error (\%) on the accepted and on the rejected batches (the frozen head predicts there), mean of seeds "
           + ", ".join(map(str, suite.SEEDS)) + r"; last column: error on the whole stream." + (" --: no batch in this group." if empty else "")
           + flag_caption(flags_of(cells)))
    return table(cap, "tab:caster_accept", "lcccc", [row(["Stream", r"Accepted (\%)", "Error, accepted", "Error, rejected", "Error, all"])],
                 body, adjust=False)


# ================================================================================================ driver
def build_all(res, out, allow=False, only=None, verify_selection=True):
    from make_cost import tab_cost
    from make_figures import fig_sweep, fig_time
    if os.path.exists(out) and os.listdir(out): raise SystemExit(f"{out} exists and is not empty: give a new folder (outputs are never written over earlier files)")
    os.makedirs(out, exist_ok=True)
    Rz = Results(res, allow_incomplete=allow, verify_selection=verify_selection)
    M = {}

    def main(**kw):   # computed inside the job, so that a missing cell gives the clean "incomplete" exit
        if not M: M["v"] = main_stats(Rz)
        return tab_main(Rz, *M["v"], **kw)
    jobs = {"tab_lac_main.tex": lambda: main(),
            "tab_main_short.tex": lambda: main(keep={Rz.resolve(t) for t in short_templates()}, short=True),
            "tab_seeds.tex": lambda: tab_seeds(Rz), "tab_sweep.tex": lambda: tab_sweep(Rz), "tab_sweepstats.tex": lambda: tab_sweepstats(Rz),
            "tab_heldout.tex": lambda: tab_heldout(Rz), "tab_r18.tex": lambda: tab_r18(Rz), "tab_note.tex": lambda: tab_note(Rz),
            "tab_controls.tex": lambda: tab_controls(Rz), "tab_mechlog.tex": lambda: tab_mechlog(Rz), "tab_2x2.tex": lambda: tab_2x2(Rz),
            "tab_sens.tex": lambda: tab_sens(Rz), "tab_abl.tex": lambda: tab_abl(Rz), "tab_recal.tex": lambda: tab_recal(Rz),
            "tab_selection.tex": lambda: tab_selection(Rz), "tab_val.tex": lambda: tab_val(Rz), "tab_cifar.tex": lambda: tab_cifar(Rz),
            "tab_mech.tex": lambda: tab_mech(Rz), "tab_cost.tex": lambda: tab_cost(Rz),
            "tab_refcheck.tex": lambda: tab_refcheck(Rz), "tab_caster_accept.tex": lambda: tab_caster_accept(Rz),
            "fig_time.pdf": lambda: fig_time(Rz, f"{out}/fig_time.pdf"), "fig_sweep.pdf": lambda: fig_sweep(Rz, f"{out}/fig_sweep.pdf")}
    written, failed = [], {}
    for name, fn in jobs.items():
        if only and name.split(".")[0].replace("tab_", "").replace("fig_", "") not in only and name.split(".")[0] not in only: continue
        try: txt = fn()
        except Incomplete as e:
            if not allow: raise SystemExit(f"{name}: incomplete: {e}")
            failed[name] = str(e); continue
        if name.endswith(".tex"): open(f"{out}/{name}", "w", encoding="utf-8", newline="\n").write(txt)
        written.append(name); print("wrote", name, flush=True)
    sha = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    inputs = {p: sha(f"{Rz.res}/{p}") for p in ("runs/summary.csv", "runs_iabn/summary.csv", "runs/selection.json", "cifar/cifar100c_runs.csv",
                                                 "bench/bench_resnet50.csv", "sweep_label_stats.json", "CKPTS.json")
                                                + tuple(f"refcheck/{refcheck_file(k)}" for k, _ in REF_ROLES)}
    json.dump(dict(results=Rz.res, inputs=inputs, written=written, not_written=failed, problems=Rz.problems, selection=Rz.S,
                   grid_sha1=Rz.selection["grid_sha1"]), open(f"{out}/BUILD.json", "w"), indent=1)
    if failed or Rz.problems:
        open(f"{out}/MISSING.md", "w").write("# Incomplete cells / tables\n\n" + "\n".join(f"* {k}: {v}" for k, v in failed.items())
                                              + "\n" + "\n".join(f"* {p}" for p in Rz.problems) + "\n")
        print(f"INCOMPLETE: {len(failed)} tables not written, {len(Rz.problems)} problems (see {out}/MISSING.md)", flush=True)
    return written, failed, Rz.problems


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("res"); ap.add_argument("out")
    ap.add_argument("--allow-incomplete", action="store_true"); ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    build_all(a.res, a.out, a.allow_incomplete, a.only)


if __name__ == "__main__":
    main()
