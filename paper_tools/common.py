"""Shared pieces of the paper generators: paper names (explicit, at emission time), result loading with per-cell checks,
LaTeX formatting.

A results folder RES has the layout written by run_all.py:
  RES/runs/summary.csv, RES/runs/selection.json, RES/runs/*.csv|json   ResNet-50, ResNet-18 and BN-recalibrated runs
  RES/runs_iabn/summary.csv (+ runs)                                    NOTE with its IABN-trained source
  RES/cifar/cifar100c_runs.csv, RES/bench/bench_resnet50.csv, RES/analysis/<arch>_seed<k>/*.csv, RES/sweep_label_stats.json
  RES/CKPTS.json (pinned checkpoint hashes, optional)

Every cell is checked (Results.cell): exactly one run per required seed, status "ok" or "nonfinite" (anything else is
rejected), one checkpoint hash per architecture (and the pinned one if RES/CKPTS.json exists). Runs with status
"nonfinite" (non-finite outputs remain in float32; counted as errors) are marked with a superscript d, runs that were
rerun in float32 (precision "fp32-fallback") with a superscript f; the caption explains every mark that occurs.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import suite  # noqa: E402

# ================================================================================================ names
STREAM = {"S1": "S-iid", "S3": "S-sort64", "S4": "S-sort16", "D1": "Fix-iid", "D2": "Fix-sort64", "D3": "Few-iid", "D4-i": "Swap-iid",
          "D4-s64": "Swap-sort64", "D4-s16": "Swap-sort16", "X1": "X-iid", "X3": "X-sort64", "X4": "X-sort16", "H1": "H-iid",
          "H3": "H-sort64", "H4": "H-sort16", "V1L": "V-iid", "V3": "V-sort64", "V4": "V-sort16", "V5": "V-fix", "RV": "V-real",
          "C1": "C-iid", "C2": "C-corr-seq", "C3": "C-corr-mix", "C4": "C-corr",
          "XC-iid": "i.i.d.", "XC-dir0.3": "Dir 0.3", "XC-dir0.1": "Dir 0.1", "XC-dir0.01": "Dir 0.01", "XC-sorted": "sorted"}
BASE = {"source": "Source", "source_ref": "Source, reference statistics", "bn": "BN-Adapt", "alpha_bn": r"$\alpha$-BN", "tent": "TENT",
        "eata": "EATA", "sar": "SAR", "roid": "ROID", "reservoirtta": "ReservoirTTA", "rotta": "RoTTA", "unmix": "UnMix-TNS",
        "lame": "LAME", "bbn_v5": "Balanced BN", "membn": "MemBN", "unitta_bdn": "UniTTA-BDN", "unitta": "UniTTA (BDN + COFA)",
        "tribe": "TRIBE", "caster": "CASTER", "lac": r"\textbf{\method{}}", "note": "NOTE, IABN at test time only",
        "note_iabn": "NOTE, source trained with IABN", "ema_bn": "EMA-BN (control)", "lac_oracle": r"\method{}, true proportions (oracle)",
        "lac_log": r"\method{} (logged)"}
GRAD = {"tent", "eata", "sar", "roid", "reservoirtta", "rotta", "tribe", "note"}      # methods that back-propagate
OPTNAME = {"opt": None, "lr": "lr", "gamma": r"$\gamma$", "tau": r"$\tau$", "knn": "$k$", "alpha": r"$\kappa$", "amax": r"$a_{\max}$",
           "amax_out": r"$a_{\max}^{\mathrm{out}}$", "w": "$w$", "state_p": "running $p$", "out_p": "output $p$", "prior": "prior correction",
           "gate": "gate", "oracle": "oracle", "selection": "selection", "d_margin": r"$\epsilon_{\mathrm{red}}$ (redundancy margin)",
           "reset_constant": "model-recovery threshold"}
PENDING = "selection=pending"      # option of the placeholder spec of a family without a selection yet (Results.resolve)


def stream_name(s): return STREAM.get(s, s)


def fam(spec): return spec.partition(":")[0]


def opts(spec):
    """Options of a canonical spec as an ordered dict of strings."""
    a = spec.partition(":")[2]
    return dict(x.split("=", 1) for x in a.split(",") if x)


def _num(v):
    try:
        f = float(v)
        return f"{f:g}"
    except ValueError: return v


def opts_text(spec):
    """Readable options, e.g. "Adam, lr 0.001", "$k$-NN, $k=3$", "$\\gamma$ 0"."""
    o = opts(spec); parts = []
    if fam(spec) == "lame":
        aff = o.pop("affinity", "rbf"); k = o.pop("knn", "5")
        parts.append(("$k$-NN" if aff == "knn" else "RBF") + f", $k={k}$")
    if "opt" in o: parts.append({"sgd": "SGD", "adam": "Adam"}.get(o.pop("opt"), "?"))
    for k, v in o.items():
        nm = OPTNAME.get(k, k.replace("_", r"\_"))
        if k == "prior": parts.append("no prior correction" if v in ("0", "False") else "prior correction"); continue
        if k in ("state_p", "out_p"): parts.append(f"{nm} {'none (state pass)' if v == 'state' else v.replace('em', 'EM')}"); continue
        parts.append(f"{nm} {_num(v)}")
    return ", ".join(parts)


def label(spec, S=None, star=False):
    """Paper label of a canonical spec. With the selection S: a non-default selected configuration of UniTTA is \\uni{};
    other non-default selected configurations get a dagger (configuration in the caption); star marks default rows of
    families that were tuned (UniTTA, TRIBE, CASTER)."""
    if spec == "note_iabn": return BASE["note_iabn"]
    f = fam(spec); base = BASE.get(f, f)
    D = suite.default_selection()
    if S is not None and f in S and spec == S[f] and spec != D[f]:
        return r"\uni{}" if f == "unitta" else base + r"$^\dagger$"
    if f == "caster" and opts(spec).get("gate") == "0": return "CASTER, no gate"
    if f in ("lac_oracle", "lac_log", "ema_bn"):
        o = {k: v for k, v in opts(spec).items() if k not in ("oracle",)}
        if f == "ema_bn" and o.get("prior") == "1": return "EMA-BN + prior correction"
        return base
    if spec != f and not (S is not None and f in S and spec == S[f]):
        if f == "lac": return r"\method{}, " + opts_text(spec)
        return f"{base} ({opts_text(spec)})"
    return base + (r"$^\ast$" if star else "")


def selected_note(S):
    """Caption sentence listing the non-default validation selections."""
    D = suite.default_selection(); ch = [f for f in suite.TUNE if f in S and S[f] != D[f]]
    pend = [f for f in suite.TUNE if f not in S]          # partial selection (only with --allow-incomplete)
    pend = (" Selection pending: " + ", ".join(plain(f) for f in pend) + ".") if pend else ""
    if not ch: return "Every tuned family kept its default configuration on validation (Table~\\ref{tab:selection})." + pend
    return ("Configurations selected on validation (Table~\\ref{tab:selection}): "
            + "; ".join(f"{plain(f)}: {opts_text(S[f]) or 'default'}" for f in ch) + "." + pend)


def plain(f): return r"\method{}" if f == "lac" else BASE.get(f, f)


# ================================================================================================ results
class Incomplete(RuntimeError):
    pass


class Cell:
    __slots__ = ("mean", "sd", "n", "values", "flags")

    def __init__(self, values=(), flags=()):
        self.values = list(values); self.n = len(self.values); self.flags = set(flags)
        self.mean = float(np.mean(self.values)) if self.n else float("nan")
        self.sd = float(np.std(self.values, ddof=1)) if self.n >= 2 else float("nan")

    @property
    def ok(self): return self.n > 0 and np.isfinite(self.mean)


FLAG_TEXT = {"d": r"$^{\mathrm{d}}$: non-finite outputs remained in at least one seed even in float32; they are counted as errors.",
             "f": r"$^{\mathrm{f}}$: at least one seed produced non-finite outputs under mixed precision and was rerun entirely in float32."}
CK_ARCH = {"R50": "resnet50", "R18": "resnet18", "RECAL": "resnet50/recal", "IABN": "resnet50/iabn"}


class Results:
    def __init__(self, res, allow_incomplete=False, verify_selection=True):
        self.res = os.path.abspath(res); self.allow = allow_incomplete; self.problems = []
        p = f"{self.res}/runs/summary.csv"
        if not os.path.exists(p): raise SystemExit(f"{p} missing: run the summary first (run_all.py --finish-only)")
        R = pd.read_csv(p)
        ip = f"{self.res}/runs_iabn/summary.csv"
        if os.path.exists(ip):
            I = pd.read_csv(ip); I = I[I.arch == "resnet50"].copy(); I["arch"] = "resnet50/iabn"; R = pd.concat([R, I], ignore_index=True)
        bad = R[~R.status.isin(["ok", "nonfinite"])]
        if len(bad): self.problem(f"{len(bad)} runs with status {sorted(set(bad.status))} ignored")
        R = R[R.status.isin(["ok", "nonfinite"])]
        if "precision" not in R: R["precision"] = "amp"
        key = ["arch", "method", "stream", "seed"]; dup = R[R.duplicated(key, keep=False)]
        if len(dup): raise SystemExit(f"the summaries hold the same job (arch, spec, stream, seed) more than once: {dup[key].drop_duplicates().head(10).values.tolist()}")
        self.R = R
        self.pins = json.load(open(f"{self.res}/CKPTS.json")) if os.path.exists(f"{self.res}/CKPTS.json") else {}
        ck = R.groupby("arch").ckpt_hash.unique()
        multi = {a: list(v) for a, v in ck.items() if len(v) > 1}
        if multi: raise SystemExit(f"several checkpoints within one architecture: {multi}")
        for k, a in CK_ARCH.items():       # pin: CKPTS.json, else suite.PINNED for the paper checkpoints (R50, R18)
            if self.pin(k) and a in ck.index and ck[a][0] != self.pin(k):
                raise SystemExit(f"{a}: checkpoint {ck[a][0]} != pinned {self.pin(k)}")
        exp = self.pin("R50")
        # --allow-incomplete: a PARTIAL selection is accepted (families still blocked by missing validation runs are listed
        # in MISSING.md and their selected rows are \pend); the strict build requires the complete selection
        self.selection = suite.load_selection(f"{self.res}/runs", verify=verify_selection, expected_ckpt=exp, partial=allow_incomplete)
        self.S = self.selection["selected"]
        self.pending = [f for f in suite.TUNE if f not in self.S]
        if self.pending:
            self.problem(f"selection.json is partial: no selection yet for the families {self.pending} (blocked by "
                         f"{len(self.selection.get('missing', []))} validation runs missing or invalid); their selected rows are pending")
        self.index = {(r.arch, r.method, r.stream, int(r.seed)): r for r in R.itertuples()}

    def problem(self, msg):
        if msg not in self.problems: self.problems.append(msg)

    def pin(self, k):
        """Pinned 12-character hash of checkpoint k: CKPTS.json (sha1_12, or the prefix of sha1), else suite.PINNED (the
        paper checkpoints R50 / R18), else None."""
        rec = self.pins.get(k) or {}
        return rec.get("sha1_12") or (rec.get("sha1") or "")[:12] or suite.PINNED.get(k)

    def resolve(self, t):
        """Canonical spec of a row template. A template of a family that the (partial) selection does not hold yet gives a
        placeholder spec "<family>:selection=pending[,...]", which no run has: its cells are missing (\\pend)."""
        f = suite.template_family(t)
        if f is not None and f not in self.S:
            over = t[1:].partition("/")[2]
            return suite.compose(f"{f}:{PENDING}", None, [tuple(x.split("=", 1)) for x in over.split(",") if x])
        return suite.resolve(t, self.S)

    def cell(self, ck, spec, stream, seeds=suite.SEEDS, what="err"):
        """Mean over the required seeds; raises Incomplete (or records the problem with --allow-incomplete)."""
        if spec == "note_iabn": ck, spec = "IABN", "note"
        arch = CK_ARCH[ck]; vals, flags, miss = [], set(), []
        for sd in seeds:
            r = self.index.get((arch, spec, stream, sd))
            if r is None or not np.isfinite(getattr(r, what)): miss.append(sd); continue
            vals.append(float(getattr(r, what)))
            if r.status == "nonfinite": flags.add("d")
            if str(r.precision) == "fp32-fallback": flags.add("f")
        if miss:
            msg = f"missing {ck} {spec} {stream} seeds {miss}"
            if not self.allow: raise Incomplete(msg)
            self.problem(msg); return Cell()
        return Cell(vals, flags)

    def run_log(self, ck, spec, stream, seed):
        """Per-batch log of a run that passed the summary (None if it did not)."""
        import run as RUN
        arch, src, sub = suite.CKPTS[ck]
        if (CK_ARCH[ck], spec, stream, seed) not in self.index: return None
        p = RUN.run_base(f"{self.res}/{sub}", stream, spec, seed, arch, src) + ".csv"
        return pd.read_csv(p) if os.path.exists(p) else None


# ================================================================================================ formatting
def fmt(v, d=1): return "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def need(v, what):
    """A value that must be finite (bench, refcheck, CASTER gate statistics): Incomplete otherwise (no silent "--")."""
    try: f = float(v)
    except (TypeError, ValueError): raise Incomplete(f"{what}: not a number ({v!r})")
    if not np.isfinite(f): raise Incomplete(f"{what}: not finite ({v!r})")
    return f


def sup(flags): return "".join(f"$^{{\\mathrm{{{f}}}}}$" for f in sorted(flags))


def show(c, d=1, sd=False, small_sd=False, bold=False):
    """Text of a cell: value, marks, optional sd (only for n >= 2)."""
    if not c.ok: return r"\pend"
    s = fmt(c.mean, d)
    if bold: s = r"\textbf{" + s + "}"
    s += sup(c.flags)
    if sd and c.n >= 2:
        s += (r"{\scriptsize$\pm$" + fmt(c.sd, d) + "}") if small_sd else (r"$\pm$" + fmt(c.sd, d))
    return s


def best_rounded(cells, d=1, lower=True):
    """Best value per column on the rounded display (ties bolded); NaN-safe. cells: list of Cell."""
    v = [round(c.mean, d) for c in cells if c.ok]
    if not v: return None
    return min(v) if lower else max(v)


def is_best(c, best, d=1): return best is not None and c.ok and round(c.mean, d) == best


def flags_of(cells):
    f = set()
    for c in cells: f |= c.flags
    return f


def flag_caption(flags): return (" " + " ".join(FLAG_TEXT[f] for f in sorted(flags))) if flags else ""


def table(caption, label_, colspec, header, body, env="table", size=r"\footnotesize", adjust=True, pre=(), post=""):
    L = [rf"\begin{{{env}}}" + ("[t]" if env in ("table", "table*") else ""), r"\centering" + size, f"\\caption{{{caption}}}", f"\\label{{{label_}}}",
         r"\setlength{\tabcolsep}{3pt}"]
    if adjust: L.append(r"\begin{adjustbox}{max width=" + (r"\textheight" if env == "sidewaystable" else r"\textwidth") + "}")
    L += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"] + list(pre) + header + [r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}"]
    if adjust: L.append(r"\end{adjustbox}")
    if post: L.append(post)
    L.append(rf"\end{{{env}}}")
    return "\n".join(L) + "\n"


def row(cells): return " & ".join(cells) + r"\\"
