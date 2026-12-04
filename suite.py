"""Experiment plan of the paper and the validation selection (one rule for every method family).

  python suite.py --select --out RES/runs --cache RES/cache --ckpt CKPT     # validation selection -> RES/runs/selection.json
  python suite.py --select --partial ...                                    # per family: blocked families listed, exit 3
  python suite.py --prep --arch resnet50 --source resisc45 --cache C --out RES/runs --ckpt CKPT --prep_streams S1 V1L ...
  python suite.py --list final --out RES/runs                               # resolved jobs of one phase
  python suite.py --summary --out RES/runs                                  # fail-closed summary (run.summarize)

Everything that decides WHICH runs exist and WHICH cells the paper tables show is defined here, once:
  TUNE      validation candidates of every method family (default first). The selection rule is the same for all families
            except the FIXED ones: LAC's configuration is frozen ("lac"); its candidates are run and reported, never selected.
  TABLES    every run-based table of the paper: checkpoint, rows (spec templates), streams, seeds.
  templates "lac" (literal spec); "@tribe" (spec selected for the family on validation); "@lac/prior=0" (selected spec with
            option prior=0); "@lac>lac_log" (another method name that takes the selected LAC options); "@caster/gate=0".
run_all.py, bench.py, scripts/make_plan.py and paper_tools/* read these definitions; nothing downstream hard-codes a
selected configuration: it is read from selection.json (verified by _sel).
"""
import argparse
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================================== streams, seeds, checkpoints
TEST12 = ["S1", "S3", "S4", "D1", "D2", "D3", "D4-i", "D4-s64", "D4-s16", "X1", "X3", "X4"]
VAL = ["V1L", "V3", "V4", "V5"]                  # seed 0
VAL_SEEDS = {"V1L": (0,), "V3": (0,), "V4": (0,), "V5": (0,), "RV": (0, 1, 2)}
SEEDS = (0, 1, 2)
XC = ["XC-iid", "XC-dir0.3", "XC-dir0.1", "XC-dir0.01", "XC-sorted"]
HELD = ["H1", "H3", "H4"]
CTRL = ["D2", "S4", "X3"]
# checkpoint key -> (arch, source, runs sub-folder). NOTE with its IABN-trained source writes to its own folder, because
# run.run_base does not put the checkpoint into the file name.
CKPTS = {"R50": ("resnet50", "resisc45", "runs"), "R18": ("resnet18", "resisc45", "runs"),
         "IABN": ("resnet50", "resisc45", "runs_iabn"), "RECAL": ("resnet50", "recal", "runs")}
PINNED = {"R50": "5cea7ab58893", "R18": "8142a42d3495"}     # paper checkpoints (sha1 prefix); IABN / RECAL: built once, pinned then
CKPT_FILES = {"R50": "source_resnet50_hf_224.pt", "R18": "source_resnet18_resisc45_224.pt", "IABN": "source_resnet50_iabn_224.pt"}
# TRIBE on ResNet-50 with batch size > 16 on a RESISC45-pool stream (every stream without real target datasets) needs more
# than 24 GB: out of memory on 16-GB T4s, ~21 GB measured on S1, and V3 / V5 ran out of memory on a 4090 twice in the earlier
# campaign. These jobs go to the A100 phase. TRIBE batch 64 on the real-image streams (X*, H*, XC-*) stays on the 4090
# (~9.3 GB measured).
def big_streams():
    """Streams on which a ResNet-50 TRIBE job is big (A100): batch size > 16 and a RESISC45 pool (no real target data)."""
    from lac.streams import STREAMS
    return {s for s, st in STREAMS.items() if st.batch_size > 16 and not st.real}

# ======================================================================================== validation grid
_OPT = [":opt=sgd,lr=0.00025", ":opt=sgd,lr=0.001", ":opt=adam,lr=0.0001", ":opt=adam,lr=0.001"]   # default: SGD 1e-4
LAC_GROUPS = {   # display groups of the LAC design candidates (one family, one-at-a-time deviations from the final model)
    "running proportions": ["lac:state_p=em", "lac:state_p=uniform", "lac:state_p=em,amax=4"],
    "running clip $a_{\\max}$": ["lac:amax=1.5", "lac:amax=3", "lac:amax=4"],
    "output code": ["lac:out_p=state", "lac:out_p=mean", "lac:out_p=uniform"],
    "EM shrinkage $\\kappa$": ["lac:alpha=16"],
    "output clip": ["lac:amax_out=2"],
    "weight $w$": ["lac:w=0.75", "lac:w=0.5"],
    "prior correction": ["lac:prior=0"],
}
TUNE = {   # family -> candidates, default first; ties are broken by this order
    "lac": ["lac"] + [c for g in LAC_GROUPS.values() for c in g],
    "tribe": ["tribe", "tribe:lr=0.0005", "tribe:lr=0.0001"],
    "caster": ["caster", "caster:tau=0.5", "caster:tau=1.5"],
    "unitta": ["unitta", "unitta:gamma=0.05", "unitta:gamma=0"],
    "lame": ["lame", "lame:knn=3", "lame:affinity=knn,knn=5", "lame:affinity=knn,knn=3", "lame:affinity=knn,knn=1"],
    "tent": ["tent"] + ["tent" + o for o in _OPT],
    # EATA: official d_margin 0.05 (ImageNet, K = 1000) may filter out most samples for K = 45 (|cos| ~ 1/sqrt(45) = 0.15),
    # so the research-code value 0.4 is one more candidate (default optimizer)
    "eata": ["eata"] + ["eata" + o for o in _OPT] + ["eata:d_margin=0.4"],
    # SAR keeps SGD as the SAM base optimizer: lr grid; plus the model-recovery threshold: the official 0.2 (ImageNet) may
    # reset the model on almost every batch for K = 45 (confident filtered samples), so "never reset" is one more candidate
    "sar": ["sar", "sar:lr=0.00025", "sar:lr=0.001", "sar:reset_constant=0"],
    "roid": ["roid"] + ["roid" + o for o in _OPT],
    "reservoirtta": ["reservoirtta"] + ["reservoirtta" + o for o in _OPT],
    "rotta": ["rotta"],                                          # official configuration (Adam 1e-3), not tuned
}
# candidates of the inventory that the current code cannot express (or that were dropped), recorded with the reason
TUNE_DROPPED = [
    ("lac", "output-code mixing weight 0.3 vs 1 (research grid tr30/tr100)", "the output pass uses eta = 1 (fixed in lac/method.py)"),
    ("lac", "separate kappa for the EM of the state pass (research grid 16, 64)", "one alpha serves both passes in lac/method.py"),
    ("lac_mem", "domain-memory variant (w = 0.75, w = 1)", "variant dropped from the paper"),
    ("rotta", "optimizer profiles (Adam 1e-4, SGD 1e-4 / 2.5e-4 / 1e-3)", "RoTTA is run in its official configuration"),
]
MARGIN = 0.3
# Families whose configuration is FIXED (not selected on validation). LAC's configuration is frozen (lac/method.py, the
# "lac" spec); its design candidates (TUNE["lac"]) are still run on validation and reported, but never used to select it.
FIXED = {"lac": "lac"}
RULE = ("LAC is fixed (the frozen spec 'lac'); its design candidates are run on validation and reported only. Every other "
        "family: score = mean of the errors on V-iid, V-sort64, V-sort16, V-fix (seed 0) and the mean error on V-real "
        "(seeds 0-2); the default (first candidate) is replaced by the best candidate only if round(score(default) - "
        "score(best), 6) >= 0.3; ties by list order; per family fail-closed: a family is selected only if every validation "
        "run of every one of its candidates is present and valid (a missing run blocks only that family); non-finite "
        "outputs count as errors")
# the selection of the current paper: used ONLY for dry-run estimates and the plan report, never for real jobs (assumed_selection)
ASSUMED_SELECTION = {f: c[0] for f, c in TUNE.items()}
ASSUMED_SELECTION.update(unitta="unitta:gamma=0", lame="lame:affinity=knn,knn=3")


_CANON = {}


def canon(spec):
    """Canonical spec (run.canonical_spec: keys sorted, numbers normalised); file names, manifests and summaries use it."""
    if spec not in _CANON:
        import run as RUN
        _CANON[spec] = RUN.canonical_spec(spec)
    return _CANON[spec]


def tune():
    """TUNE with canonical specs (same order)."""
    return {f: [canon(m) for m in c] for f, c in TUNE.items()}


def default_selection(): return {f: canon(c[0]) for f, c in TUNE.items()}


def fixed_selection(): return {f: canon(v) for f, v in FIXED.items()}


def selected_families(): return [f for f in TUNE if f not in FIXED]


def assumed_selection(): return {f: canon(v) for f, v in ASSUMED_SELECTION.items()}


def tune_grid_sha1():
    return hashlib.sha1(json.dumps(dict(TUNE=TUNE, VAL=VAL, VAL_SEEDS={k: list(v) for k, v in VAL_SEEDS.items()}, margin=MARGIN,
                                        rule=RULE), sort_keys=True).encode()).hexdigest()[:12]


# ======================================================================================== spec templates
def _parse(spec):
    name, _, a = spec.partition(":")
    return name, [tuple(x.split("=", 1)) for x in a.split(",") if x]


def compose(base, name=None, over=()):
    """Spec `base` with method name `name` (default: the same) and options `over` (replacing equal keys in place)."""
    n, items = _parse(base); d = dict(items)
    for k, v in over: d[k] = v
    n = name or n
    return n + (":" + ",".join(f"{k}={v}" for k, v in d.items()) if d else "")


def resolve(t, S):
    """Canonical spec of template `t` under the selection S (family -> spec). "note_iabn" (NOTE with its IABN-trained
    source, a table row, not a spec) is returned unchanged."""
    if t == "note_iabn": return t
    if not t.startswith("@"): return canon(t)
    head, _, over = t[1:].partition("/")
    fam, _, newname = head.partition(">")
    base = FIXED.get(fam) or S.get(fam)                     # a fixed family never depends on the selection
    if base is None: raise KeyError(f"no selection for family {fam!r}")
    return canon(compose(base, newname or None, [tuple(x.split("=", 1)) for x in over.split(",") if x]))


def template_family(t):
    """Family a row template depends on (None for a literal spec or a template of a fixed family)."""
    if not t.startswith("@"): return None
    fam = t[1:].partition("/")[0].partition(">")[0]
    return None if fam in FIXED else fam


def family(spec): return spec.partition(":")[0]


# ======================================================================================== paper tables (run-based cells)
MAIN_ROWS = ["source", "bn", "alpha_bn", "@tent", "@eata", "@sar", "@roid", "@reservoirtta", "@rotta", "unmix", "@lame", "bbn_v5",
             "membn", "unitta_bdn", "unitta", "@unitta", "tribe", "@tribe", "caster", "@caster", "@lac"]
SHORT_ROWS = ["source", "bn", "alpha_bn", "@roid", "bbn_v5", "membn", "unitta_bdn", "@unitta", "tribe", "caster", "@lac"]
SEEDS_ROWS = ["@lac", "@unitta", "unitta_bdn", "@tribe", "@caster", "membn"]
SEEDS_STREAMS = ["S3", "S4", "D4-s64", "D4-s16"]
HELD_ROWS = ["source", "source_ref", "bn", "unitta_bdn", "unitta", "@unitta", "@tribe", "@caster", "@lame", "@caster/gate=0", "@lac"]
R18_ROWS = ["source", "bn", "unitta_bdn", "unitta", "@unitta", "@tribe", "@caster", "@lac"]
R18_STREAMS = ["X1", "X3", "X4", "S1", "S3", "S4", "D3", "D4-s16"]
ABL_ROWS = ["@lac", "@lac/prior=0", "@lac/out_p=state", "@lac/state_p=uniform,out_p=state"]
X2_ROWS = ["@lac", "@lac/state_p=em", "@lac/amax=4", "@lac/state_p=em,amax=4"]
X2_STREAMS = ["D1", "V5", "S3", "S4", "D4-s16", "X1", "X3", "X4"]
SENS_ROWS = ["@lac", "@lac/w=0.75", "@lac/w=0.5", "@lac/amax=1.5", "@lac/amax=3", "@lac/amax=4"]
SENS_STREAMS = ["S3", "S4", "D4-s64", "X1", "X3", "X4"]
SWEEP_ROWS = ["@lac", "bn", "@unitta", "@lame", "@tribe"]
CTRL_ROWS = ["@lac", "@lac>lac_oracle/oracle=both", "ema_bn", "ema_bn:prior=1"]
MECHLOG_ROWS = ["@lac>lac_log"]
RECAL_ROWS = ["source", "source_ref", "bn", "@lac", "@unitta", "membn"]
NOTE_ROWS = ["@lac", "note_iabn", "note", "@unitta", "@tribe"]
BENCH_ROWS = ["source", "bn", "alpha_bn", "membn", "@caster", "unitta_bdn", "@unitta", "note", "@tribe", "@lame", "@roid", "@rotta",
              "@reservoirtta", "@lac"]
TIME_PANELS = [("D1", ["@lac", "@lac/state_p=em"]), ("S4", ["@lac", "@lac/amax=4", "bn", "@unitta"]), ("D2", ["@lac", "ema_bn", "@unitta", "@tribe"])]

TABLES = {   # table -> list of blocks (checkpoint key, row templates, streams); all with seeds 0-2
    "main": [("R50", MAIN_ROWS, TEST12)],
    "abl": [("R50", ABL_ROWS, TEST12)],
    "2x2": [("R50", X2_ROWS, X2_STREAMS)],
    "sens": [("R50", SENS_ROWS, SENS_STREAMS)],
    "sweep": [("R50", SWEEP_ROWS, XC)],
    "heldout": [("R50", HELD_ROWS, HELD), ("R18", HELD_ROWS, HELD)],
    "r18": [("R18", R18_ROWS, R18_STREAMS)],
    "note": [("IABN", ["note"], ["D2", "S4", "X3", "X4"]), ("R50", ["note"], CTRL), ("R50", ["@lac", "@unitta", "@tribe"], CTRL)],
    "controls": [("R50", CTRL_ROWS, CTRL)],
    "mechlog": [("R50", MECHLOG_ROWS, CTRL)],
    "recal": [("R50", RECAL_ROWS, ["V3", "RV"]), ("RECAL", RECAL_ROWS, ["V3", "RV"])],
}
NOT_RUN_TABLES = ["selection", "val", "short", "seeds", "sweepstats", "cost", "cifar", "mech", "fig_time", "fig_sweep"]


def validation_jobs():
    """(ck, stream, spec, seed) of every validation run of the selection."""
    T = tune()
    return [("R50", s, m, sd) for f in T for m in T[f] for s in VAL + ["RV"] for sd in VAL_SEEDS[s]]


def table_jobs(S, literal=None, blocked=None):
    """Jobs (ck, stream, spec, seed) of the run-based tables under the selection S. literal=True: only rows independent of
    the selection (literal specs and templates of a FIXED family); False: only rows that depend on the selection; None: all.
    blocked: a list; rows whose family has no selection in S are skipped and their (family, template) appended to it
    (default: KeyError)."""
    J = []
    for blocks in TABLES.values():
        for ck, rows, streams in blocks:
            for t in rows:
                dep = template_family(t) is not None
                if literal is not None and dep == literal: continue
                if blocked is not None and dep and S.get(template_family(t)) is None:
                    if (template_family(t), t) not in blocked: blocked.append((template_family(t), t))
                    continue
                spec = resolve(t, S)
                if spec == "note_iabn": continue                       # the IABN row of tab_note is the "note" run of ck IABN
                J += [(ck, s, spec, sd) for s in streams for sd in SEEDS]
    return list(dict.fromkeys(J))


def is_big(job):
    """ResNet-50 TRIBE with batch size > 16 on a RESISC45-pool stream (see big_streams): A100 only."""
    ck, s, spec, sd = job
    if CKPTS[ck][0] != "resnet50" or family(spec) != "tribe": return False
    from lac.streams import STREAMS
    st = STREAMS[s]
    return st.batch_size > 16 and not st.real


def phase_jobs(phase, S=None, blocked=None):
    """Jobs of a phase (in order of importance). S: selection (required for final-selected; may be partial when `blocked`
    is a list: rows of families without a selection are then skipped and listed in it)."""
    V = validation_jobs()
    if phase == "validation": return V
    seen = set(V)
    if phase == "final-fixed": return [j for j in table_jobs(S or {}, literal=True) if j not in seen]
    if phase == "final-selected":
        fixed = set(table_jobs(S or {}, literal=True))
        return [j for j in table_jobs(S, literal=False, blocked=blocked) if j not in seen and j not in fixed]
    raise ValueError(phase)


def all_jobs(S):
    return list(dict.fromkeys(phase_jobs("validation") + phase_jobs("final-fixed", S) + phase_jobs("final-selected", S)))


# legacy names (tests/test_audit.py)
def profile_tune_jobs(): return [CKPTS[c][:2] + (s, m, sd) for c, s, m, sd in validation_jobs()]


def profile_jobs(profile, S): return [CKPTS[c][:2] + (s, m, sd) for c, s, m, sd in all_jobs(S) if c != "IABN"]


# ======================================================================================== estimates (A100 ms / image)
MS_A100 = {"source": 0.4, "source_ref": 0.4, "bn": 0.5, "alpha_bn": 0.7, "tent": 2.2, "eata": 1.0, "sar": 5.4, "unmix": 2.1, "roid": 2.0,
           "reservoirtta": 3.0, "rotta": 4.0, "lame": 0.7, "bbn_v5": 5.0, "membn": 5.5, "unitta_bdn": 7.0, "unitta": 7.2, "tribe": 15.0,
           "caster": 0.5, "lac": 3.2, "note": 11.0, "lac_log": 12.0, "lac_oracle": 3.2, "ema_bn": 1.5}
IMAGES = {"S1": 100000, "S3": 100000, "S4": 100000, "D1": 30000, "D2": 30000, "D3": 34200, "D4-i": 60000, "D4-s64": 60000,
          "D4-s16": 60000, "X1": 14400, "X3": 14400, "X4": 14400, "H1": 10800, "H3": 10800, "H4": 10800, "V1L": 70000, "V3": 21000,
          "V4": 21000, "V5": 30000, "RV": 14400, **{s: 14400 for s in XC}}
R18_FACTOR = 0.5
# GPU memory estimate per job (GB, 24-GB card scheduler); smoke.py measurements raise these if larger
MEM_GB = {"tribe": (16.0, 10.0), "note": (12.0, 12.0), "reservoirtta": (8.0, 6.0), "rotta": (8.0, 6.0), "sar": (8.0, 5.0), "tent": (6.0, 4.0),
          "eata": (6.0, 4.0), "roid": (7.0, 5.0), "lac_log": (4.0, 3.0)}
MEM_DEFAULT = (3.5, 2.5)
MEM_BIG_GB = 30.0      # a big job (is_big) needs more than a 4090 has; A100 admission estimate


def est_hours(job, factor=1.0):
    ck, s, spec, sd = job
    ms = MS_A100.get(family(spec), 5.0) * (R18_FACTOR if CKPTS[ck][0] == "resnet18" else 1.0)
    return IMAGES.get(s, 14400) * ms / 3.6e6 * factor


def mem_gb(job):
    from lac.streams import STREAMS
    if is_big(job): return MEM_BIG_GB
    bs = STREAMS[job[1]].batch_size
    m = MEM_GB.get(family(job[2]), MEM_DEFAULT); g = m[0] if bs > 16 else m[1]
    return g * (0.6 if CKPTS[job[0]][0] == "resnet18" else 1.0)


# ======================================================================================== selection
def _run_manifest(runs, job):
    import run as RUN
    arch, src, _ = CKPTS[job[0]]
    return RUN.run_base(runs, job[1], job[2], job[3], arch, src)


def choose(err):
    """The selection rule, per family. err: {(canonical spec, stream, seed): error}. Returns (selected, rows, missing):
    selected has an entry for every family that can be selected (FIXED families always: their candidates are reported in
    `rows`, never used to select); a family with any missing or non-finite validation run of any candidate is absent
    (blocked); missing lists the (stream, spec, seed) runs that block a family."""
    rows, missing, sel = [], [], {}
    for f, cands in tune().items():
        vals, miss_f = {}, []
        for m in cands:
            per = {}
            for s in VAL + ["RV"]:
                e = [err.get((m, s, sd)) for sd in VAL_SEEDS[s]]
                bad = [sd for sd, x in zip(VAL_SEEDS[s], e) if x is None or not np.isfinite(x)]
                miss_f += [(s, m, sd) for sd in bad]
                per[s] = float(np.mean(e)) if not bad else float("nan")
            vals[m] = float(np.mean(list(per.values())))
            rows.append(dict(family=f, method=m, val_mean=vals[m], per_stream=per))
        if f in FIXED:
            sel[f] = canon(FIXED[f])
        elif miss_f:
            missing += miss_f; continue
        else:
            best = min(cands, key=lambda m: (round(vals[m], 6), cands.index(m)))
            sel[f] = best if round(vals[cands[0]] - vals[best], 6) >= MARGIN else cands[0]
        for r in rows:
            if r["family"] == f: r["selected"] = r["method"] == sel[f]; r["fixed"] = f in FIXED
    return sel, rows, missing


def is_complete(sel): return all(f in (sel or {}) for f in TUNE)


def select(out, write=True, planbook=None, expected_ckpt=None, expected_env=None, partial=False):
    """Validation selection of every family (TUNE) with one rule (RULE). Deletes any old selection.json first. Strict
    (default): writes a new one only if every family is selected, else raises RuntimeError ("selection refused").
    partial=True: writes the families that can be selected (a missing run blocks only its family; "complete" and
    "pending_families" in the file) and raises only if no non-fixed family can be selected. The file records the checkpoint
    hash and the log SHA-1 of every validation run used. A run with status "nonfinite" (non-finite outputs even after the
    float32 fallback, counted as errors) is a valid, finished result of its candidate and is used with its error."""
    import run as RUN
    p = f"{out}/selection.json"
    if write and os.path.exists(p): os.remove(p)
    R = RUN.summarize(out, planbook, expected_ckpt, write=False, expected_env=expected_env)
    if len(R): R = R[(R.arch == "resnet50") & R.status.isin(["ok", "nonfinite"])]
    err, used = {}, {}
    for ck, s, m, sd in validation_jobs():
        r = R[(R.method == m) & (R.stream == s) & (R.seed == sd)] if len(R) else R
        if len(r) != 1: continue
        base = _run_manifest(out, (ck, s, m, sd))
        try: man = json.load(open(base + ".json"))
        except Exception: continue
        if not man.get("log_sha1"): continue
        err[m, s, sd] = float(r.err.iloc[0])
        used[f"{s}|{m}|{sd}"] = dict(log_sha1=man["log_sha1"], ckpt_hash=man["ckpt_hash"], code_hash=man["code_hash"],
                                     status=str(r.status.iloc[0]), precision=str(man.get("precision", "")))
    S = selection_record(err, used, (expected_ckpt or {}).get(("resnet50", "resisc45")), partial=partial)
    if write:
        tmp = f"{p}.{os.getpid()}.tmp"; json.dump(S, open(tmp, "w"), indent=1); os.replace(tmp, p)
    print("selection:", S["selected"], "" if S["complete"] else f"(PARTIAL: pending {S['pending_families']})", flush=True)
    return S["selected"]


def _family_runs(f):
    """Keys 'stream|spec|seed' of every validation run of family f."""
    return {f"{s}|{m}|{sd}" for m in tune()[f] for s in VAL + ["RV"] for sd in VAL_SEEDS[s]}


def selection_record(err, used, expected_ckpt=None, partial=False):
    """The content of selection.json from the validation errors and the record of every run used (log_sha1, ckpt_hash,
    ...); raises RuntimeError("selection refused ...") when the selection cannot be made (strict: any family blocked;
    partial: no non-fixed family can be selected)."""
    sel, rows, missing = choose(err)
    pending = [f for f in TUNE if f not in sel]
    if pending and not partial:
        raise RuntimeError(f"selection refused: families {pending} blocked by {len(missing)} validation runs missing, invalid "
                           f"or not finite, e.g. {missing[:10]}")
    if not any(f in sel for f in selected_families()):
        raise RuntimeError(f"selection refused: no family can be selected ({len(missing)} validation runs missing, e.g. {missing[:10]})")
    keep = set()                                   # the runs of the selected families (FIXED: the candidate runs that exist)
    for f in sel: keep |= _family_runs(f)
    used = {k: v for k, v in used.items() if k in keep}
    for f in sel:
        if f not in FIXED and not _family_runs(f) <= set(used):
            raise RuntimeError(f"selection refused: the runs used for {f} do not match the validation grid")
    ck = sorted({u["ckpt_hash"] for u in used.values()})
    if len(ck) != 1: raise RuntimeError(f"selection refused: validation runs with several checkpoints {ck}")
    if expected_ckpt not in (None, ck[0]): raise RuntimeError(f"selection refused: checkpoint {ck[0]} != expected {expected_ckpt}")
    return dict(selected=sel, complete=not pending, pending_families=pending, missing=[list(m) for m in missing],
                fixed=fixed_selection(), candidates=rows, grid_sha1=tune_grid_sha1(), ckpt_hash=ck[0], runs=used, rule=RULE,
                margin=MARGIN, dropped=[dict(family=f, candidate=c, reason=w) for f, c, w in TUNE_DROPPED])


_SEL_CACHE = {}


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def _check_record(S, p, expected_ckpt=None, partial=False):
    if S.get("grid_sha1") != tune_grid_sha1():
        raise RuntimeError(f"{p} was made with another validation grid ({S.get('grid_sha1')} != {tune_grid_sha1()}); rerun the selection")
    sel = S.get("selected", {})
    if set(sel) - set(TUNE): raise RuntimeError(f"{p}: unknown families {sorted(set(sel) - set(TUNE))}")
    if not partial and set(sel) != set(TUNE): raise RuntimeError(f"{p}: incomplete selection {sorted(sel)} (pending {S.get('pending_families')})")
    for f, v in FIXED.items():
        if f in sel and sel[f] != canon(v): raise RuntimeError(f"{p}: fixed family {f} selected as {sel[f]} != {canon(v)}")
    if expected_ckpt and S.get("ckpt_hash") != expected_ckpt: raise RuntimeError(f"{p}: checkpoint {S.get('ckpt_hash')} != expected {expected_ckpt}")


def load_selection(out, verify=True, expected_ckpt=None, partial=False):
    """selection.json of the runs folder `out`, verified: same grid, the expected ResNet-50 checkpoint, every selected
    family complete in the record, and every validation run it used still has the same log (manifest log_sha1 and the
    file itself). partial=False (default): every family must be selected; True: a partial selection is accepted (the
    driver runs the jobs of the selected families; the others stay blocked)."""
    p = f"{out}/selection.json"
    if not os.path.exists(p): raise RuntimeError(f"no {p}: the validation selection has not been made (jobs that depend on it are blocked)")
    key = (os.path.abspath(p), os.path.getmtime(p), verify, expected_ckpt, partial)
    if key in _SEL_CACHE: return _SEL_CACHE[key]
    S = json.load(open(p))
    _check_record(S, p, expected_ckpt, partial)
    if verify:
        want, allowed = set(), set()
        for f in S["selected"]:
            allowed |= _family_runs(f)
            if f not in FIXED: want |= _family_runs(f)
        runs = set(S.get("runs", {}))
        if not want <= runs or not runs <= allowed:
            raise RuntimeError(f"{p}: the list of validation runs does not match the grid of the selected families")
        for k, u in S["runs"].items():
            s, m, sd = k.split("|"); base = _run_manifest(out, ("R50", s, m, int(sd)))
            try: man = json.load(open(base + ".json"))
            except Exception: raise RuntimeError(f"{p}: validation run {k} has no manifest any more")
            if man.get("log_sha1") != u["log_sha1"] or man.get("ckpt_hash") != S["ckpt_hash"] or _sha1(base + ".csv") != u["log_sha1"]:
                raise RuntimeError(f"{p}: validation run {k} changed after the selection; rerun the selection")
    _SEL_CACHE[key] = S
    return S


def load_selection_file(path, expected_ckpt=None, partial=True):
    """A copy of selection.json at an arbitrary path (e.g. the 4090's selection on the A100 machine), loaded as is: grid,
    fixed families and checkpoint are checked; the validation runs are not (they are on the other machine)."""
    if not os.path.isfile(path): raise RuntimeError(f"selection file {path}: not found")
    S = json.load(open(path)); _check_record(S, path, expected_ckpt, partial)
    return S


def selection_digest(selected):
    """Digest of a selection ({family: spec}) that does not depend on how selection.json was serialized (line endings,
    indentation, key order): bench / cost-table checks compare this, never the file bytes."""
    return hashlib.sha1(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def _sel(out, required=True, expected_ckpt=None, partial=False):
    """Selected spec per family (verified). required=False: the defaults when no selection exists (dry runs only)."""
    if not required and not os.path.exists(f"{out}/selection.json"): return default_selection()
    return load_selection(out, expected_ckpt=expected_ckpt, partial=partial)["selected"]


# ======================================================================================== CIFAR-100-C (official UniTTA code)
CIFAR = dict(scen=["C1", "C2", "C3", "C4"], methods=["lac", "bn", "unitta", "lame", "tribe", "source"], seeds=[0, 1, 2])


def mech_summary(out):
    """MECH.md: code statistics of lac_log runs (mean over batches)."""
    import glob
    import pandas as pd
    rows = []
    for p in glob.glob(f"{out}/*__lac_log*__seed*.csv"):
        try:
            d = pd.read_csv(p); cols = [c for c in d.columns if c.startswith(("state_", "out_", "stored_", "p_tv_", "p_true_", "drift_", "disp_"))]
            rows.append(dict(stream=d.stream[0], seed=int(d.seed[0]), arch=d.arch[0], **d[cols].mean().round(3).to_dict()))
        except Exception as e: print(f"mech_summary: {os.path.basename(p)} skipped ({type(e).__name__})", flush=True)
    if rows:
        open(f"{out}/MECH.md", "w").write("# Mechanism diagnostics (lac_log)\n\n" + pd.DataFrame(rows).sort_values(["arch", "stream", "seed"]).to_markdown(index=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--select", action="store_true", help="validation selection of every family -> <out>/selection.json")
    ap.add_argument("--partial", action="store_true", help="--select: write the families that can be selected (exit 3 if some are blocked)")
    ap.add_argument("--list", default=None, choices=["validation", "final-fixed", "final-selected"])
    ap.add_argument("--out", default="runs"); ap.add_argument("--cache", default="cache"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=2, help="data-loader workers (prep only)")
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"]); ap.add_argument("--source", default="resisc45", choices=["resisc45", "recal"])
    ap.add_argument("--prep_streams", nargs="*", default=[], help="prep: build the image pools / metadata of these streams")
    ap.add_argument("--caster", action="store_true", help="prep: also the CASTER statistics")
    ap.add_argument("--expected", default=None, help="JSON {\"arch|source\": ckpt_hash} for --select / --summary")
    ap.add_argument("--expected-env", dest="expected_env", default=None, help="JSON {\"device_type\": ..., \"torch\": ...} for --select / --summary")
    a = ap.parse_args()
    if a.list:
        S = _sel(a.out, required=a.list == "final-selected")
        for j in phase_jobs(a.list, S): print(*j)
        return
    import run as RUN
    exp = None
    if a.expected: exp = {tuple(k.split("|")): v for k, v in json.loads(a.expected).items()}
    pb = RUN.PlanBook([f"{a.out}/_poolmeta", a.cache])
    env = json.loads(a.expected_env) if a.expected_env else None
    if a.summary:
        mech_summary(a.out); RUN.summarize(a.out, pb, exp, expected_env=env); return
    if a.select:   # exit codes: 0 complete, 3 partial selection written (--partial), 2 refused (nothing written)
        try: S = select(a.out, planbook=pb, expected_ckpt=exp, expected_env=env, partial=a.partial)
        except RuntimeError as e: print(str(e), flush=True); raise SystemExit(2)
        if not is_complete(S): raise SystemExit(3)
        return
    if a.prep:
        from lac import data as D
        ctx = RUN.Context(a.cache, a.ckpt, a.workers, arch=a.arch, source=a.source)
        for st in a.prep_streams: ctx.pool(RUN.STREAMS[st])
        # fail closed: the pools of the requested streams must have the pinned SHA-1 (lac.data.EXPECTED_POOL_SHA1)
        keys = {f"{ctx.dataset}__{RUN.pool_key(RUN.STREAMS[st])}" for st in a.prep_streams}
        exp = {k: v for k, v in D.EXPECTED_POOL_SHA1.items() if k in keys}
        missing = sorted(keys - set(exp))
        if missing and os.environ.get("LACTTA_ALLOW_UNPINNED") != "1":
            raise SystemExit(f"prep: no pinned pool SHA-1 for {missing} in lac.data.EXPECTED_POOL_SHA1 (set LACTTA_ALLOW_UNPINNED=1 for development only)")
        D.check_pools(ctx, exp, strict=True)
        if a.caster: ctx.caster_stats()
        RUN.reference_check(ctx); RUN.export_poolmeta([a.cache], f"{a.out}/_poolmeta")
        print(f"prep done ({a.arch}/{a.source}): {len(a.prep_streams)} streams, checkpoint {ctx.ckpt_hash}", flush=True)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
