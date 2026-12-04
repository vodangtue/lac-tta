"""Merge result folders by their RUN FILES and summarize again (fail-closed), instead of merging summaries.

  python paper_tools/merge_results.py OUT SRC1 [SRC2 ...] [--expected-env '{"device_type": "cuda", "torch": "2.8.0+cu128"}']

Each SRC is a result folder (or zip) with runs/ (and optionally runs_iabn/, cifar/, bench/, analysis/, audit/, refcheck/,
equivalence.json, sweep_label_stats.json, CKPTS.json). For every run manifest the key is (stream, method, seed, arch,
source, ckpt_hash, code_hash). Every copy is verified with run.validate_run against the current code and its exact batch
plan; status order ok > nonfinite > anything else (not copied); an "ok" copy that replaces a "nonfinite" one is logged.
A run present in several sources (duplicate) is always reported: the copy whose log SHA-1 selection.json references wins
(validation runs), else the better status, else the FIRST source given (keep first origin). A run whose error is not
finite stops the merge. Manifests and logs are copied together, the pool metadata too (conflicting pool metadata stops
the merge).
Sharded rerun (main machine + shard machines): the MAIN source is the one with runs/selection.json (validation runs,
selection, cifar, analysis, bench, refcheck, ...); a shard source holds its shard of the final runs, CKPTS.json and
selection_used.json (the copy of the selection its final-selected jobs used). selection.json is taken from the main source
only and copied BYTE FOR BYTE (never re-serialized); if several sources have one, they must agree. Every
selection_used.json must have the digest of the main selection (suite.selection_digest of the selected specs), otherwise
the merge is refused: that shard ran with another selection.
CKPTS.json: merged per key (union of the keys of all sources); a key present in several sources must have the same
sha1 / sha1_12 (whichever both records have; path, pinned time and other fields are ignored), otherwise the merge stops;
the record of the first source that has the key is kept. The summary checks every run against these pins; R50 / R18
without a record fall back to suite.PINNED, any other checkpoint without a pin must at least be the same in all its runs.
The other folders and files are merged file by file: a file present in several sources must have identical content,
except that the main source's copy wins over a shard's (logged); a conflict between two other sources stops the merge.
Temporary folders of extracted zips are removed at the end. Finally run.summarize writes OUT/runs/summary.csv (and
runs_iabn); the selection is verified against the merged runs (suite.load_selection).
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run as RUN  # noqa: E402
import suite  # noqa: E402

RANK = {"ok": 0, "nonfinite": 1}
EXTRA_DIRS = ("cifar", "bench", "analysis", "audit", "refcheck")
EXTRA_FILES = ("equivalence.json", "sweep_label_stats.json")
NAMES = {}                                    # source folder -> the name given on the command line (zips: the zip file)


def nm(s): return NAMES.get(s, s)


def src_dir(p, temps):
    """Folder of a source (a zip is extracted into a temporary folder, recorded in temps for removal)."""
    if zipfile.is_zipfile(p):
        d = tempfile.mkdtemp(prefix="merge_"); temps.append(d); zipfile.ZipFile(p).extractall(d)
        sub = [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
        if not os.path.isdir(f"{d}/runs") and len(sub) == 1 and os.path.isdir(f"{d}/{sub[0]}/runs"): return f"{d}/{sub[0]}"
        return d
    if not os.path.isdir(p): raise SystemExit(f"source {p} is neither a folder nor a zip")
    return p


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def merge_runs(sub, srcs, out, cache=None, prefer=None):
    """Union of the valid runs of <src>/<sub> of every source in <out>/<sub>. prefer: {(stream, spec, seed, arch, source):
    log SHA-1} of the runs selection.json references; among duplicates that copy wins. Returns (number of runs, log lines)."""
    dst = f"{out}/{sub}"; os.makedirs(f"{dst}/_poolmeta", exist_ok=True); best, log = {}, []; prefer = prefer or {}; ndup = 0
    for k, s in enumerate(srcs):
        for pm in glob.glob(f"{s}/{sub}/_poolmeta/*.npz"):
            q = f"{dst}/_poolmeta/{os.path.basename(pm)}"
            if not os.path.exists(q): shutil.copy(pm, q)
            elif RUN.read_poolmeta(pm)[2] != RUN.read_poolmeta(q)[2]: raise SystemExit(f"pool metadata {os.path.basename(pm)} differs between sources")
    pb = RUN.PlanBook([f"{dst}/_poolmeta"] + ([cache] if cache else []))
    import pandas as pd
    from lac.metrics import stream_metrics
    for k, s in enumerate(srcs):
        for j in sorted(glob.glob(f"{s}/{sub}/*.json")):
            try: man = json.load(open(j))
            except Exception: continue
            if not isinstance(man, dict) or "stream" not in man: continue
            arch, src = man.get("arch", "resnet50"), man.get("source", "resisc45")
            key = (man["stream"], man["method"], int(man["seed"]), arch, src, man.get("ckpt_hash"), man.get("code_hash"))
            want = RUN.make_manifest(man["stream"], man["method"], man["seed"], arch, src, man["ckpt_hash"])
            st, why = RUN.validate_run(j[:-5], want, pb, RUN.dataset_of(src))
            if st not in RANK: log.append(f"skip {os.path.basename(j)} from {nm(s)}: {st} {why}"); continue
            e = stream_metrics(pd.read_csv(j[:-5] + ".csv"))["err"]
            if not (e == e) or e in (float("inf"), float("-inf")): raise SystemExit(f"{j}: error is not finite")
            cur = best.get(key)
            if cur is None: best[key] = (st, j, s); continue
            ndup += 1; hn, hc = sha1(j[:-5] + ".csv"), sha1(cur[1][:-5] + ".csv"); ref = prefer.get(key[:5])
            same = "identical logs" if hn == hc else "DIFFERENT logs"
            if ref is not None and ref in (hn, hc):               # the copy selection.json references wins, whatever the order
                if hc != ref:
                    log.append(f"duplicate {os.path.basename(j)} ({same}): the copy from {nm(s)} is the one selection.json references; "
                               f"it replaces the copy from {nm(cur[2])}")
                    best[key] = (st, j, s)
                else: log.append(f"duplicate {os.path.basename(j)} in {nm(s)} ({same}): kept the copy from {nm(cur[2])} (referenced by selection.json)")
            elif RANK[st] < RANK[cur[0]]:
                log.append(f"replace {os.path.basename(j)}: the {st} copy from {nm(s)} replaces the {cur[0]} copy from {nm(cur[2])}")
                best[key] = (st, j, s)
            else: log.append(f"duplicate {os.path.basename(j)} in {nm(s)} ({same}): kept the first valid copy, from {nm(cur[2])}")
    if ndup: log.insert(0, f"{ndup} duplicate runs (the same job in several sources), listed below")
    for key, (st, j, s) in best.items():
        b = RUN.run_base(dst, key[0], key[1], key[2], key[3], key[4])
        if os.path.exists(b + ".json"): raise SystemExit(f"two different jobs map to {b} (checkpoint or code differs): {key}")
        shutil.copy(j[:-5] + ".csv", b + ".csv"); shutil.copy(j, b + ".json")
    return len(best), log


def agree(srcs, rel):
    found = [(s, json.load(open(f"{s}/{rel}"))) for s in srcs if os.path.exists(f"{s}/{rel}")]
    if not found: return None
    if any(v != found[0][1] for _, v in found[1:]): raise SystemExit(f"{rel} differs between sources {[nm(s) for s, _ in found]}")
    return found[0][1]


def check_selection_used(srcs, S):
    """Every <src>/selection_used.json (a shard's copy of the selection its final-selected jobs used) must have the digest
    of the main selection S (runs/selection.json of the main source); otherwise the merge is refused."""
    used = [s for s in srcs if os.path.exists(f"{s}/selection_used.json")]
    if used and S is None:
        raise SystemExit(f"merge refused: {[nm(s) for s in used]} have selection_used.json (shard results), but no source has "
                         f"runs/selection.json: the main machine's results are missing; give its zip too")
    for s in used:
        try: U = json.load(open(f"{s}/selection_used.json")).get("selected")
        except Exception as e: raise SystemExit(f"merge refused: {nm(s)}/selection_used.json is unreadable ({type(e).__name__})")
        if isinstance(U, dict) and U and all(S["selected"].get(f) == v for f, v in U.items()):     # equal, or a consistent
            lack = sorted(set(S["selected"]) - set(U))                                          # partial selection
            if lack: print(f"merge: {nm(s)} ran with a partial selection (same specs; families not selected there: {lack})")
            continue
        if not isinstance(U, dict) or suite.selection_digest(U) != suite.selection_digest(S["selected"]):
            U = U if isinstance(U, dict) else {}
            diff = {f: (U.get(f), S["selected"].get(f)) for f in sorted(set(U) | set(S["selected"])) if U.get(f) != S["selected"].get(f)}
            raise SystemExit(f"merge refused: {nm(s)}/selection_used.json is not the main machine's selection (digest "
                             f"{suite.selection_digest(U)[:12]} != {suite.selection_digest(S['selected'])[:12]}); families that differ "
                             f"(shard, main): {diff}. The final-selected runs of that shard were made with another selection: rerun "
                             f"them with the main selection, or merge without that source")
    return used


def expected_ckpts(folder, sub, H):
    """{(arch, source): 12-character checkpoint hash} for the summary of <folder> (runs or runs_iabn): the pin H[role]
    (CKPTS.json, else suite.PINNED); a checkpoint role without any pin must have one hash in all its runs (reported)."""
    seen = {}
    for j in glob.glob(f"{folder}/*.json"):
        try: man = json.load(open(j))
        except Exception: continue
        if isinstance(man, dict) and "stream" in man: seen.setdefault((man.get("arch", "resnet50"), man.get("source", "resisc45")), set()).add(man.get("ckpt_hash"))
    role = {("resnet50", "resisc45"): "IABN"} if sub == "runs_iabn" else {suite.CKPTS[k][:2]: k for k in ("R50", "R18", "RECAL")}
    exp = {key: H[k] for key, k in role.items() if k in H}
    for key, hs in sorted(seen.items()):
        if key in exp: continue
        if len(hs) != 1: raise SystemExit(f"{sub}: runs of {key} with several checkpoints {sorted(map(str, hs))} and no pin in CKPTS.json")
        exp[key] = next(iter(hs)); print(f"  {sub}: no pin for {role.get(key, key)} in CKPTS.json: its runs share one checkpoint ({exp[key]}), accepted")
    return exp


HASH_FIELDS = ("sha1", "sha1_12")


def merge_ckpts(pins):
    """Merge the CKPTS.json records [(source, {key: record})]: union of the keys; a key present in several sources must have
    equal sha1 / sha1_12 where both records have the field (and sha1[:12] == sha1_12 across fields); path, pinned time and
    other fields are ignored. Returns {key: record of the first source} plus "_sources" per key."""
    out, origin = {}, {}
    for src, P in pins:
        for k, rec in P.items():
            if not isinstance(rec, dict) or not (rec.get("sha1") or rec.get("sha1_12")):
                raise SystemExit(f"CKPTS.json of {src}: entry {k} has no sha1 / sha1_12")
            if rec.get("sha1") and rec.get("sha1_12") and rec["sha1"][:12] != rec["sha1_12"]:
                raise SystemExit(f"CKPTS.json of {src}: {k} sha1 and sha1_12 disagree")
            if k not in out: out[k] = dict(rec); origin[k] = [src]; continue
            a = out[k]
            for f in HASH_FIELDS:
                if a.get(f) and rec.get(f) and a[f] != rec[f]:
                    raise SystemExit(f"CKPTS.json: {k} is pinned to {f} {a[f]} in {origin[k][0]} but {rec[f]} in {src}: different checkpoints")
            h1 = a.get("sha1_12") or a["sha1"][:12]; h2 = rec.get("sha1_12") or rec["sha1"][:12]
            if h1 != h2: raise SystemExit(f"CKPTS.json: {k} pinned to {h1} in {origin[k][0]} but {h2} in {src}")
            for f in HASH_FIELDS:                                 # fill a hash field the first record lacks
                if not a.get(f) and rec.get(f): a[f] = rec[f]
            origin[k].append(src)
    for k in out: out[k]["_sources"] = origin[k]
    return out


def copy_tree(srcs, rel, out, log, main=None, origin=None):
    """Merge RES/rel (a folder or a file) of every source into out, file by file: equal content or an error; a file of the
    main source (given first in srcs) wins over a differing copy of another source (logged). origin: {file: source}."""
    n = 0; origin = {} if origin is None else origin
    for s in srcs:
        p = f"{s}/{rel}"
        if not os.path.exists(p): continue
        files = [p] if os.path.isfile(p) else [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs]
        for f in files:
            relf = os.path.relpath(f, s); q = os.path.join(out, relf)
            if os.path.exists(q):
                if sha1(q) == sha1(f): continue
                if main is not None and origin.get(q) == main:
                    log.append(f"{relf}: the copy in {nm(s)} differs from the main source's ({nm(main)}); kept the main source's"); continue
                raise SystemExit(f"{relf}: different content in {nm(s)} and in an earlier source; resolve by hand")
            os.makedirs(os.path.dirname(q), exist_ok=True); shutil.copy2(f, q); origin[q] = s; n += 1
    if n: log.append(f"{rel}: {n} files")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("srcs", nargs="+")
    ap.add_argument("--expected-env", default=None); ap.add_argument("--cache", default=None)
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and os.listdir(a.out): raise SystemExit(f"{a.out} exists and is not empty")
    temps = []
    try:
        srcs = [src_dir(s, temps) for s in a.srcs]; os.makedirs(a.out, exist_ok=True)
        NAMES.clear(); NAMES.update(dict(zip(srcs, a.srcs)))
        env = json.loads(a.expected_env) if a.expected_env else None
        pins = [(nm(s), json.load(open(f"{s}/CKPTS.json"))) for s in srcs if os.path.exists(f"{s}/CKPTS.json")]
        P = merge_ckpts(pins) if pins else None
        if P: json.dump(P, open(f"{a.out}/CKPTS.json", "w"), indent=1)
        H = dict(suite.PINNED)                                    # pins: CKPTS.json, else suite.PINNED (paper checkpoints R50 / R18)
        H.update({k: v.get("sha1_12") or v["sha1"][:12] for k, v in (P or {}).items()})
        # the main source: the one with runs/selection.json (several: they must agree; the first one is "main")
        S = agree(srcs, "runs/selection.json"); main = next((s for s in srcs if os.path.exists(f"{s}/runs/selection.json")), None)
        used = check_selection_used(srcs, S)
        if S:
            print(f"selection: from {nm(main)} (digest {suite.selection_digest(S['selected'])[:12]}); selection_used.json of "
                  f"{[nm(s) for s in used]} agree" if used else f"selection: from {nm(main)}")
        prefer = {}                                               # validation runs referenced by the selection: (job) -> log SHA-1
        for k, u in ((S or {}).get("runs") or {}).items():
            st, m, sd = k.split("|"); prefer[st, m, int(sd), "resnet50", "resisc45"] = u.get("log_sha1")
        for sub in ("runs", "runs_iabn"):
            if not any(os.path.isdir(f"{s}/{sub}") for s in srcs): continue
            n, log = merge_runs(sub, srcs, a.out, a.cache, prefer if sub == "runs" else None)
            print(f"{sub}: {n} runs merged"); [print(" ", l) for l in log[:200]]
            if len(log) > 200: print(f"  ... {len(log) - 200} more lines")
            # selection.json: the main source's file, byte for byte (re-serializing would change its bytes, e.g. CRLF on Windows)
            if sub == "runs" and S: shutil.copyfile(f"{main}/runs/selection.json", f"{a.out}/runs/selection.json")
            RUN.summarize(f"{a.out}/{sub}", RUN.PlanBook([f"{a.out}/{sub}/_poolmeta"]), expected_ckpts(f"{a.out}/{sub}", sub, H), expected_env=env)
        if S:
            Sv = suite.load_selection(f"{a.out}/runs", expected_ckpt=H.get("R50"), partial=True)      # verified against the merged runs
            if not suite.is_complete(Sv["selected"]): print(f"selection is PARTIAL: pending families {Sv.get('pending_families')} (tables: --allow-incomplete only)")
        log, origin = [], {}
        for rel in EXTRA_DIRS + EXTRA_FILES: copy_tree(([main] if main else []) + [s for s in srcs if s != main], rel, a.out, log, main, origin)
        for l in log: print(" ", l)
        print("merged into", a.out)
    finally:
        for d in temps: shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
