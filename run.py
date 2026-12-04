"""Run test-time adaptation methods on RS-LTTA streams.

Examples
  python run.py                                         # LAC on all 12 test streams, seeds 0 1 2
  python run.py --streams X3 X4 --methods lac source bn --seeds 0
  python run.py --streams V1L V3 V4 V5 RV               # validation streams
  python run.py --methods "lac:out_p=state" "lac:state_p=uniform,out_p=uniform" "lac:prior=0"   # ablations

Method spec: name[:key=value,...]. Names: see _FAMILY (lac, source, source_ref (source with LAC's reference statistics),
bn, unitta (BDN + COFA), unitta_bdn, tribe, caster, ...); an unknown name is an error.
Keys of lac are the arguments of lac.method.LAC (state_p, out_p, w, amax, amax_out, alpha, em_iters, prior, n0, eta_lo).
Specs are canonicalised (canonical_spec): keys sorted, numbers normalised ("amax=4.0" -> "amax=4", "lr=1e-4" ->
"lr=0.0001", booleans 0 / 1); duplicate keys, malformed items and options of option-less methods are rejected. Defaults
are not dropped ("lac:w=1" is a different spec from "lac"). File names, manifests and logs use the canonical spec.

Every run writes <out>/<stream>__<spec>__seed<k>.csv (per-batch log) and a .json manifest (checkpoint hash, code hash,
stream definition, method spec, status, precision, environment). A finished run is reused only if its manifest matches;
--force reruns it.

Precision: every method runs with float16 autocast on CUDA ("amp"). If a finished run has any non-finite output (a NaN
anywhere in a score row, a +inf, or a row that is entirely -inf; a -inf log-probability alone is legitimate), the whole
run is repeated from scratch (same method, stream and seed) with autocast and gradient scaling disabled
(lac.precision.fp32()) and the float32 run is kept: manifest precision "fp32-fallback", nonfinite_amp = number of
non-finite outputs of the AMP attempt. If the float32 run is non-finite too it is kept with status "nonfinite" (never
"ok"); tables must mark or exclude it.

Reference check (producer of the source / source-with-reference-statistics numbers and the BN-statistics agreement):
  python run.py --refcheck --role R50 --ckpt CKPT --out RES [--cache C] [--workers N]
writes RES/refcheck/<arch>-<role>.json (see refcheck()); roles R50, R18, IABN (NOTE's IABN-trained checkpoint, rebuilt
with the official convert_iabn), RECAL (the pinned BN-recalibrated checkpoint file).

Code hashes (round 2): source files are hashed with CRLF normalised to LF, so Windows and Linux checkouts give the same
hash; a family's file list includes the files its module imports from lac/ (roid_rotta.py imports strong_aug from
baselines.py).
"""
import argparse
import collections
import copy
import gc
import glob
import hashlib
import inspect
import json
import os
import platform
import random
import time

import numpy as np
import pandas as pd
import torch

from lac import data as D
from lac import precision
from lac.corruptions import corrupt
from lac.method import LAC, BNAdapt, Source, SourceRef, class_stats
from lac import baselines as BL
from lac.metrics import stream_metrics
from lac.corruptions import corrupt_images
from lac.streams import STREAMS, TEST_STREAMS, batches, batches_with_seeds, n_batches, plan as stream_plan, stream_def

HERE = os.path.dirname(os.path.abspath(__file__))
# Types of method options (any other key is a float). Each key is an argument of the method's constructor.
INT_KEYS = {"em_iters", "n0", "min_samples", "min_classes",          # LAC, EMA-BN, CASTER
            "knn", "max_steps",                                      # LAME
            "K",                                                     # UnMix-TNS
            "max_domains",                                           # UniTTA
            "memory",                                                # NOTE
            "memory_size", "update_frequency",                       # RoTTA
            "buf_per_domain", "max_k", "batch_size"}                 # ReservoirTTA
BOOL_KEYS = {"prior", "cofa", "gate", "filt", "prune"}
STR_KEYS = {"state_p", "out_p", "oracle", "layer", "affinity", "opt"}
NO_OPTIONS = {"source", "source_ref", "bn", "membn", "bbn", "bbn_v5"}   # methods that take no options
CSTATS_METHODS = {"lac", "source_ref", "lac_oracle", "lac_log"}         # methods that use the class-conditional moments


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def file_hash(path, n=12):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()[:n]


RUNNER_VERSION = 5   # 4: fail-closed manifests (plan / pool / log hashes), per-image corruption streams (audit 2026-11-30)
#                      5: float32 fallback for non-finite runs; status, precision, environment and class-moment hash in the
#                         manifest; canonical specs; no reuse of runs of earlier runners (audit round 2, 2026-12-01)

# Method families and the files that determine what a run of the family computes. Every method name of make_method
# must be listed in _FAMILY (family() raises otherwise; tests/test_runner_registry.py checks this).
_FAMILY_FILES = {"base": [], "baselines": ["baselines.py"], "note": ["note_official.py"], "diag": ["diagnostics.py"],
                 "diag_log": ["diagnostics.py", "diag_log.py"], "extra": ["extra_baselines.py"], "bbn_v5": ["baselines.py", "bbn_v5.py"],
                 "lame": ["lame.py"], "roid": ["roid_rotta.py", "baselines.py"]}
# Cross-imports inside lac/ (round 2): bbn_v5 -> baselines (listed), roid_rotta -> baselines (listed) and data (base),
# diagnostics / diag_log -> method (base), extra_baselines / lame / baselines -> precision (base).
_FAMILY = {**{m: "base" for m in ("lac", "source", "source_ref", "bn")},
           **{m: "baselines" for m in ("unitta", "unitta_bdn", "tribe", "caster", "membn", "alpha_bn")}, "note": "note",
           "lac_oracle": "diag", "ema_bn": "diag", "lac_log": "diag_log", **{m: "extra" for m in ("tent", "eata", "sar", "unmix", "bbn")},
           "bbn_v5": "bbn_v5", "lame": "lame", **{m: "roid" for m in ("roid", "rotta", "reservoirtta")}}
_BL_FAMILIES = ("unitta", "unitta_bdn", "tribe", "caster", "membn", "alpha_bn", "note")
# Code hashes of earlier releases whose finished runs may be reused. Empty: the round-2 audit reruns every experiment
# from scratch (no legacy reuse); validate_run also requires runner_version == RUNNER_VERSION.
COMPAT_HASHES = {f: () for f in _FAMILY_FILES}
IDENTITY = ("stream", "stream_def", "method", "seed", "arch", "ckpt_hash", "source")
# Manifest fields that every finished run of the current runner has (validate_run fails closed without them).
REQUIRED_FIELDS = ("runner_version", "log_sha1", "plan_sha1", "pool_sha1", "n_batches", "n_samples", "status", "precision",
                   "nonfinite", "nonfinite_amp", "device_type", "torch")
PRECISIONS = ("amp", "fp32-fallback")
FINISHED = ("ok", "nonfinite")   # statuses of a complete, verified run (not rerun); only "ok" is a valid result


def family(spec):
    name = spec.partition(":")[0]
    if name not in _FAMILY: raise ValueError(f"unknown method {name!r} (register it in run._FAMILY)")
    return _FAMILY[name]


def source_bytes(path):
    """Content of a source file with CRLF normalised to LF: Windows and Linux checkouts give the same code hashes."""
    with open(path, "rb") as f: return f.read().replace(b"\r\n", b"\n")


def code_hash(spec="lac"):
    """Hash of the code that determines a run: the benchmark and LAC files, plus the files of the method family, plus
    RUNNER_VERSION (line endings normalised, source_bytes). Edits elsewhere (summaries, analysis, notebooks, the driver)
    do not invalidate finished runs."""
    files = ["method.py", "precision.py", "streams.py", "corruptions.py", "data.py"] + _FAMILY_FILES[family(spec)]
    h = hashlib.sha1(str(RUNNER_VERSION).encode())
    for f in files: h.update(source_bytes(f"{HERE}/lac/{f}"))
    return h.hexdigest()[:12]


def _identity(m): return {k: (m.get(k, "resisc45") if k == "source" else m.get(k)) for k in IDENTITY}


def _same_run(old, new):
    """Same logical job (identity fields) and code that computes the same thing (current or a compatible earlier hash)."""
    if _identity(old) != _identity(new): return False
    return old.get("code_hash") == new["code_hash"] or old.get("code_hash") in COMPAT_HASHES[family(new["method"])]


# --------------------------------------------------------------------------------------------------------- method specs
def _parse_value(k, v):
    if k in INT_KEYS: return int(v)
    if k in BOOL_KEYS:
        if v not in ("0", "1"): raise ValueError(f"boolean option {k} must be 0 or 1, got {v!r}")
        return v == "1"
    if k in STR_KEYS:
        if not v.replace("_", "").replace(".", "").replace("-", "").isalnum(): raise ValueError(f"invalid value {v!r} for {k}")
        return v
    f = float(v)
    if not np.isfinite(f): raise ValueError(f"non-finite value {v!r} for {k}")
    return f


def parse_spec(spec):
    """(name, options) of a method spec name[:key=value,...]. Raises ValueError on an unknown method, a malformed item, a
    duplicate key, an option of an option-less method (NO_OPTIONS) or a value of the wrong type."""
    name, sep, args = spec.partition(":"); kw = {}
    family(name)                                                   # unknown method names raise
    if sep and not args: raise ValueError(f"empty option list in {spec!r}")
    for item in (args.split(",") if sep else []):
        k, eq, v = item.partition("=")
        if not k or not eq or not v or "=" in v or k != k.strip() or v != v.strip(): raise ValueError(f"malformed option {item!r} in {spec!r}")
        if k in kw: raise ValueError(f"duplicate option {k!r} in {spec!r}")
        kw[k] = _parse_value(k, v)
    if kw and name in NO_OPTIONS: raise ValueError(f"method {name} takes no options: {spec!r}")
    return name, kw


def _fmt_value(v):
    if isinstance(v, bool): return "1" if v else "0"
    if isinstance(v, int): return str(v)
    if isinstance(v, float): return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)
    return v


def canonical_spec(spec):
    """Canonical form of a method spec: keys sorted, values normalised (floats as the shortest round-trip repr, integral
    floats without ".0", booleans 0 / 1). Defaults are kept, not dropped. Idempotent; raises like parse_spec."""
    name, kw = parse_spec(spec)
    return name + (":" + ",".join(f"{k}={_fmt_value(kw[k])}" for k in sorted(kw)) if kw else "")


def make_method(spec, src, cstats, ctx=None, batch_size=None):
    """Build the method of a spec. batch_size: the stream's NOMINAL batch size (Stream.batch_size); ROID divides its loss
    by it (as the official code), ReservoirTTA also initializes its reservoir in the constructor when it is given (a
    "batch_size=" option of the spec takes precedence). Without it, ROID / ReservoirTTA take the size of the first batch."""
    name, kw = parse_spec(spec)                                 # raises for unknown names and invalid options
    if name == "lac": return LAC(src, *cstats, **kw)
    if name == "source_ref": return SourceRef(src, *cstats)
    if name == "source": return Source(src)
    if name == "bn": return BNAdapt(src)
    K = src[1].fc.out_features
    if name == "unitta": return BL.UniTTA(src, K, **kw)                      # BDN + COFA
    if name == "unitta_bdn": return BL.UniTTA(src, K, cofa=False, **kw)
    if name == "tribe": return BL.TRIBE(src, K, **kw)
    if name == "caster": return BL.CASTER(src, ctx.caster_stats(), **kw)
    if name == "membn": return BL.MemBN(src)
    if name == "lac_oracle":
        from lac.diagnostics import OracleLAC
        return OracleLAC(src, *cstats, **kw)
    if name == "lac_log":
        from lac.diag_log import LoggedLAC
        return LoggedLAC(src, *cstats, **kw)
    if name == "ema_bn":
        from lac.diagnostics import EMABN
        return EMABN(src, **kw)
    if name == "note":
        from lac.note_official import NOTE
        return NOTE(src, src[1].fc.out_features, **kw)
    if name == "alpha_bn": return BL.AlphaBN(src, **kw)
    if name == "lame":                                      # LAME (lac/lame.py), affinity rbf by default
        from lac.lame import LAME
        return LAME(src, **kw)
    if name == "bbn_v5":                                    # audit variant: official V5 update rule and order
        from lac.bbn_v5 import BalancedBNV5
        return BalancedBNV5(src, K)
    if name in ("tent", "eata", "sar", "unmix", "bbn"):   # baselines ported from the research code (lac/extra_baselines.py)
        from lac import extra_baselines as XB
        if name == "tent": return XB.Tent(src, **kw)
        if name == "sar": return XB.SAR(src, K, **kw)
        if name == "unmix": return XB.UnMixTNS(src, **kw)
        if name == "bbn": return XB.BalancedBN(src, K)
        fishers = XB.compute_fisher(src, D.loader(ctx.train, D.tf_eval(), 64, True, ctx.workers, ctx.dev), 2000, ctx.dev)
        return XB.EATA(src, K, fishers, **kw)
    if name in ("roid", "rotta", "reservoirtta"):           # lac/roid_rotta.py
        from lac import roid_rotta as RR
        if name == "rotta": return RR.RoTTA(src, K, **kw)
        if batch_size is not None: kw.setdefault("batch_size", int(batch_size))
        if name == "roid": return RR.ROID(src, K, **kw)
        return RR.ReservoirTTA(src, K, make_loader=lambda bs: D.loader(ctx.train, D.tf_eval(), bs, True, ctx.workers, ctx.dev), **kw)
    raise ValueError(f"make_method: no constructor for {spec!r}")


@torch.no_grad()
def recalibrate_bn(model, loader, device):
    """Re-estimate every BN running mean / variance as the exact average over the given images (train-mode batch
    statistics, cumulative average, float32, no augmentation, no weight change)."""
    import torch.nn as nn
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for b in bns: b.reset_running_stats(); b.momentum = None
    model.train(); n = 0
    for x, _ in loader: model(x.to(device)); n += len(x)
    for b in bns: b.momentum = 0.1
    model.eval(); print(f"BN statistics recalibrated on {n} clean training images", flush=True)


# ------------------------------------------------------------------------------------------- cache keys and environment
def _code_sha1(files=(), extra=""):
    """Hash of the code that computes a cached quantity (files under lac/, plus extra source text)."""
    h = hashlib.sha1(extra.replace("\r\n", "\n").encode())
    for f in files: h.update(source_bytes(f"{HERE}/lac/{f}"))
    return h.hexdigest()[:12]


def cstats_code_hash(): return _code_sha1(("method.py", "precision.py", "data.py"))          # class_stats, loader, transform
def caster_code_hash(): return _code_sha1(("baselines.py", "precision.py", "data.py"))       # BL.caster_stats
def recal_code_hash(): return _code_sha1(("data.py",), inspect.getsource(recalibrate_bn))     # recalibrate_bn, loader


def tensors_sha1(*groups):
    """SHA-1 of lists of tensors (shapes and float32 values), e.g. the class moments (E1, E2)."""
    h = hashlib.sha1()
    for g in groups:
        for t in g:
            t = t.detach().to("cpu", torch.float32).contiguous(); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def cstats_sha1_of(ctx):
    h = getattr(ctx, "cstats_sha1", None)
    return h if h is not None else tensors_sha1(*ctx.cstats)


def env_info(dev):
    """Software / hardware that determines the numbers of a run (corruption RNG differs between CPU and CUDA)."""
    import torchvision
    dev = torch.device(dev)
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else (platform.processor() or platform.machine() or "cpu")
    return dict(torch=torch.__version__, torchvision=torchvision.__version__, device_type=dev.type, device_name=name,
                gpu=name if dev.type == "cuda" else "cpu")


class Context:
    """Data, source checkpoint and class statistics shared by all runs of one process."""
    def __init__(self, cache="cache", ckpt=None, workers=4, device=None, arch="resnet50", source="resisc45", per_class=100):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); torch.backends.cudnn.benchmark = True
        self.cache, self.workers, self.per_class = cache, workers, per_class; os.makedirs(cache, exist_ok=True)
        # source "recal": the RESISC45 checkpoint `ckpt` with its BN running statistics re-estimated on clean training images
        self.source = source; self.dataset = "resisc45" if source in ("resisc45", "recal") else source
        if self.dataset == "resisc45": self.train, self.val, self.test, self.names = D.load_resisc45()
        else: (self.train, self.val, self.names), self.test = D.load_pnet_source(), None     # PatternNet as the source
        K = len(self.names)
        self.arch = arch; self.ckpt = ckpt or f"{cache}/source_{arch}_{source}_224.pt"
        src = D.build_model(K, arch, pretrained=False).to(self.dev)
        if source == "recal": self.ckpt = self._recal(src, ckpt)
        if os.path.exists(self.ckpt): src.load_state_dict(torch.load(self.ckpt, map_location=self.dev))
        else:
            print("training the source model", flush=True); set_seed(0)
            src = D.train_source(self.train, self.val, K, self.dev, arch=arch, num_workers=workers); _save(src.state_dict(), self.ckpt)
            print(f"source {arch} on {source}: validation accuracy {D.evaluate(src, self.val, self.dev, workers):.4f}", flush=True)
        self.src = src.eval().requires_grad_(False); self.ckpt_hash = file_hash(self.ckpt)
        # class moments: keyed by the checkpoint content, the code that computes them and per_class
        cs_path = f"{cache}/cstats_{self.ckpt_hash}_{cstats_code_hash()}_pc{per_class}.pt"
        if not os.path.exists(cs_path):
            E1, E2 = class_stats(self.src, D.loader(self.train, D.tf_eval(), 128, False, workers, self.dev), K, self.dev, per_class)
            _save(dict(E1=[e.cpu() for e in E1], E2=[e.cpu() for e in E2]), cs_path)
        cs = torch.load(cs_path, map_location="cpu"); self.cstats_sha1 = tensors_sha1(cs["E1"], cs["E2"])
        self.cstats = ([e.to(self.dev) for e in cs["E1"]], [e.to(self.dev) for e in cs["E2"]])

    def _recal(self, src, ckpt):
        """Path of the recalibrated checkpoint, rebuilt unless its provenance record (<file>.meta.json: SHA-1 of the base
        checkpoint, hash of the recalibration code, SHA-1 of the recalibrated file, the latter recomputed here) matches."""
        recal = f"{self.cache}/source_{self.arch}_recal_224.pt"; mp = recal + ".meta.json"
        base_sha = sha1_file(ckpt) if ckpt and os.path.exists(ckpt) else None
        try: meta = json.load(open(mp))
        except Exception: meta = None
        fresh = os.path.exists(recal) and isinstance(meta, dict) and meta.get("code") == recal_code_hash() \
            and (base_sha is None or meta.get("base_ckpt_sha1") == base_sha) and meta.get("recal_sha1") == sha1_file(recal)
        if not fresh:
            assert base_sha is not None, "source recal needs --ckpt (the checkpoint to recalibrate): cached recal missing or stale"
            src.load_state_dict(torch.load(ckpt, map_location=self.dev))
            recalibrate_bn(src, D.loader(self.train, D.tf_eval(), 128, False, self.workers, self.dev), self.dev); _save(src.state_dict(), recal)
            _write_json(dict(base_ckpt_sha1=base_sha, code=recal_code_hash(), recal_sha1=sha1_file(recal)), mp)
        return recal

    def caster_stats(self):
        if getattr(self, "_caster", None) is None:
            p = f"{self.cache}/caster_{self.ckpt_hash}_{caster_code_hash()}.pt"   # checkpoint content + code
            if not os.path.exists(p):
                st = BL.caster_stats(self.src, D.loader(self.train, D.tf_eval(), 128, False, self.workers, self.dev), len(self.names), self.dev)
                _save({k: v.cpu() for k, v in st.items()}, p)
            self._caster = {k: v.to(self.dev) for k, v in torch.load(p).items()}
        return self._caster

    def pool(self, stream):
        """Image pool of a stream: uint8 images and labels (CPU), dataset key per image (real-image streams). Pools are
        held once per process (module-level _POOLS, keyed by cache folder, dataset and pool key), so every Context of a
        process (R50, R18, IABN, RECAL) shares them. Also writes the pool metadata (labels, dataset keys, SHA-1 of the
        images) used to verify finished runs."""
        key = pool_cache_key(self.cache, self.dataset, stream)
        if key in _POOLS: return _POOLS[key]
        if stream.real:
            parts = [(k,) + tuple(D.cached_real_target(self.cache, k, self.names, source=self.dataset)) for k in stream.real]
            X = torch.cat([x for _, x, _ in parts]); Y = torch.cat([y for _, _, y in parts])
            dom = np.concatenate([[k] * len(y) for k, _, y in parts])
        else:
            X, Y = D.cached_resisc45_split(self.cache, stream.split, self.test if stream.split == "test" else self.val, num_workers=self.workers)
            dom = None
        _POOLS[key] = (X, Y, dom)   # kept on the CPU (GPU memory is needed by TRIBE); batches are moved per step
        mp = poolmeta_path(self.cache, self.dataset, stream)
        if not os.path.exists(mp):
            write_poolmeta(mp, Y.numpy(), dom, hashlib.sha1(X.contiguous().numpy().tobytes()).hexdigest())
        return _POOLS[key]

    def meta(self, stream):
        """(labels, dataset keys, pool_sha1) of a stream's pool, from the metadata file (built with the pool if missing)."""
        mp = poolmeta_path(self.cache, self.dataset, stream)
        if not os.path.exists(mp): self.pool(stream)
        return read_poolmeta(mp)


# ----------------------------------------------------------------------------------------- pool metadata and exact plans
_POOLS = {}   # image pools of this process: {(cache folder, dataset, pool key): (X, Y, dom)}, shared by all Contexts


def dataset_of(source): return "resisc45" if source in ("resisc45", "recal") else source


def pool_key(stream): return "+".join(stream.real) if stream.real else stream.split


def pool_cache_key(cache, dataset, stream): return (os.path.normcase(os.path.abspath(cache)), dataset, pool_key(stream))


def poolmeta_path(d, dataset, stream): return f"{d}/poolmeta__{dataset}__{pool_key(stream)}.npz"


def write_poolmeta(path, labels, dom, images_sha1):
    labels = np.asarray(labels, dtype=np.int64); dom = np.array([] if dom is None else dom, dtype=str)
    h = hashlib.sha1(labels.tobytes()); h.update("|".join(dom.tolist()).encode()); h.update(images_sha1.encode())
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, labels=labels, dom=dom, images_sha1=np.array(images_sha1), pool_sha1=np.array(h.hexdigest()))
    os.replace(tmp, path)


def read_poolmeta(path):
    z = np.load(path, allow_pickle=False)
    dom = z["dom"]; return z["labels"], (dom if len(dom) else None), str(z["pool_sha1"])


class PlanBook:
    """Exact batch plans (stream_plan) of the streams, computed from pool metadata files found in `dirs`."""
    def __init__(self, dirs):
        self.dirs = [d for d in dirs if d]; self._plans = {}

    def meta(self, dataset, stream):
        for d in self.dirs:
            p = poolmeta_path(d, dataset, stream)
            if os.path.exists(p): return read_poolmeta(p)
        return None

    def plan(self, dataset, sname, seed):
        k = (dataset, sname, seed)
        if k not in self._plans:
            m = self.meta(dataset, STREAMS[sname])
            if m is None: self._plans[k] = None
            else:
                labels, dom, psha = m; self._plans[k] = dict(stream_plan(STREAMS[sname], labels, seed, dom, sid=sname), pool_sha1=psha)
        return self._plans[k]


def export_poolmeta(src_dirs, dst):
    """Copy every pool metadata file into the runs folder, so the runs can be verified anywhere."""
    import shutil
    os.makedirs(dst, exist_ok=True)
    for d in src_dirs:
        for p in glob.glob(f"{d}/poolmeta__*.npz"):
            q = f"{dst}/{os.path.basename(p)}"
            if not os.path.exists(q): shutil.copy(p, q)
            elif read_poolmeta(p)[2] != read_poolmeta(q)[2]:
                raise RuntimeError(f"pool metadata differs between {p} and {q}: the image pools are not the same")


# ------------------------------------------------------------------------------------------------------ reference check
# Roles of the checkpoints of the paper: (architecture, normalization layers). IABN: NOTE's IABN-trained ResNet-50, saved in
# the plain-BN layout (train_iabn.py) and rebuilt here with the official convert_iabn; RECAL: the pinned BN-recalibrated
# checkpoint file (scripts/build_recal.py), evaluated as a plain ResNet-50.
REFCHECK_ROLES = {"R50": ("resnet50", "bn"), "R18": ("resnet18", "bn"), "IABN": ("resnet50", "iabn"), "RECAL": ("resnet50", "bn")}
REFCHECK_DEFINITION = (
    "For every normalization layer l (BatchNorm2d; for IABN the BatchNorm2d inside each InstanceAwareBatchNorm2d) and "
    "channel c: r = running_var(checkpoint) / var_s, where var_s = mean_k E2[k] - (mean_k E1[k])^2 (clamped at 1e-5, as "
    "lac.method.LACBN) is the variance of the layer input under balanced classes, from the class moments E1[k] = E[h | k], "
    "E2[k] = E[h^2 | k] of the first per_class training images of each class (lac.method.class_stats, the moments LAC uses). "
    "median_sym_ratio = median over all channels of all layers of max(r, 1/r) (1 = perfect agreement, 2 = a factor 2 "
    "apart); median_ratio = median of r; quantiles likewise. mean_shift = |mean_k E1[k] - running_mean| / "
    "sqrt(running_var + eps). source = the checkpoint with its running statistics; source_ref = the same network with "
    "every running mean / variance replaced by the balanced reference statistics (mean_k E1[k], var_s), i.e. "
    "Source with LAC's reference statistics. Accuracies on the full RESISC45 test split (clean, autocast off).")


def norm_layers(model, kind="bn"):
    """Normalization layers whose statistics the reference check compares: BatchNorm2d ("bn") or the official
    InstanceAwareBatchNorm2d ("iabn"), in module order."""
    if kind == "iabn":
        return [m for m in model.modules() if type(m).__name__ == "InstanceAwareBatchNorm2d"]
    return [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def _running_bn(layer): return layer._bn if hasattr(layer, "_bn") else layer      # the BN holding the running statistics


def with_reference_stats(model, kind, E1, E2):
    """Copy of `model` (eval mode) whose running means / variances are the balanced reference statistics of the class
    moments (mean_k E1[k] and var_s as lac.method.LACBN); for "bn" this computes what SourceRef computes."""
    m = copy.deepcopy(model).eval()
    for layer, e1, e2 in zip(norm_layers(m, kind), E1, E2):
        bn = _running_bn(layer); mu = e1.mean(0); var = (e2.mean(0) - mu ** 2).clamp_min(1e-5)
        bn.running_mean.copy_(mu.to(bn.running_mean)); bn.running_var.copy_(var.to(bn.running_var))
    return m


def bn_agreement(model, kind, E1, E2):
    """(summary dict, per-layer DataFrame) of the agreement between the checkpoint's running statistics and the balanced
    reference statistics (REFCHECK_DEFINITION)."""
    layers = norm_layers(model, kind)
    if len(layers) != len(E1): raise RuntimeError(f"{len(layers)} normalization layers but class moments of {len(E1)}")
    rs, shifts, rows = [], [], []
    for i, (layer, e1, e2) in enumerate(zip(layers, E1, E2)):
        bn = _running_bn(layer); rv = bn.running_var.detach().double().cpu(); rm = bn.running_mean.detach().double().cpu()
        e1, e2 = e1.double().cpu(), e2.double().cpu(); mu = e1.mean(0); var = (e2.mean(0) - mu ** 2).clamp_min(1e-5)
        r = rv / var; sym = torch.maximum(r, 1 / r); sh = (mu - rm).abs() / (rv + bn.eps).sqrt()
        rs.append(r); shifts.append(sh)
        rows.append(dict(layer=i, channels=len(r), median_ratio=float(r.median()), median_sym_ratio=float(sym.median()),
                         max_sym_ratio=float(sym.max()), median_mean_shift=float(sh.median())))
    r = torch.cat(rs); sym = torch.maximum(r, 1 / r); sh = torch.cat(shifts)
    q = lambda t, a: float(torch.quantile(t, a))
    summ = dict(n_layers=len(layers), n_channels=int(len(r)), median_sym_ratio=float(sym.median()), median_ratio=float(r.median()),
                p10_ratio=q(r, 0.1), p90_ratio=q(r, 0.9), p90_sym_ratio=q(sym, 0.9), max_sym_ratio=float(sym.max()),
                frac_sym_ratio_gt2=float((sym > 2).double().mean()), median_mean_shift=float(sh.median()), p90_mean_shift=q(sh, 0.9))
    return summ, pd.DataFrame(rows)


@torch.no_grad()
def clean_accuracy(model, X, Y, dev, bs=100):
    """Accuracy on uint8 images X (autocast off)."""
    model.eval(); c = 0
    with precision.fp32():
        for i in range(0, len(Y), bs):
            x = X[i:i + bs].to(dev).float() / 255; c += (model(x).argmax(1).cpu() == Y[i:i + bs]).sum().item()
    return c / len(Y)


def refcheck_code_hash():
    return _code_sha1(("method.py", "precision.py", "data.py"),
                      "".join(inspect.getsource(f) for f in (norm_layers, with_reference_stats, bn_agreement, clean_accuracy, refcheck)))


def refcheck(ckpt, role, out, cache="cache", workers=4, device=None, per_class=100, unitta_dir=None):
    """Reference check of one checkpoint, written to <out>/refcheck/<arch>-<role>.json (+ _layers.csv): checkpoint SHA-1,
    clean accuracy of source and source_ref on the FULL RESISC45 test split (6,300 images) and the BN-statistics agreement
    (REFCHECK_DEFINITION). role: R50, R18, IABN (rebuilt with the official convert_iabn from the UniTTA checkout) or
    RECAL (the recalibrated checkpoint file itself). Returns the record."""
    if role not in REFCHECK_ROLES: raise ValueError(f"unknown role {role!r} (one of {sorted(REFCHECK_ROLES)})")
    if not os.path.exists(ckpt): raise FileNotFoundError(f"checkpoint {ckpt} not found (refcheck never trains one)")
    arch, kind = REFCHECK_ROLES[role]
    ctx = Context(cache, ckpt, workers, device=device, arch=arch, per_class=per_class)   # plain-BN layout loads for every role
    model, E1, E2 = ctx.src, ctx.cstats[0], ctx.cstats[1]
    if kind == "iabn":
        import sys
        from lac.note_official import UNITTA
        if (unitta_dir or UNITTA) not in sys.path: sys.path.insert(0, unitta_dir or UNITTA)
        from core.utils.iabn import convert_iabn          # official IABN (UniTTA checkout, cifar/install_unitta.py)
        model = convert_iabn(copy.deepcopy(ctx.src)).to(ctx.dev).eval().requires_grad_(False)
        with precision.fp32():      # float32: the IABN moments overflow under float16 autocast (class_stats runs the model with _amp)
            E1, E2 = class_stats(model, D.loader(ctx.train, D.tf_eval(), 128, False, workers, ctx.dev), len(ctx.names), ctx.dev,
                                 per_class, modules=norm_layers(model, "iabn"))
    # "bn" roles: ctx.cstats, the moments LAC itself uses (computed by Context under the runner's precision); checked below
    bad = [i for i, (e1, e2) in enumerate(zip(E1, E2)) if not (bool(torch.isfinite(e1).all()) and bool(torch.isfinite(e2).all()))]
    if bad: raise RuntimeError(f"refcheck {arch}-{role}: non-finite class moments in normalization layers {bad[:10]} ({len(bad)} of {len(E1)})")
    X, Y, _ = ctx.pool(STREAMS["S1"])                       # the full RESISC45 test split
    if len(Y) != 6300: raise RuntimeError(f"RESISC45 test pool has {len(Y)} images, expected 6300")
    with precision.fp32():                                  # every statistic of the record in float32 / float64 (autocast off)
        summ, layers = bn_agreement(model, kind, E1, E2)
        acc = dict(source=clean_accuracy(model, X, Y, ctx.dev), source_ref=clean_accuracy(with_reference_stats(model, kind, E1, E2), X, Y, ctx.dev))
    bad = [k for k, v in {**summ, **{"acc_" + k: v for k, v in acc.items()}}.items() if not np.isfinite(v)]
    if bad: raise RuntimeError(f"refcheck {arch}-{role}: non-finite statistics {bad}; nothing written")
    rec = dict(role=role, arch=arch, norm=kind, ckpt=os.path.abspath(ckpt), ckpt_sha1=sha1_file(ckpt), ckpt_hash=ctx.ckpt_hash,
               n_test=int(len(Y)), test_pool_sha1=ctx.meta(STREAMS["S1"])[2], acc_source=acc["source"], acc_source_ref=acc["source_ref"],
               err_source=100 * (1 - acc["source"]), err_source_ref=100 * (1 - acc["source_ref"]), bn_stats=summ,
               definition=REFCHECK_DEFINITION, per_class=per_class, cstats_sha1=tensors_sha1(E1, E2), precision="fp32",
               code_hash=refcheck_code_hash(), **env_info(ctx.dev), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(f"{out}/refcheck", exist_ok=True); base = f"{out}/refcheck/{arch}-{role}"
    _write_csv(layers, base + "_layers.csv"); _write_json(rec, base + ".json")
    print(f"[refcheck] {arch}-{role} ({ctx.ckpt_hash}): clean test accuracy source={acc['source']:.4f} source_ref={acc['source_ref']:.4f} "
          f"on {len(Y)} images; running_var / var_s: median {summ['median_ratio']:.3f}, median max(r, 1/r) {summ['median_sym_ratio']:.3f} "
          f"-> {base}.json", flush=True)
    return rec


@torch.no_grad()
def reference_check(ctx, n_images=None):
    """Reference check of a Context's (plain-BN) checkpoint, kept for callers of the earlier API: clean accuracy of Source
    and SourceRef on the full RESISC45 test split (n_images: first n only, tests) and the per-layer agreement; returns
    (acc, per-layer DataFrame) and writes <cache>/reference_check_<arch>_<ckpt hash>.csv. The producer of the paper's
    numbers is refcheck() (python run.py --refcheck)."""
    E1, E2 = ctx.cstats; summ, R = bn_agreement(ctx.src, "bn", E1, E2)
    if ctx.dataset != "resisc45":
        print(f"[reference check] {ctx.arch} on {ctx.source}: median max(r, 1/r) {summ['median_sym_ratio']:.3f}", flush=True); return {}, R
    X, Y, _ = ctx.pool(STREAMS["S1"])
    if n_images is not None: X, Y = X[:n_images], Y[:n_images]
    acc = dict(source=clean_accuracy(ctx.src, X, Y, ctx.dev), source_ref=clean_accuracy(with_reference_stats(ctx.src, "bn", E1, E2), X, Y, ctx.dev))
    print(f"[reference check] {ctx.arch}/{ctx.source}: clean test accuracy source={acc['source']:.4f} source_ref={acc['source_ref']:.4f} "
          f"({len(Y)} images); running_var / var_s median {summ['median_ratio']:.3f}, median max(r, 1/r) {summ['median_sym_ratio']:.3f}", flush=True)
    R.to_csv(f"{ctx.cache}/reference_check_{ctx.arch}_{ctx.ckpt_hash}.csv", index=False)
    return acc, R


def _save(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"            # per-process temporary name: concurrent workers never share one
    torch.save(obj, tmp); os.replace(tmp, path)


def _write_json(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _write_csv(df, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False); os.replace(tmp, path)


def run_base(out, sname, spec, seed, arch="resnet50", source="resisc45"):
    """File name (without extension) of one run (from the canonical spec)."""
    spec = canonical_spec(spec)
    return f"{out}/{sname}__{spec.replace(':', '_').replace(',', '_')}__seed{seed}" + ("" if arch == "resnet50" else f"__{arch}") \
        + ("" if source == "resisc45" else f"__{source}")


def make_manifest(sname, spec, seed, arch, source, ckpt_hash, cstats_sha1=None):
    """Identity of a job (the fields compared to decide whether a finished run is this job) and the current code hash.
    cstats_sha1 (optional): the class moments the run must have used (checked by validate_run when given)."""
    spec = canonical_spec(spec)
    m = dict(stream=sname, stream_def=stream_def(STREAMS[sname]), method=spec, seed=seed, arch=arch, ckpt_hash=ckpt_hash, code_hash=code_hash(spec))
    if source != "resisc45": m["source"] = source
    if cstats_sha1 is not None: m["cstats_sha1"] = cstats_sha1
    return m


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


_REQ_COLS = ("stream", "method", "seed", "step", "round", "domain", "batch", "n", "correct", "nonfinite")


def check_log(d, man, plan):
    """Reasons why the per-batch log `d` is not a complete, valid log of the job `man` with the exact batch plan `plan`
    (None: not checked against a plan). Returns a list of reasons (empty: valid)."""
    why = [f"missing column {c}" for c in _REQ_COLS if c not in d.columns]
    if why: return why
    if not len(d): return ["empty log"]
    if (d.stream.astype(str) != str(man["stream"])).any() or (d.method.astype(str) != str(man["method"])).any() \
            or (d.seed.astype(int) != int(man["seed"])).any(): why.append("log rows belong to another job")
    if not np.array_equal(d.step.to_numpy(), np.arange(len(d))): why.append("steps not contiguous from 0")
    if (d.n < 1).any() or (d.correct < 0).any() or (d.correct > d.n).any(): why.append("invalid counts (correct outside [0, n])")
    if ((d.nonfinite < 0) | (d.nonfinite > d.n)).any(): why.append("invalid non-finite counts")
    for k in ("n_batches", "n_samples"):   # the manifest's own record of the finished log
        if k in man and int(man[k]) != (len(d) if k == "n_batches" else int(d.n.sum())): why.append(f"log disagrees with manifest {k}")
    if plan is not None:
        if len(d) != plan["n_batches"]: why.append(f"{len(d)} batches, plan has {plan['n_batches']}")
        elif int(d.n.sum()) != plan["n_samples"]: why.append(f"{int(d.n.sum())} samples, plan has {plan['n_samples']}")
        else:
            got = list(zip(d["round"].astype(int), d.domain.astype(str), d.batch.astype(int), d.n.astype(int)))
            if got != [(int(r), str(dd), int(bb), int(n)) for r, dd, bb, n in plan["rows"]]: why.append("batch sequence differs from the stream plan")
        for k in ("plan_sha1", "pool_sha1"):
            if k in man and man[k] != plan[k]: why.append(f"{k} differs (other image pool or batch plan)")
    return why


def _check_manifest(man, want):
    """Reasons why a manifest of the current runner is incomplete or inconsistent (status / precision / class moments)."""
    if man.get("runner_version") != RUNNER_VERSION: return [f"written by runner {man.get('runner_version')} (current {RUNNER_VERSION})"]
    why = [f"manifest lacks {k}" for k in REQUIRED_FIELDS if k not in man]
    if why: return why
    if man["status"] not in FINISHED: why.append(f"unknown status {man['status']!r}")
    if man["precision"] not in PRECISIONS: why.append(f"unknown precision {man['precision']!r}")
    if (man["precision"] == "fp32-fallback") != (int(man["nonfinite_amp"]) > 0): why.append("precision inconsistent with nonfinite_amp")
    if (man["status"] == "nonfinite") != (int(man["nonfinite"]) > 0): why.append("status inconsistent with the non-finite count")
    if man["method"].partition(":")[0] in CSTATS_METHODS:
        if not man.get("cstats_sha1"): why.append("manifest lacks cstats_sha1")
        elif want.get("cstats_sha1") and man["cstats_sha1"] != want["cstats_sha1"]:
            why.append(f"class moments {man['cstats_sha1']} != current {want['cstats_sha1']}")
    return why


def validate_run(base, want, planbook=None, dataset="resisc45"):
    """Status of the finished run stored at `base` (.csv + .json) for the job `want` (make_manifest):
    ("ok", "")             valid, complete, written by this runner, verified against the exact batch plan and the log
                           hash, every output finite;
    ("nonfinite", why)     the same, but non-finite outputs remain after the float32 fallback: finished (not rerun),
                           never a valid result;
    ("unverified", why)    internally consistent, but the plan could not be computed (no pool metadata);
    ("missing", "") / ("invalid", why).  Fails closed: anything that cannot be checked is not "ok"; runs of earlier
    runners (runner_version != RUNNER_VERSION) are invalid."""
    if not (os.path.exists(base + ".csv") and os.path.exists(base + ".json")):
        return ("invalid", "log without manifest") if os.path.exists(base + ".csv") else ("missing", "")
    try: man = json.load(open(base + ".json"))
    except Exception as e: return "invalid", f"unreadable manifest ({type(e).__name__})"
    if not isinstance(man, dict): return "invalid", "manifest is not a JSON object"
    if _identity(man) != _identity(want):
        diff = [k for k in IDENTITY if _identity(man)[k] != _identity(want)[k]]
        return "invalid", ("stale: " + ", ".join(f"{k} {_identity(man)[k]!r} != {_identity(want)[k]!r}" for k in diff))[:300]
    if not _same_run(man, want): return "invalid", f"stale code hash {man.get('code_hash')} (current {want['code_hash']})"
    why = _check_manifest(man, want)
    if why: return "invalid", "; ".join(why)
    if sha1_file(base + ".csv") != man["log_sha1"]: return "invalid", "log file does not match its manifest hash"
    try: d = pd.read_csv(base + ".csv")
    except Exception as e: return "invalid", f"unreadable log ({type(e).__name__})"
    plan = planbook.plan(dataset, man["stream"], int(man["seed"])) if planbook is not None and man["stream"] in STREAMS else None
    why = check_log(d, man, plan)
    if not why and int(d.nonfinite.sum()) != int(man["nonfinite"]): why.append("log disagrees with manifest nonfinite")
    if why: return "invalid", "; ".join(why)
    if plan is None: return "unverified", "no pool metadata to compute the exact batch plan (run prep)"
    if man["status"] == "nonfinite": return "nonfinite", f"{man['nonfinite']} non-finite outputs after the float32 fallback"
    return "ok", ""


def is_finished(base, manifest, planbook=None, dataset="resisc45"):
    """True for a complete, verified run (status ok, or nonfinite: rerunning would give the same float32 result)."""
    return validate_run(base, manifest, planbook, dataset)[0] in FINISHED


class _OnePlan:
    def __init__(self, dataset, sname, seed, pl): self.k, self.pl = (dataset, sname, seed), pl
    def plan(self, dataset, sname, seed): return self.pl if (dataset, sname, seed) == self.k else None


def record_failure(out, base, text):
    os.makedirs(f"{out}/_failed", exist_ok=True)
    with open(f"{out}/_failed/{os.path.basename(base)}.txt", "a") as f: f.write(time.strftime("%H:%M:%S ") + text.rstrip() + "\n")


def nonfinite_rows(o):
    """Rows of a score / log-probability output that are unusable: a NaN anywhere, a +inf anywhere, or every entry -inf.
    A -inf entry alone is a legitimate log-probability (probability 0)."""
    return torch.isnan(o).any(1) | torch.isposinf(o).any(1) | torch.isneginf(o).all(1)


def _execute(ctx, sname, spec, seed, st, X, Y, labels, dom, total, tag=""):
    """One complete pass of a method over a stream from a fresh method and seed. Returns (per-batch log, runtime).
    runtime (runtime_s) includes building the method, e.g. ReservoirTTA's reservoir initialization, which runs in the
    constructor because the stream's nominal batch size st.batch_size is passed (bench.py excludes it: prepare())."""
    t0 = time.time(); set_seed(seed); method = make_method(spec, ctx.src, ctx.cstats, ctx, batch_size=st.batch_size)
    logs = []; K = len(ctx.names)
    try:
        for step, (r, d, b, idx, bseed, iseeds) in enumerate(batches_with_seeds(st, labels, seed, dom, sid=sname)):
            idx = torch.as_tensor(idx); x = X[idx].to(ctx.dev, non_blocking=True).float() / 255
            x = corrupt(x, d, st.severity, bseed) if iseeds is None else corrupt_images(x, d, st.severity, iseeds)
            y = Y[idx].to(ctx.dev)
            if hasattr(method, "set_labels"): method.set_labels(y)    # diagnostic (oracle / logging) methods only
            if hasattr(method, "set_batch_info"): method.set_batch_info(r, d, b)
            o = method(x)
            if tuple(o.shape) != (len(y), K): raise RuntimeError(f"{spec}: output shape {tuple(o.shape)} != {(len(y), K)}")
            bad = nonfinite_rows(o)                                      # unusable outputs count as errors
            pred = torch.where(bad, torch.full_like(y, -1), o.argmax(1))
            yc = y.cpu().numpy(); h = np.bincount(yc, minlength=K)
            logs.append(dict(stream=sname, method=spec, seed=seed, step=step, round=r, domain=d, batch=b, n=len(y),
                             correct=(pred == y).sum().item(), nonfinite=int(bad.sum()), accepted=getattr(method, "last_accepted", None),
                             n_classes=int((h > 0).sum()), max_class_frac=float(h.max() / len(yc))))
            if getattr(method, "diag", None): logs[-1].update(method.diag)          # diagnostic code statistics (lac_log)
            if (step + 1) % max(50, total // 8) == 0:
                print(f"{sname} {spec} s{seed}{tag} {step + 1}/{total} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    finally:
        method = None; gc.collect(); torch.cuda.empty_cache()     # release GPU memory for the next job / the other process
    return pd.DataFrame(logs), time.time() - t0


def run_one(ctx, sname, spec, seed, out="runs", force=False):
    """Run one job (or reuse its finished run). Non-finite outputs under AMP trigger a complete float32 rerun (see the
    module docstring); the manifest is written last, after the log has been validated against the exact plan."""
    spec = canonical_spec(spec); st = STREAMS[sname]; os.makedirs(out, exist_ok=True)
    base = run_base(out, sname, spec, seed, ctx.arch, ctx.source)
    cs = cstats_sha1_of(ctx) if spec.partition(":")[0] in CSTATS_METHODS else None
    manifest = make_manifest(sname, spec, seed, ctx.arch, ctx.source, ctx.ckpt_hash, cstats_sha1=cs)
    labels, dom_meta, pool_sha1 = ctx.meta(st)
    pl = dict(stream_plan(st, labels, seed, dom_meta, sid=sname), pool_sha1=pool_sha1)
    if not force:
        status, why = validate_run(base, manifest, _OnePlan(ctx.dataset, sname, seed, pl), ctx.dataset)
        if status in FINISHED: return pd.read_csv(base + ".csv")
        if status == "invalid": print(f"rerun {sname} {spec} seed{seed}: previous run invalid ({why})", flush=True)
    X, Y, dom = ctx.pool(st)
    if not np.array_equal(Y.numpy(), labels): raise RuntimeError("pool labels differ from the pool metadata")
    args = (ctx, sname, spec, seed, st, X, Y, labels, dom, pl["n_batches"])
    log, runtime = _execute(*args)
    n_amp, prec, runtime_amp = int(log.nonfinite.sum()), "amp", None
    if n_amp:
        print(f"warning: {n_amp} non-finite outputs in {sname} {spec} seed{seed} under AMP: rerunning the whole run in float32", flush=True)
        runtime_amp, prec = runtime, "fp32-fallback"
        with precision.fp32(): log, runtime = _execute(*args, tag=" [fp32]")
    n_bad = int(log.nonfinite.sum()); status = "ok" if n_bad == 0 else "nonfinite"
    if n_bad: print(f"warning: {n_bad} non-finite outputs remain in {sname} {spec} seed{seed} in float32: kept with status nonfinite", flush=True)
    log["runtime_s"] = runtime; log["arch"] = ctx.arch
    why = check_log(log, manifest, pl)                             # validate the complete output before marking the job done
    if why: raise RuntimeError(f"{sname} {spec} seed{seed}: log failed validation, not saved: {why}")
    _write_csv(log, base + ".csv")
    full = dict(manifest, runner_version=RUNNER_VERSION, status=status, precision=prec, nonfinite=n_bad, nonfinite_amp=n_amp,
                n_batches=pl["n_batches"], n_samples=pl["n_samples"], plan_sha1=pl["plan_sha1"], pool_sha1=pl["pool_sha1"],
                log_sha1=sha1_file(base + ".csv"), runtime_s=runtime, **env_info(ctx.dev), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if runtime_amp is not None: full["runtime_amp_s"] = runtime_amp
    _write_json(full, base + ".json")                              # manifest last
    md = f"{out}/_poolmeta"
    if not os.path.exists(poolmeta_path(md, ctx.dataset, st)):
        import shutil; os.makedirs(md, exist_ok=True)
        tmp = poolmeta_path(md, ctx.dataset, st) + f".{os.getpid()}.tmp"
        shutil.copy(poolmeta_path(ctx.cache, ctx.dataset, st), tmp); os.replace(tmp, poolmeta_path(md, ctx.dataset, st))
    fr = f"{out}/_failed/{os.path.basename(base)}.txt"
    if os.path.exists(fr): os.replace(fr, fr + ".resolved")
    print(f"[done] {sname} {spec} seed{seed}: err={stream_metrics(log)['err']:.2f}% [{prec}, {status}] ({runtime / 60:.1f} min)", flush=True)
    return log


SUMMARY_FILES = ("summary.csv", "SUITE_SUMMARY.md", "REJECTED.csv")
SUMMARY_COLS = ["stream", "method", "seed", "arch", "ckpt_hash", "code_hash", "err", "err_return", "nonfinite", "n_total", "status",
                "precision", "nonfinite_amp", "device_type", "torch", "cstats_sha1"]


def _env_key(e):
    return (e["device_type"], e["torch"]) if isinstance(e, dict) else tuple(e)


def summarize(out, planbook=None, expected_ckpt=None, strict=True, allow_unverified=False, write=True, expected_env=None,
              expected_cstats=None):
    """Summary of the finished runs in `out`. Fails closed:
    * with write=True, summary.csv, SUITE_SUMMARY.md and REJECTED.csv are deleted first (no stale summary survives an
      error) and rewritten atomically (tmp + os.replace); summary.csv and REJECTED.csv are always written, even empty;
    * every manifest is checked with validate_run against the current code and runner and the exact batch plan (pool
      metadata from planbook, default <out>/_poolmeta); invalid runs, logs without a manifest, non-canonical specs and,
      unless allow_unverified, runs whose plan cannot be computed are left out and listed in <out>/REJECTED.csv;
    * status column: "ok" (the only valid result), "nonfinite" (kept, non-finite even in float32: mark or exclude it in
      tables), "unverified-accepted" (only with allow_unverified);
    * checkpoints: with expected_ckpt {(arch, source): hash} a run with another checkpoint is rejected; without it, two
      checkpoints within one architecture/source raise an error (no majority vote);
    * environment: runs whose (device type, torch version) differ from expected_env ({"device_type", "torch"} or a tuple)
      or, without it, from the majority of the folder are rejected (corruption RNG differs between CPU and CUDA); a tie
      raises;
    * class moments of LAC-family runs: with expected_cstats {(arch, source): sha1} other moments are rejected; without
      it, two different moments within one architecture/source/checkpoint raise an error (strict) or warn;
    * the same logical job twice, or runs of one stream with different sample counts, raise an error."""
    if write:
        for f in SUMMARY_FILES:
            if os.path.exists(f"{out}/{f}"): os.remove(f"{out}/{f}")
    planbook = planbook or PlanBook([f"{out}/_poolmeta"])
    rows, rejected = [], []
    jsons = set(glob.glob(f"{out}/*.json"))
    for p in glob.glob(f"{out}/*.csv"):
        if os.path.basename(p) in SUMMARY_FILES + ("STATUS.csv",): continue
        if p[:-4] + ".json" not in jsons: rejected.append((os.path.basename(p), "log without manifest"))
    for j in sorted(jsons):
        if os.path.basename(j) == "selection.json": continue
        try: man = json.load(open(j))
        except Exception: rejected.append((os.path.basename(j), "unreadable manifest")); continue
        if not isinstance(man, dict) or "stream" not in man: continue
        if man["stream"] not in STREAMS: rejected.append((os.path.basename(j), "unknown stream")); continue
        try: canon = canonical_spec(str(man.get("method")))
        except ValueError as e: rejected.append((os.path.basename(j), f"invalid method spec: {e}")); continue
        if canon != man["method"]: rejected.append((os.path.basename(j), f"method spec not canonical ({man['method']!r} != {canon!r})")); continue
        src = man.get("source", "resisc45"); arch = man.get("arch", "resnet50")
        want = make_manifest(man["stream"], man["method"], man["seed"], arch, src, man["ckpt_hash"])
        if os.path.normcase(os.path.abspath(run_base(out, man["stream"], man["method"], man["seed"], arch, src) + ".json")) != os.path.normcase(os.path.abspath(j)):
            rejected.append((os.path.basename(j), "file name does not match the job in its manifest")); continue
        if expected_ckpt is not None and man["ckpt_hash"] != expected_ckpt.get((arch, src)):
            rejected.append((os.path.basename(j), f"checkpoint {man['ckpt_hash']} != expected {expected_ckpt.get((arch, src))}")); continue
        status, why = validate_run(j[:-5], want, planbook, dataset_of(src))
        if status == "unverified" and allow_unverified: status = "unverified-accepted"
        if status not in ("ok", "nonfinite", "unverified-accepted"): rejected.append((os.path.basename(j), f"{status}: {why}")); continue
        d = pd.read_csv(j[:-5] + ".csv")
        extra = dict(nonfinite=int(d.nonfinite.sum()), n_total=int(d.n.sum()), status=status, precision=man["precision"],
                     nonfinite_amp=int(man["nonfinite_amp"]), device_type=man["device_type"], torch=man["torch"],
                     cstats_sha1=man.get("cstats_sha1", ""))
        if "accepted" in d and d.accepted.notna().any():   # CASTER: gate acceptance and accuracy on accepted / rejected batches
            acc = d.accepted.astype(str).str.lower() == "true"
            extra.update(accept_rate=100 * acc.mean(),
                         err_accepted=100 * (1 - d.correct[acc].sum() / max(1, d.n[acc].sum())) if acc.any() else float("nan"),
                         err_rejected=100 * (1 - d.correct[~acc].sum() / max(1, d.n[~acc].sum())) if (~acc).any() else float("nan"))
        rows.append(dict(stream=man["stream"], method=man["method"], seed=int(man["seed"]), arch=arch + ("" if src == "resisc45" else f"/{src}"),
                         ckpt_hash=man["ckpt_hash"], code_hash=man["code_hash"], **stream_metrics(d), **extra,
                         _file=os.path.basename(j), _key=(arch, src)))
    # environment: one (device type, torch version) per folder
    if rows:
        if expected_env is not None: ref = _env_key(expected_env)
        else:
            top = collections.Counter((r["device_type"], r["torch"]) for r in rows).most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                raise RuntimeError(f"runs from different environments in equal numbers: {top}; pass expected_env to choose")
            ref = top[0][0]
        keep = []
        for r in rows:
            if (r["device_type"], r["torch"]) == ref: keep.append(r)
            else: rejected.append((r["_file"], f"environment {r['device_type']}/torch {r['torch']} != {ref[0]}/torch {ref[1]}"))
        rows = keep
    # class moments of the LAC-family runs
    if rows:
        cs = [r for r in rows if r["method"].partition(":")[0] in CSTATS_METHODS]
        if expected_cstats is not None:
            bad = [r for r in cs if r["cstats_sha1"] != expected_cstats.get(r["_key"])]
            for r in bad: rejected.append((r["_file"], f"class moments {r['cstats_sha1']} != expected {expected_cstats.get(r['_key'])}"))
            bad_ids = {id(r) for r in bad}; rows = [r for r in rows if id(r) not in bad_ids]
        else:
            groups = collections.defaultdict(set)
            for r in cs: groups[r["arch"], r["ckpt_hash"]].add(r["cstats_sha1"])
            multi = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
            if multi:
                msg = f"several class-moment tensors within one architecture/source/checkpoint: {multi}; share one cstats file or pass expected_cstats"
                if strict: raise RuntimeError(msg)
                print("warning: " + msg, flush=True)
    for r in rows: r.pop("_file"); r.pop("_key")
    R = pd.DataFrame(rows)
    if len(R):
        if strict and expected_ckpt is None and (R.groupby("arch").ckpt_hash.nunique() > 1).any():
            raise RuntimeError(f"several checkpoints within one architecture/source: {R.groupby('arch').ckpt_hash.unique().to_dict()}; "
                               "pass expected_ckpt to choose")
        if R.groupby(["stream", "method", "seed", "arch"]).size().max() > 1: raise RuntimeError("duplicate logical jobs in " + out)
        bad = R.groupby(["stream", "arch"]).n_total.nunique()[lambda x: x > 1]
        if len(bad): raise RuntimeError(f"runs of one stream with different sample counts: {list(bad.index)}")
    else: R = pd.DataFrame(columns=SUMMARY_COLS)
    if write:
        _write_csv(pd.DataFrame(rejected, columns=["run", "reason"]), f"{out}/REJECTED.csv")
        _write_csv(R, f"{out}/summary.csv")
    if rejected:
        print(f"summary: {len(rejected)} runs left out (all reasons in {out}/REJECTED.csv):", flush=True)
        for f, w in rejected[:20]: print(f"  {f}: {w}", flush=True)
    if len(R):
        nf = R[R.status != "ok"]
        if len(nf): print(f"summary: {len(nf)} runs kept with a status other than ok: {nf.groupby('status').size().to_dict()}", flush=True)
        print(R.pivot_table(index=["arch", "method"], columns="stream", values="err", aggfunc="mean").round(2).to_string())
    return R


def job_status(out, jobs, planbook, expected_ckpt):
    """Status of every planned job (arch, source, stream, spec, seed): ok / nonfinite / missing / invalid / unverified /
    failed, with the last failure record (<out>/_failed/) if any. ok and nonfinite are finished (see FINISHED)."""
    rows = []
    for arch, source, s, spec, sd in jobs:
        ck = expected_ckpt.get((arch, source))
        base = run_base(out, s, spec, sd, arch, source)
        if ck is None: st, why = "missing", "checkpoint not available yet"
        else: st, why = validate_run(base, make_manifest(s, spec, sd, arch, source, ck), planbook, dataset_of(source))
        fr = f"{out}/_failed/{os.path.basename(base)}.txt"
        if st not in FINISHED and os.path.exists(fr):
            st = "failed" if st == "missing" else st; why = (why + " | last failure: " + open(fr).read().strip().splitlines()[-1])[:400]
        rows.append(dict(arch=arch, source=source, stream=s, method=spec, seed=sd, status=st, reason=why))
    return pd.DataFrame(rows, columns=["arch", "source", "stream", "method", "seed", "status", "reason"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=TEST_STREAMS)
    ap.add_argument("--methods", nargs="+", default=["lac"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--cache", default="cache", help="decoded images, class statistics, trained checkpoint")
    ap.add_argument("--ckpt", default=None, help="source checkpoint (default: <cache>/source_resnet50_resisc45_224.pt, trained if missing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--refcheck", action="store_true", help="reference check of --ckpt (role --role): writes <out>/refcheck/<arch>-<role>.json")
    ap.add_argument("--role", default="R50", choices=sorted(REFCHECK_ROLES), help="--refcheck: checkpoint role")
    a = ap.parse_args()
    if a.refcheck:
        if not a.ckpt: ap.error("--refcheck needs --ckpt")
        refcheck(a.ckpt, a.role, a.out, cache=a.cache, workers=a.workers); return
    specs = [canonical_spec(m) for m in a.methods]               # reject invalid specs before any work
    ctx = Context(a.cache, a.ckpt, a.workers, arch=a.arch)
    D.check_pools(ctx)                                           # fail closed: image pools must have the expected SHA-1
    for s in a.streams:
        for spec in specs:
            for seed in a.seeds: run_one(ctx, s, spec, seed, a.out, a.force)
    summarize(a.out)


if __name__ == "__main__":
    main()
