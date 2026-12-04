"""Stream definitions of the RS-LTTA benchmark and the batch generator.

A stream visits `domains` in a fixed cycle for `rounds` rounds; each visit draws `n_per_domain` images without
replacement, optionally sorts them by class, and yields batches. Everything is seeded, so all methods see the same
images in the same order with the same corruption parameters.

Seeding (audit, 2026-12-01):
* image selection of a visit: numpy rng seeded by (seed, round, domain index) only, so streams that differ only in
  ordering or batch size (S1 / S3 / S4, X1 / X3 / X4, D1 / D2, the XC / HC sweep levels) contain the same images per visit;
* corruption seed of a batch (`batch_seed`): a stable 63-bit hash (BLAKE2b, never Python's salted hash()) of
  ("batch", stream id, seed, round, domain index, batch index). The stream id is the key of the stream in STREAMS, so no
  two streams share a corruption realization (before the audit the batch seed had no stream term: e.g. RV's haze
  realizations were exactly those of the test stream X4);
* per-image corruption seeds (`image_seeds`, XC / HC sweep streams): hash of ("image", sweep family, seed, round, domain
  index, image index). They depend on the image and the family (XC or HC), not on the ordering, so every ordering of a
  visit contains exactly the same corrupted images.
"""
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .corruptions import TEST_CORRUPTIONS, VAL_CORRUPTIONS


@dataclass(frozen=True)
class Stream:
    domains: tuple = tuple(TEST_CORRUPTIONS)
    rounds: int = 10
    n_per_domain: int = 1000
    batch_size: int = 64
    label_order: str = "iid"        # "iid", "class_sorted" or "dirichlet" (label correlation set by dir_alpha)
    dir_alpha: float = 1.0          # Dirichlet concentration: small = long class runs, large = close to i.i.d.
    class_plan: str = None          # None, "fixed5" (D3) or "halves" (D4)
    split: str = "test"             # RESISC45 split ("test" or "val"); ignored by real-image streams
    real: tuple = ()                # real target datasets used by "real:<key>" domains
    severity: int = 5
    per_image_corruption: bool = False   # corruption seeded per image (same realization in every ordering of a visit)
    notes: str = field(default="", compare=False)


_SORT = dict(label_order="class_sorted")
_REAL = dict(domains=("real:ucm", "real:pnet", "real:ucm+haze", "real:pnet+haze"), rounds=6, n_per_domain=600, real=("ucm", "pnet"))
_VAL = dict(split="val", domains=tuple(VAL_CORRUPTIONS), rounds=3)
# D4: the 45 classes are split into two fixed halves (first 22 / last 23 classes of a fixed permutation, seed 12345); the
# visit of domain di in round r draws its 1000 images from half (r + di) % 2 only (~3,150 test images per half), so
# consecutive visits of the same domain show disjoint class sets
_HALVES = ("returning domain shows the other half of the classes (fixed halves of 22 / 23 classes; each visit draws 1000 "
           "of the ~3,150 test images of its half)")
# RV: real validation shift. The corrupted visits use v_cloud_shadow, a validation corruption, not the test corruption
# haze (audit 2026-12-01; before, RV used haze with the very realizations of X4). v_cloud_shadow is the closest
# validation analogue of haze: an atmospheric effect with a spatially varying fractal-noise field drawn per image from the
# corruption generator, like haze's transmission map (it darkens where haze brightens). v_contrast reproduces haze's global
# contrast loss more closely but is deterministic and has no spatial structure.
_RV_NOTES = ("real validation shift (Optimal-31, WHU-RS19); corrupted visits use the validation corruption v_cloud_shadow "
             "(atmospheric, fractal-noise field per image as in haze), never a test corruption")

STREAMS = {
    # standard streams
    "S1": Stream(notes="i.i.d., batch 64"),
    "S3": Stream(**_SORT, notes="class-sorted, batch 64"),
    "S4": Stream(**_SORT, batch_size=16, notes="class-sorted, batch 16"),
    # disentangling streams
    "D1": Stream(domains=("haze",) * 10, rounds=3, notes="one corruption, i.i.d."),
    "D2": Stream(domains=("haze",) * 10, rounds=3, **_SORT, notes="one corruption, class-sorted"),
    "D3": Stream(class_plan="fixed5", rounds=5,
                 notes="five fixed classes, i.i.d.; the RESISC45 test split has only 684 images of these 5 classes (130, 127, "
                       "151, 146, 130), so every visit uses all 684 of them (n_per_domain=1000 is not reached): visits of the "
                       "same domain differ only in their order and corruption realization, 11 batches per visit"),
    "D4-i": Stream(class_plan="halves", rounds=6, notes=_HALVES + ", i.i.d."),
    "D4-s64": Stream(class_plan="halves", rounds=6, **_SORT, notes=_HALVES + ", class-sorted, batch 64"),
    "D4-s16": Stream(class_plan="halves", rounds=6, batch_size=16, **_SORT, notes=_HALVES + ", class-sorted, batch 16"),
    # real sensor shift (RESISC45 source -> UC Merced, PatternNet)
    "X1": Stream(**_REAL),
    "X3": Stream(**_REAL, **_SORT),
    "X4": Stream(**_REAL, **_SORT, batch_size=16),
    # validation streams (disjoint corruptions / datasets)
    "V1L": Stream(**dict(_VAL, rounds=10)),
    "V3": Stream(**_VAL, **_SORT),
    "V4": Stream(**_VAL, **_SORT, batch_size=16),
    "V5": Stream(**dict(_VAL, domains=("v_speckle",) * 10)),
    "RV": Stream(**dict(_REAL, domains=("real:opt31", "real:whu19", "real:opt31+v_cloud_shadow", "real:whu19+v_cloud_shadow"),
                        real=("opt31", "whu19")), **_SORT, batch_size=16, notes=_RV_NOTES),
}
# Held-out evaluation, defined after the method was frozen: recurring real cross-dataset shift to three datasets that
# were never used before (CLRS, RSD46-WHU, RSI-CB256), same protocol as X1 / X3 / X4.
_HELD = dict(domains=("real:clrs", "real:rsd46", "real:rsicb"), rounds=6, n_per_domain=600, real=("clrs", "rsd46", "rsicb"))
STREAMS.update({"H1": Stream(**_HELD), "H3": Stream(**_HELD, **_SORT), "H4": Stream(**_HELD, **_SORT, batch_size=16)})
HELDOUT_STREAMS = ["H1", "H3", "H4"]
# Label-correlation sweep between i.i.d. (X1 / H1) and class-sorted (X3 / H3), batch 64
DIR_ALPHAS = (0.01, 0.1, 0.3)   # mean classes per batch on H: sorted 1.6 < 2.7 < 4.4 < 6.1 < 7.3 i.i.d.
for _a in DIR_ALPHAS:
    STREAMS[f"X-dir{_a:g}"] = Stream(**_REAL, label_order="dirichlet", dir_alpha=_a)
    STREAMS[f"H-dir{_a:g}"] = Stream(**_HELD, label_order="dirichlet", dir_alpha=_a)
DIR_STREAMS = [f"{f}-dir{_a:g}" for f in ("X", "H") for _a in DIR_ALPHAS]
# Corrected label-correlation sweep (audit, 2026-11-30). In X-dir / H-dir the corruption parameters were drawn per batch,
# so the same image got a different haze realization in each ordering. In the XC / HC streams every image of a visit has
# its own corruption seed (sweep family, seed, round, domain, image index), independent of the order: all orderings of a visit contain
# exactly the same corrupted images and differ only in their order. Endpoints are included (iid, class-sorted).
SWEEP_LEVELS = ("iid",) + tuple(f"dir{_a:g}" for _a in sorted(DIR_ALPHAS, reverse=True)) + ("sorted",)
for _f, _base in (("XC", _REAL), ("HC", _HELD)):
    STREAMS[f"{_f}-iid"] = Stream(**_base, per_image_corruption=True)
    STREAMS[f"{_f}-sorted"] = Stream(**_base, **_SORT, per_image_corruption=True)
    for _a in DIR_ALPHAS:
        STREAMS[f"{_f}-dir{_a:g}"] = Stream(**_base, label_order="dirichlet", dir_alpha=_a, per_image_corruption=True)
SWEEP_STREAMS = {f: [f"{f}-{lv}" for lv in SWEEP_LEVELS] for f in ("XC", "HC")}
# Second source dataset (PatternNet, 38 classes): recurring shift to RESISC45, UC Merced and CLRS
_PSRC = dict(domains=("real:resisc", "real:ucm", "real:clrs"), rounds=6, n_per_domain=600, real=("resisc", "ucm", "clrs"))
STREAMS.update({"P1": Stream(**_PSRC), "P3": Stream(**_PSRC, **_SORT), "P4": Stream(**_PSRC, **_SORT, batch_size=16)})
PNET_STREAMS = ["P1", "P3", "P4"]
TEST_STREAMS = ["S1", "S3", "S4", "D1", "D2", "D3", "D4-i", "D4-s64", "D4-s16", "X1", "X3", "X4"]
VAL_STREAMS = ["V1L", "V3", "V4", "V5", "RV"]


def _seed_hash(*parts):
    """Stable 63-bit seed from the parts (BLAKE2b of their text; independent of PYTHONHASHSEED, platform and version)."""
    d = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") % (2 ** 63 - 1)


def stream_id(stream, sid=None):
    """Id of a stream for seeding: `sid` if given, else its key in STREAMS (by identity, else by equal definition)."""
    if sid is not None: return str(sid)
    for k, v in STREAMS.items():
        if v is stream: return k
    m = [k for k, v in STREAMS.items() if v == stream]
    if len(m) == 1: return m[0]
    raise KeyError(f"stream is not registered in STREAMS (or ambiguous: {m}); register it or pass sid=")


def corruption_family(sid):
    """Per-image corruption seeds are shared by all orderings of a sweep family (XC-*, HC-*); else the stream id."""
    return next((f for f, names in SWEEP_STREAMS.items() if sid in names), sid)


def batch_seed(sid, seed, r, di, b):
    """Corruption seed of batch b (batch index) of the visit (round r, domain index di) of stream `sid`."""
    return _seed_hash("batch", sid, int(seed), int(r), int(di), int(b))


def image_seeds(family, seed, r, di, idx):
    """Corruption seed of each image of a visit: depends on (family, seed, round, domain index, image index), not on its
    position in the visit, so every ordering of a sweep family has the same per-image realization."""
    return [_seed_hash("image", family, int(seed), int(r), int(di), int(i)) for i in idx]


def batches(stream, labels, seed, image_domain=None, sid=None):
    """Yield (round, domain, batch_index, image_indices, batch_seed).

    labels: int array of the labels of the image pool; image_domain: dataset key of every image (real-image streams);
    sid: stream id used in the corruption seeds (default: the stream's key in STREAMS).
    """
    for r, di, d, b, idx, bs in _batches(stream, labels, seed, image_domain, sid): yield r, d, b, idx, bs


def batches_with_seeds(stream, labels, seed, image_domain=None, sid=None):
    """As batches(), plus the corruption seeds: (round, domain, batch, indices, batch_seed, image_seeds or None).
    image_seeds is set for per-image-corruption streams; then the runner seeds every image separately."""
    fam = corruption_family(stream_id(stream, sid)) if stream.per_image_corruption else None
    for r, di, d, b, idx, bs in _batches(stream, labels, seed, image_domain, sid):
        yield r, d, b, idx, bs, (image_seeds(fam, seed, r, di, idx) if fam is not None else None)


def _batches(stream, labels, seed, image_domain=None, sid=None):
    N = len(labels); bs = stream.batch_size; sid = stream_id(stream, sid)
    for r in range(stream.rounds):
        for di, d in enumerate(stream.domains):
            rng = np.random.default_rng(seed * 1_000_003 + r * 1009 + di)   # image selection: no stream term (see above)
            pool = np.arange(N)
            if d.startswith("real:"):
                pool = np.where(image_domain == d[5:].split("+")[0])[0]
                if len(pool) == 0: continue
            if stream.class_plan:
                perm = np.random.default_rng(12345).permutation(int(labels.max()) + 1)
                lab = labels[pool]
                if stream.class_plan == "fixed5":
                    pool = pool[np.isin(lab, perm[:5])]
                elif stream.class_plan == "halves":   # alternate class halves between consecutive visits of a domain
                    grp = np.isin(lab, perm[: len(perm) // 2]).astype(int)
                    pool = pool[grp == ((r + di) % 2)]
            idx = rng.choice(pool, min(stream.n_per_domain, len(pool)), replace=False)
            if stream.label_order == "class_sorted":
                idx = idx[np.argsort(labels[idx], kind="stable")]
            elif stream.label_order == "dirichlet":   # each class spread over 10 time slots with Dirichlet(alpha) proportions
                slots = [[] for _ in range(10)]
                for c in np.unique(labels[idx]):
                    ic = rng.permutation(idx[labels[idx] == c]); w = rng.dirichlet(np.full(10, stream.dir_alpha))
                    cuts = (np.cumsum(w)[:-1] * len(ic)).round().astype(int)
                    for t, part in enumerate(np.split(ic, cuts)): slots[t] += part.tolist()
                idx = np.concatenate([rng.permutation(np.array(sl, dtype=int)) for sl in slots if len(sl)])
            for b in range(0, len(idx), bs):
                yield r, di, d, b // bs, idx[b:b + bs], batch_seed(sid, seed, r, di, b // bs)


def stream_def(stream):
    """Stream definition as stored in run manifests. Fields added after a run was made are left out at their default
    value, so the definitions of earlier streams (and so their finished runs) are unchanged."""
    r = repr(stream)
    if stream.label_order != "dirichlet": r = r.replace(", dir_alpha=1.0", "")
    return r.replace(", per_image_corruption=False", "")


def plan(stream, labels, seed, image_domain=None, sid=None):
    """Exact batch plan: list of (round, domain, batch, n) and a SHA-1 of every batch (indices, domain, batch seed)."""
    h = hashlib.sha1(); rows = []
    for r, d, b, idx, bs in batches(stream, labels, seed, image_domain, sid):
        h.update(f"{r}|{d}|{b}|{bs}|".encode()); h.update(np.asarray(idx, dtype=np.int64).tobytes())
        rows.append((r, d, b, len(idx)))
    return dict(rows=rows, n_batches=len(rows), n_samples=int(sum(x[3] for x in rows)), plan_sha1=h.hexdigest())


def label_stats(stream, labels, seed, image_domain=None, sid=None):
    """Measured label concentration and temporal correlation of a stream (within visits):
    classes_per_batch, eff_classes_per_batch (exp of the label entropy of a batch), max_class_frac (largest class share
    of a batch), lag1_same (probability that two consecutive images have the same class), batch_overlap (histogram
    intersection of consecutive batches)."""
    K = int(labels.max()) + 1; cpb, eff, mx, same, ov, prev = [], [], [], [], [], None
    for r, d, b, idx, _ in batches(stream, labels, seed, image_domain, sid):
        y = labels[idx]; h = np.bincount(y, minlength=K) / len(y); nz = h[h > 0]
        cpb.append(len(nz)); eff.append(float(np.exp(-(nz * np.log(nz)).sum()))); mx.append(float(h.max()))
        if len(y) > 1: same.append(float((y[1:] == y[:-1]).mean()))
        if b > 0 and prev is not None: ov.append(float(np.minimum(h, prev).sum()))
        prev = h
    return dict(classes_per_batch=float(np.mean(cpb)), eff_classes_per_batch=float(np.mean(eff)), max_class_frac=float(np.mean(mx)),
                lag1_same=float(np.mean(same)), batch_overlap=float(np.mean(ov)) if ov else float("nan"))


def n_batches(stream, labels, image_domain=None, sid=None):
    """Exact number of batches (class plans and small datasets give fewer than n_per_domain images per visit)."""
    return sum(1 for _ in batches(stream, labels, 0, image_domain, sid))
