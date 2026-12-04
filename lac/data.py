"""Data and source model: RESISC45 (source), real target datasets, ResNet-50 source training.

Dataset pinning (audit, 2026-12-01). Every Hugging Face dataset is loaded at the revision in HF_REVISIONS; loading an
unpinned dataset raises unless the environment variable LACTTA_ALLOW_UNPINNED=1 is set. There is no fallback repository:
RESISC45 is timm/resisc45 only. The decoded image caches carry their provenance (repository, revision, split, size, ...)
in the file and in its name, and are verified when loaded (`cached_resisc45_split`, `cached_real_target`); `check_pools`
asserts the SHA-1 of the image pools against EXPECTED_POOL_SHA1.
"""
import copy
import hashlib
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

RESISC45 = "timm/resisc45"   # no fallback repository: another copy would silently change the image pools
# Real target datasets (Hugging Face ids). Only classes whose names match a RESISC45 class are kept.
REAL_SETS = {"ucm": "blanchon/UC_Merced", "pnet": "blanchon/PatternNet",            # test
             "opt31": "jonathan-roberts1/Optimal-31", "whu19": "jonathan-roberts1/WHU-RS19",   # validation
             # held-out evaluation (added after the method was frozen; never used for any decision)
             "clrs": "jonathan-roberts1/CLRS", "rsd46": "jonathan-roberts1/RSD46-WHU", "rsicb": "jonathan-roberts1/RSI-CB256"}
REAL_SETS["resisc"] = "timm/resisc45"   # RESISC45 test split as a target (second source dataset: PatternNet)
REAL_SPLIT = {"resisc": "test"}
LABEL_COL = {"rsicb": "label_2"}   # RSI-CB256: 35 fine classes (label_1 has 7 coarse ones)
# name matches onto PatternNet classes when PatternNet is the source
PNET_ALIAS = {"baseballdiamond": "baseballfield", "storagetanks": "storagetank", "tenniscourts": "tenniscourt",
              "parking": "parkinglot", "port": "harbor"}
# Extra name matches for the held-out datasets only (exact semantic equivalents); the earlier sets keep their mapping.
EXTRA_ALIAS = {"clrs": {"highway": "freeway"},
               "rsd46": {"crossroads": "intersection", "oiltank": "storagetank", "thermalpowerplant": "thermalpowerstation",
                         "sparseresidentialarea": "sparseresidential"},
               "rsicb": {"highway": "freeway", "crossroads": "intersection", "airportrunway": "runway", "sandbeach": "beach"}}
ALIAS = {"storagetanks": "storagetank", "baseballfield": "baseballdiamond", "commercial": "commercialarea",
         "industrial": "industrialarea", "parking": "parkinglot", "port": "harbor", "tenniscourts": "tenniscourt"}
IMG_SIZE = 224

# Hugging Face commit (revision) of every dataset repository: the head commit of each repository as read from the Hub
# API on 2026-12-01; every head commit predates the paper's runs (lastModified 2023-03 to 2024-01), so these are the
# revisions those runs used. check_pools in the prep step verifies the decoded pools against EXPECTED_POOL_SHA1.
HF_REVISIONS = {
    "timm/resisc45": "fe12fc5f1b7606543b0355eda392f1ddc54625c6",              # lastModified 2024-01-07
    "blanchon/UC_Merced": "b79f9bfb55cd7731306d583c3e072c8c010bac61",         # 2023-12-05
    "blanchon/PatternNet": "ccaf401549ac1f74824f809564db3332ab580309",        # 2023-12-05
    "jonathan-roberts1/Optimal-31": "6c79cd8536e2f3ace62c869ce1ae09fa85b517d3",  # 2023-03-31
    "jonathan-roberts1/WHU-RS19": "f4dd676a131bdc3f7c689438e1c4bd1f81d7c057",    # 2023-03-26
    "jonathan-roberts1/CLRS": "07773c7351ebfce04f666a9c9a165d1e0d59af36",        # 2023-03-31
    "jonathan-roberts1/RSD46-WHU": "94c4fcbe9a68086362cae1abfda6a4b3ca51379b",   # 2023-03-31
    "jonathan-roberts1/RSI-CB256": "1092e5b41e75f9063026c6196617f86f6306cd12",   # 2023-03-31
}
assert set(HF_REVISIONS) == {RESISC45, *REAL_SETS.values()}, "HF_REVISIONS must cover every dataset repository"
UNPINNED_ENV = "LACTTA_ALLOW_UNPINNED"
# SHA-1 of the image pools (formula of run.write_poolmeta and pool_sha1 below: int64 labels, "|".join(dataset keys),
# SHA-1 of the uint8 images), keyed "<source dataset>__<pool key>" like the pool metadata files (run.poolmeta_path; pool
# key: "+".join(stream.real), or the RESISC45 split). Values: pool metadata of the earlier runs
# (results_remote/rs/runs/_poolmeta); the audit lists their prefixes as test, val, real:ucm+pnet, real:opt31+whu19 and
# held-out. A pool holds the images before corruption, so a stream's corruptions (e.g. RV's) do not change it.
EXPECTED_POOL_SHA1 = {
    "resisc45__test": "04f7de76cc48ae435a7d2212b3641d366e289e8d",
    "resisc45__val": "ccba8465b49610db21acf505ed09afab378cc986",
    "resisc45__ucm+pnet": "c6593673ff9bff92012317c13cd7457d508a57dc",
    "resisc45__opt31+whu19": "1c2b1eeb70d9a95a7a754abb9090e22899bfe9fe",
    "resisc45__clrs+rsd46+rsicb": "0658e9816991083f3f3f5a2d1443edfb58bcd2c8",   # held-out
}


def hf_revision(repo):
    """Pinned revision of a dataset repository; raises if it is not pinned (unless LACTTA_ALLOW_UNPINNED=1)."""
    if repo not in HF_REVISIONS: raise KeyError(f"unknown dataset repository {repo!r}: add it to HF_REVISIONS")
    rev = HF_REVISIONS[repo]
    if rev is None and os.environ.get(UNPINNED_ENV) != "1":
        raise RuntimeError(f"dataset {repo} has no pinned revision: set HF_REVISIONS[{repo!r}] in lac/data.py "
                           f"(or {UNPINNED_ENV}=1, development only)")
    return rev


def _load_dataset(repo, **kw):
    """datasets.load_dataset at the pinned revision of `repo` (the only way this module loads a dataset)."""
    rev = hf_revision(repo)   # checked first: an unpinned dataset fails before any import or download
    from datasets import load_dataset
    return load_dataset(repo, revision=rev, **kw)


class HFSplit(torch.utils.data.Dataset):
    def __init__(self, ds, img_col, lab_col):
        self.ds, self.img_col, self.lab_col = ds, img_col, lab_col
        self.labels = np.array(list(ds[lab_col]))
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        r = self.ds[int(i)]
        return r[self.img_col].convert("RGB"), int(r[self.lab_col])


class _TfDS(torch.utils.data.Dataset):
    def __init__(self, base, tf): self.base, self.tf = base, tf
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        img, y = self.base[i]; return self.tf(img), y


def tf_train(size=IMG_SIZE):   # no colour or blur augmentation, so that no test corruption is seen in training
    return T.Compose([T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor()])
def tf_eval(size=IMG_SIZE): return T.Compose([T.Resize((size, size)), T.ToTensor()])
def tf_u8(size=IMG_SIZE): return T.Compose([T.Resize((size, size)), T.PILToTensor()])


def loader(ds, tf, bs, shuffle, num_workers=4, device="cuda"):
    return torch.utils.data.DataLoader(_TfDS(ds, tf), batch_size=bs, shuffle=shuffle, num_workers=num_workers,
                                       pin_memory=str(device).startswith("cuda"), persistent_workers=num_workers > 0)


def load_resisc45():
    """RESISC45 train / validation / test splits (18,900 / 6,300 / 6,300) and class names."""
    dd = _load_dataset(RESISC45)   # fails loudly: no fallback repository
    from datasets import Image as HFImage, ClassLabel
    feats = dd["train"].features
    img_col = next(k for k, v in feats.items() if isinstance(v, HFImage))
    lab_col = next((k for k, v in feats.items() if isinstance(v, ClassLabel)), "label")
    val_key = "validation" if "validation" in dd else "val"
    tr, va, te = (HFSplit(dd[k], img_col, lab_col) for k in ("train", val_key, "test"))
    return tr, va, te, feats[lab_col].names


def to_uint8_tensor(ds, size=IMG_SIZE, num_workers=4):
    xs, ys = [], []
    for x, y in loader(ds, tf_u8(size), 256, False, num_workers, "cpu"):
        xs.append(x); ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def _norm(s): return re.sub(r"[^a-z]", "", str(s).lower())


def load_pnet_source(per_class_train=640):
    """PatternNet as a second source dataset: 38 classes x 800 images, fixed split 640 train / 160 val per class."""
    from datasets import Image as HFImage, ClassLabel
    ds = _load_dataset(REAL_SETS["pnet"], split="train"); feats = ds.features
    img_col = next(k for k, v in feats.items() if isinstance(v, HFImage))
    lab_col = next((k for k, v in feats.items() if isinstance(v, ClassLabel)), "label")
    raw = np.array(ds[lab_col]); rng = np.random.default_rng(0); tr, va = [], []
    for c in range(raw.max() + 1):
        idx = rng.permutation(np.where(raw == c)[0]); tr += idx[:per_class_train].tolist(); va += idx[per_class_train:].tolist()
    return HFSplit(ds.select(sorted(tr)), img_col, lab_col), HFSplit(ds.select(sorted(va)), img_col, lab_col), feats[lab_col].names


def load_real_target(key, resisc_names, cap=200, size=IMG_SIZE, source="resisc45"):
    """Images of a real target dataset whose class matches a source class (at most `cap` per class), as uint8 + source labels.
    (`resisc_names`: class names of the source dataset.)"""
    from datasets import ClassLabel, Image as HFImage
    target = {_norm(n): i for i, n in enumerate(resisc_names)}
    ds = _load_dataset(REAL_SETS[key], split=REAL_SPLIT.get(key, "train")); feats = ds.features
    img_col = next(k for k, v in feats.items() if isinstance(v, HFImage))
    lab_col = LABEL_COL.get(key) or next((k for k, v in feats.items() if isinstance(v, ClassLabel)), "label")
    raw = np.array(ds[lab_col])
    names = feats[lab_col].names if isinstance(feats[lab_col], ClassLabel) else sorted(set(raw.tolist()))
    if not isinstance(feats[lab_col], ClassLabel): raw = np.array([names.index(v) for v in raw])
    alias = {**(ALIAS if source == "resisc45" else PNET_ALIAS), **EXTRA_ALIAS.get(key, {})}
    mapping = {j: target[alias.get(_norm(n), _norm(n))] for j, n in enumerate(names) if alias.get(_norm(n), _norm(n)) in target}
    rng = np.random.default_rng(0); sel = []
    for j in mapping:
        sel += rng.permutation(np.where(raw == j)[0])[:cap].tolist()
    sel = sorted(sel); sub = ds.select(sel); tf = tf_u8(size)
    xs = torch.empty(len(sel), 3, size, size, dtype=torch.uint8)
    for i in range(len(sel)): xs[i] = tf(sub[i][img_col].convert("RGB"))
    ys = torch.as_tensor([mapping[int(raw[i])] for i in sel])
    print(f"[{key}] {len(mapping)} classes shared with the source ({source}), {len(sel)} images: " +
          ", ".join(f"{names[j]}->{resisc_names[k]}" for j, k in mapping.items()), flush=True)
    return xs, ys


# ------------------------------- image caches with provenance -------------------------------
def _repo_tag(repo):
    rev = HF_REVISIONS.get(repo)
    return repo.replace("/", "--") + "@" + (rev[:12] if rev else "unpinned")


def resisc45_provenance(split, size=IMG_SIZE):
    return dict(kind="resisc45", repo=RESISC45, revision=HF_REVISIONS.get(RESISC45), split=split, size=size)


def real_provenance(key, source="resisc45", cap=200, size=IMG_SIZE):
    src_repo = RESISC45 if source == "resisc45" else REAL_SETS[source]   # the label mapping uses the source class names
    return dict(kind="real", key=key, repo=REAL_SETS[key], revision=HF_REVISIONS.get(REAL_SETS[key]),
                split=REAL_SPLIT.get(key, "train"), label_col=LABEL_COL.get(key), cap=cap, size=size,
                source=source, source_repo=src_repo, source_revision=HF_REVISIONS.get(src_repo))


def resisc45_cache_path(cache, split, size=IMG_SIZE):
    """Cache file of a decoded RESISC45 split; the name carries the repository and revision."""
    return f"{cache}/resisc45_{split}_{size}__{_repo_tag(RESISC45)}.pt"


def real_cache_path(cache, key, source="resisc45", size=IMG_SIZE):
    """Cache file of a decoded real target dataset; the name carries the repository and revision (and the source)."""
    pre = f"real_{key}" if source == "resisc45" else f"real_{source}src_{key}"
    return f"{cache}/{pre}_{size}__{_repo_tag(REAL_SETS[key])}.pt"


def _lib_versions():
    import PIL
    try:
        import datasets; dv = datasets.__version__
    except ImportError: dv = None
    return dict(datasets=dv, pillow=str(PIL.__version__), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                numpy=str(np.__version__))


def save_image_cache(path, X, Y, provenance):
    """Save decoded uint8 images and labels with their provenance and library versions (atomic write)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(dict(X=X, Y=Y, provenance=dict(provenance), versions=_lib_versions()), tmp); os.replace(tmp, path)


def load_image_cache(path, provenance):
    """(X, Y) of an image cache, after verifying that it was built from the expected dataset, revision and settings."""
    obj = torch.load(path)
    if not isinstance(obj, dict) or "provenance" not in obj:
        raise RuntimeError(f"{path}: image cache without provenance (made before the audit); delete it and rebuild")
    got = obj["provenance"]
    bad = {k: (got.get(k), v) for k, v in provenance.items() if got.get(k) != v}
    if bad: raise RuntimeError(f"{path}: image cache provenance differs (cached, expected): {bad}")
    return obj["X"], obj["Y"]


def cached_resisc45_split(cache, split, ds, size=IMG_SIZE, num_workers=4):
    """(X uint8, Y) of a RESISC45 split (`ds`: its HFSplit), decoded once into a verified cache file."""
    p, prov = resisc45_cache_path(cache, split, size), resisc45_provenance(split, size)
    if not os.path.exists(p): save_image_cache(p, *to_uint8_tensor(ds, size, num_workers), prov)
    return load_image_cache(p, prov)


def cached_real_target(cache, key, source_names, source="resisc45", cap=200, size=IMG_SIZE):
    """(X uint8, Y) of a real target dataset (load_real_target), decoded once into a verified cache file."""
    p, prov = real_cache_path(cache, key, source, size), real_provenance(key, source, cap, size)
    if not os.path.exists(p): save_image_cache(p, *load_real_target(key, source_names, cap, size, source), prov)
    return load_image_cache(p, prov)


def pool_sha1(X, Y, dom=None):
    """SHA-1 of an image pool, with the formula of run.write_poolmeta (labels, dataset keys, images)."""
    labels = np.asarray(Y.numpy() if torch.is_tensor(Y) else Y, dtype=np.int64)
    dom = np.array([] if dom is None else dom, dtype=str)
    h = hashlib.sha1(labels.tobytes()); h.update("|".join(dom.tolist()).encode())
    h.update(hashlib.sha1(X.contiguous().numpy().tobytes()).hexdigest().encode())
    return h.hexdigest()


def check_pools(ctx, expected=None, strict=True):
    """Assert that the image pools of `ctx` (a run.Context) have the expected SHA-1 (EXPECTED_POOL_SHA1, keys
    "<dataset>__<pool key>"). Each pool is hashed from its images (ctx.pool) and compared with the expected value and with
    its pool metadata file (ctx.meta). Expected keys of another source dataset, or without a stream, are skipped.
    Returns {key: (status, sha1)}; raises on any mismatch if strict."""
    from .streams import STREAMS
    expected = EXPECTED_POOL_SHA1 if expected is None else expected
    reps = {}
    for st in STREAMS.values():
        reps.setdefault(f"{ctx.dataset}__{'+'.join(st.real) if st.real else st.split}", st)
    out, bad = {}, []
    for key, want in expected.items():
        if key not in reps: continue
        X, Y, dom = ctx.pool(reps[key]); got = pool_sha1(X, Y, dom); meta = ctx.meta(reps[key])[2]
        ok = got.startswith(want) and meta == got
        out[key] = ("ok" if ok else "MISMATCH", got)
        if not ok: bad.append(f"{key}: images {got}, metadata {meta}, expected {want}")
        print(f"[pool] {key}: {got[:10]} {'ok' if ok else 'MISMATCH'}", flush=True)
    if bad and strict: raise RuntimeError("image pools differ from EXPECTED_POOL_SHA1:\n" + "\n".join(bad))
    return out


# ------------------------------- model -------------------------------
class Normalize(nn.Module):
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
    def forward(self, x): return (x - self.mean) / self.std


def build_model(num_classes, arch="resnet50", pretrained=True):
    """Classifier that takes images in [0, 1]."""
    weights = {"resnet50": "IMAGENET1K_V2", "resnet18": "IMAGENET1K_V1"}[arch] if pretrained else None
    m = getattr(torchvision.models, arch)(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return nn.Sequential(Normalize(), m)


@torch.no_grad()
def evaluate(model, ds, device, num_workers=4):
    model.eval(); correct = n = 0
    for x, y in loader(ds, tf_eval(), 128, False, num_workers, device):
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def train_source(train, val, num_classes, device, arch="resnet50", epochs=6, bs=64, lr=0.01, num_workers=4):
    """Fine-tune an ImageNet-pretrained model (SGD + one-cycle, label smoothing 0.1); keep the best validation epoch."""
    model = build_model(num_classes, arch).to(device); amp = device.type == "cuda"
    tl = loader(train, tf_train(), bs, True, num_workers, device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl), pct_start=max(0.1, 3 / max(1, epochs * len(tl))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp); best, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.time(); run = 0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        acc = evaluate(model, val, device, num_workers)
        print(f"epoch {ep + 1}/{epochs} loss={run / len(tl):.3f} val_acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best: best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()
