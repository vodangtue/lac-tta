# Dataset pinning, image-cache provenance and pool checks (audit 2026-12-01); no network. Run: python tests/test_data_pinning.py
import os, sys, glob, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from lac import data as D, streams as S

# every repository the code loads is in HF_REVISIONS; no fallback repository
assert D.RESISC45 == "timm/resisc45" and isinstance(D.RESISC45, str)
assert set(D.REAL_SETS.values()) | {D.RESISC45} == set(D.HF_REVISIONS)
assert all(isinstance(v, str) and len(v) == 40 for v in D.HF_REVISIONS.values()), "every repository must be pinned to a full commit"
src = open(D.__file__, encoding="utf-8").read()
import re
assert "tanganke" not in src and len(re.findall(r"(?<![_\w])load_dataset\(", src)) == 1   # the only call: inside _load_dataset
assert "load_dataset(repo, revision=rev, **kw)" in src

# loading an unpinned dataset fails unless LACTTA_ALLOW_UNPINNED=1
_env = os.environ.pop(D.UNPINNED_ENV, None)
_saved = dict(D.HF_REVISIONS)
try:
    D.HF_REVISIONS[D.RESISC45] = None
    try: D.hf_revision(D.RESISC45); raise AssertionError("unpinned dataset accepted")
    except RuntimeError as e: assert "no pinned revision" in str(e)
    try: D.load_resisc45(); raise AssertionError("unpinned RESISC45 loaded")
    except RuntimeError as e: assert "no pinned revision" in str(e)   # raised before importing datasets or downloading
    try: D.hf_revision("someone/else"); raise AssertionError("unknown repository accepted")
    except KeyError: pass
    os.environ[D.UNPINNED_ENV] = "1"; assert D.hf_revision(D.RESISC45) is None
    os.environ[D.UNPINNED_ENV] = "0"
    try: D.hf_revision(D.RESISC45); raise AssertionError("LACTTA_ALLOW_UNPINNED=0 accepted")
    except RuntimeError: pass
    del os.environ[D.UNPINNED_ENV]
    D.HF_REVISIONS[D.RESISC45] = "0123456789abcdef0123456789abcdef01234567"
    assert D.hf_revision(D.RESISC45) == "0123456789abcdef0123456789abcdef01234567"
    print("revision pinning: unpinned -> error, env override, pinned -> revision: ok")

    # image caches: name carries repository and revision; provenance is stored and verified on load
    with tempfile.TemporaryDirectory() as tmp:
        p = D.resisc45_cache_path(tmp, "test")
        assert os.path.basename(p) == "resisc45_test_224__timm--resisc45@0123456789ab.pt", p
        assert D.real_cache_path(tmp, "ucm").endswith("real_ucm_224__blanchon--UC_Merced@" + D.HF_REVISIONS["blanchon/UC_Merced"][:12] + ".pt")
        assert D.real_cache_path(tmp, "ucm", source="pnet").endswith("real_pnetsrc_ucm_224__blanchon--UC_Merced@" + D.HF_REVISIONS["blanchon/UC_Merced"][:12] + ".pt")
        X = torch.randint(0, 256, (5, 3, 8, 8), dtype=torch.uint8); Y = torch.arange(5)
        D.save_image_cache(p, X, Y, D.resisc45_provenance("test"))
        X2, Y2 = D.load_image_cache(p, D.resisc45_provenance("test")); assert torch.equal(X, X2) and torch.equal(Y, Y2)
        X3, _ = D.cached_resisc45_split(tmp, "test", ds=None); assert torch.equal(X, X3)   # cached: no decoding
        for bad in (D.resisc45_provenance("val"), dict(D.resisc45_provenance("test"), revision="f" * 40), D.resisc45_provenance("test", 256)):
            try: D.load_image_cache(p, bad); raise AssertionError("cache with other provenance accepted")
            except RuntimeError as e: assert "provenance differs" in str(e)
        D.HF_REVISIONS[D.RESISC45] = "f" * 40   # a new revision gives a new file name, so the old cache is never reused
        assert D.resisc45_cache_path(tmp, "test") != p
        D.HF_REVISIONS[D.RESISC45] = "0123456789abcdef0123456789abcdef01234567"
        torch.save((X, Y), p)                    # pre-audit format: a bare (X, Y) tuple
        try: D.load_image_cache(p, D.resisc45_provenance("test")); raise AssertionError("legacy cache accepted")
        except RuntimeError as e: assert "without provenance" in str(e)
        rp = D.real_provenance("rsicb", source="pnet")
        assert rp["repo"] == "jonathan-roberts1/RSI-CB256" and rp["label_col"] == "label_2" and rp["source_repo"] == "blanchon/PatternNet"
    print("image caches: repository@revision in the name, provenance verified on load, legacy caches rejected: ok")
finally:
    D.HF_REVISIONS.clear(); D.HF_REVISIONS.update(_saved)
    os.environ.pop(D.UNPINNED_ENV, None)
    if _env is not None: os.environ[D.UNPINNED_ENV] = _env

# pool SHA-1: same formula as run.write_poolmeta; check_pools on a fake context
import run
with tempfile.TemporaryDirectory() as tmp:
    X = torch.randint(0, 256, (6, 3, 4, 4), dtype=torch.uint8); Y = torch.tensor([0, 1, 2, 0, 1, 2]); dom = np.array(["opt31"] * 3 + ["whu19"] * 3)
    import hashlib
    run.write_poolmeta(f"{tmp}/m.npz", Y.numpy(), dom, hashlib.sha1(X.contiguous().numpy().tobytes()).hexdigest())
    assert run.read_poolmeta(f"{tmp}/m.npz")[2] == D.pool_sha1(X, Y, dom)
    run.write_poolmeta(f"{tmp}/n.npz", Y.numpy(), None, hashlib.sha1(X.contiguous().numpy().tobytes()).hexdigest())
    assert run.read_poolmeta(f"{tmp}/n.npz")[2] == D.pool_sha1(X, Y, None)

    class FakeCtx:   # pools keyed like run.pool_key
        dataset = "resisc45"
        def __init__(self, pools): self.pools = pools
        def pool(self, st): return self.pools[run.pool_key(st)]
        def meta(self, st): X, Y, d = self.pool(st); return Y.numpy(), d, D.pool_sha1(X, Y, d)
    ctx = FakeCtx({"opt31+whu19": (X, Y, dom), "val": (X, Y, None)})
    good = {"resisc45__opt31+whu19": D.pool_sha1(X, Y, dom)[:10], "pnet__test": "deadbeef"}
    assert D.check_pools(ctx, good) == {"resisc45__opt31+whu19": ("ok", D.pool_sha1(X, Y, dom))}
    try: D.check_pools(ctx, {"resisc45__val": "0" * 40}); raise AssertionError("pool mismatch accepted")
    except RuntimeError as e: assert "resisc45__val" in str(e)
    assert D.check_pools(ctx, {"resisc45__val": "0" * 40}, strict=False)["resisc45__val"][0] == "MISMATCH"

# EXPECTED_POOL_SHA1 keys name real pools of the streams (pool keys as in run.pool_key), RV's pool is unchanged
keys = {f"resisc45__{run.pool_key(st)}" for st in S.STREAMS.values()}
assert set(D.EXPECTED_POOL_SHA1) <= keys, set(D.EXPECTED_POOL_SHA1) - keys
assert f"resisc45__{run.pool_key(S.STREAMS['RV'])}" == "resisc45__opt31+whu19"
assert all(D.EXPECTED_POOL_SHA1[k].startswith(p) for k, p in (("resisc45__test", "04f7de76cc"), ("resisc45__val", "ccba8465b4"),
           ("resisc45__ucm+pnet", "c6593673ff"), ("resisc45__opt31+whu19", "1c2b1eeb70"), ("resisc45__clrs+rsd46+rsicb", "0658e98169")))
# the stored pool metadata of the earlier runs, when available next to the repository, agree with EXPECTED_POOL_SHA1
_meta = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results_remote", "*", "runs", "_poolmeta", "poolmeta__*.npz"))
for p in _meta:
    k = os.path.basename(p)[len("poolmeta__"):-4]
    if k in D.EXPECTED_POOL_SHA1: assert run.read_poolmeta(p)[2] == D.EXPECTED_POOL_SHA1[k], p
print(f"pool SHA-1 = run.write_poolmeta formula; check_pools ok / mismatch; expected keys match pool keys "
      f"({len(_meta)} stored pool metadata files agree): ok")
print("test_data_pinning: all ok")
