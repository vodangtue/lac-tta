"""BN-recalibrated ResNet-50 checkpoint ("recal"), built ONCE and pinned.

  python scripts/build_recal.py --ckpt R50.pt --cache CACHE --out CK/source_resnet50_recal_from_<parent12>.pt   # build
  python scripts/build_recal.py --install CK/source_resnet50_recal_from_<parent12>.pt --ckpt R50.pt --cache CACHE  # restore

Build: run.Context(source="recal") re-estimates every BN running statistic on the clean RESISC45 training images
(run.recalibrate_bn) and writes <cache>/source_resnet50_recal_224.pt with its provenance record; the file is then copied
to --out, whose name carries the parent checkpoint's hash, with <out>.json (parent sha1, recal sha1, code hash). A second
build is refused: recalibration is not bit-reproducible across runs, so the pinned file is the one every recal run uses.
Install: copies the pinned file to the path run.Context reads and writes the provenance record that Context accepts
(fails if the recalibration code changed after the pinned build).
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run as RUN  # noqa: E402


def cache_path(cache, arch="resnet50"): return f"{cache}/source_{arch}_recal_224.pt"


def build(a):
    parent = RUN.file_hash(a.ckpt)
    if f"_from_{parent}" not in os.path.basename(a.out): raise SystemExit(f"--out must be named by the parent hash (..._from_{parent}.pt)")
    if os.path.exists(a.out): raise SystemExit(f"{a.out} exists: the recal checkpoint is built once (delete it deliberately to rebuild)")
    ctx = RUN.Context(a.cache, a.ckpt, a.workers, arch="resnet50", source="recal")
    src = cache_path(a.cache); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    shutil.copy(src, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    prov = dict(parent_ckpt=os.path.abspath(a.ckpt), parent_sha1=RUN.sha1_file(a.ckpt), recal_sha1=RUN.sha1_file(a.out),
                recal_sha1_12=RUN.file_hash(a.out), code=RUN.recal_code_hash(), context_ckpt_hash=ctx.ckpt_hash, built=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(prov, open(a.out + ".json", "w"), indent=1)
    print(f"recal checkpoint {a.out}: sha1 {prov['recal_sha1_12']} (parent {parent})", flush=True)


def install(a):
    prov = json.load(open(a.install + ".json"))
    if RUN.sha1_file(a.install) != prov["recal_sha1"]: raise SystemExit(f"{a.install}: content differs from its provenance record")
    if RUN.sha1_file(a.ckpt) != prov["parent_sha1"]: raise SystemExit(f"{a.ckpt} is not the parent of {a.install}")
    if prov["code"] != RUN.recal_code_hash():
        raise SystemExit("the recalibration code changed after the pinned build: the pinned recal checkpoint no longer matches the code")
    dst = cache_path(a.cache)
    if not (os.path.exists(dst) and RUN.sha1_file(dst) == prov["recal_sha1"]):
        shutil.copy(a.install, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    RUN._write_json(dict(base_ckpt_sha1=prov["parent_sha1"], code=prov["code"], recal_sha1=prov["recal_sha1"]), dst + ".meta.json")
    print(f"installed {a.install} -> {dst} (sha1 {prov['recal_sha1_12']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=None); ap.add_argument("--install", default=None); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.install: install(a)
    elif a.out: build(a)
    else: ap.error("--out (build) or --install")


if __name__ == "__main__":
    main()
