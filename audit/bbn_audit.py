"""Balanced BN audit: the research-code implementation (`bbn`, used for the paper's table) vs. the official TRIBE V5 rule
and order (`bbn_v5`, lac/bbn_v5.py), BN-Adapt and Source, on the first batches of S1 (seed 0, the stream where the table
reports ~97% error). Per window of 25 batches: error and the share of the most frequent predicted class (collapse).
  python audit/bbn_audit.py --cache CACHE --ckpt CKPT [--out DIR] [--spec source bn bbn bbn_v5] [--stream S1] [--batches 150]
-> <out>/bbn_audit.json (--out DIR; a path ending in .json is used as is)."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run as RUN


def out_path(out, name):
    """--out DIR -> DIR/<name>.json; a path ending in .json is used as is (earlier usage)."""
    p = out if out.endswith(".json") else os.path.join(out, f"{name}.json")
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache"); ap.add_argument("--ckpt"); ap.add_argument("--out", default="audit/bbn_audit.json")
    ap.add_argument("--spec", nargs="+", default=["source", "bn", "bbn", "bbn_v5"])
    ap.add_argument("--stream", default="S1"); ap.add_argument("--batches", type=int, default=150); ap.add_argument("--win", type=int, default=25)
    a = ap.parse_args(); ctx = RUN.Context(a.cache, a.ckpt, 2); st = RUN.STREAMS[a.stream]
    X, Y, dom = ctx.pool(st); labels = Y.numpy(); xs = []
    for k, (r, d, b, idx, bseed, iseeds) in enumerate(RUN.batches_with_seeds(st, labels, 0, dom)):
        idx = torch.as_tensor(idx); x = X[idx].to(ctx.dev).float() / 255
        x = RUN.corrupt(x, d, st.severity, bseed) if iseeds is None else RUN.corrupt_images(x, d, st.severity, iseeds)
        xs.append((x, Y[idx].to(ctx.dev), d))
        if k + 1 >= a.batches: break
    res = {}
    for spec in [RUN.canonical_spec(s) for s in a.spec]:
        RUN.set_seed(0); m = RUN.make_method(spec, ctx.src, ctx.cstats, ctx); rows = []
        for i in range(0, len(xs), a.win):
            c = n = 0; top = []
            for x, y, d in xs[i:i + a.win]:
                p = m(x).argmax(1); c += int((p == y).sum()); n += len(y); top.append(float(torch.bincount(p).max()) / len(p))
            rows.append(dict(batches=f"{i}-{i + len(xs[i:i + a.win]) - 1}", domain=xs[i][2], err=100 * (1 - c / n), top_class_share=sum(top) / len(top)))
        res[spec] = rows; print(spec, json.dumps(rows), flush=True)
    json.dump(res, open(out_path(a.out, "bbn_audit"), "w"), indent=1)


if __name__ == "__main__":
    main()
