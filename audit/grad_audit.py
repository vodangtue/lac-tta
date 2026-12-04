"""Audit of TENT / EATA / SAR (validation-selected SGD lr 1e-4) on the first batches of real test streams: do the BN affine
parameters receive gradients and change, how many samples does EATA accept, does SAR reset, and how often do their
predictions agree with BN-Adapt on the same batches?  Writes <out>/grad_audit.json (--out DIR; a path ending in .json is
used as is). --spec: the TENT / EATA / SAR configurations to audit (canonical specs, e.g. the selected ones; default: the
defaults); each result records its spec.
  python audit/grad_audit.py --cache CACHE --ckpt CKPT [--out DIR] [--spec tent:... eata:... sar:...] [--streams S4 X3] [--batches 60]"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run as RUN
from lac import extra_baselines as XB
from lac.streams import batches


def out_path(out, name):
    """--out DIR -> DIR/<name>.json; a path ending in .json is used as is (earlier usage)."""
    p = out if out.endswith(".json") else os.path.join(out, f"{name}.json")
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache"); ap.add_argument("--ckpt"); ap.add_argument("--out", default="audit/grad_audit.json")
    ap.add_argument("--spec", nargs="*", default=["tent", "eata", "sar"])
    ap.add_argument("--streams", nargs="+", default=["S4", "X3"]); ap.add_argument("--batches", type=int, default=60)
    a = ap.parse_args(); ctx = RUN.Context(a.cache, a.ckpt, 2); res = {}
    for sname in a.streams:
        st = RUN.STREAMS[sname]; xs = []
        X, Y, dom = ctx.pool(st); labels = Y.numpy()
        for k, (r, d, b, idx, bseed, iseeds) in enumerate(RUN.batches_with_seeds(st, labels, 0, dom)):   # as in run.run_one, seed 0
            idx = torch.as_tensor(idx); x = X[idx].to(ctx.dev).float() / 255
            x = RUN.corrupt(x, d, st.severity, bseed) if iseeds is None else RUN.corrupt_images(x, d, st.severity, iseeds)
            xs.append((x.cpu(), Y[idx]))
            if k + 1 >= a.batches: break
        torch.manual_seed(0); RUN.set_seed(0)
        K = ctx.src[1].fc.out_features
        bn = RUN.make_method("bn", ctx.src, ctx.cstats, ctx)
        specs = {RUN.canonical_spec(s).partition(":")[0]: RUN.canonical_spec(s) for s in a.spec}
        ms = {f: RUN.make_method(s, ctx.src, ctx.cstats, ctx) for f, s in specs.items()}
        p0 = {k: [p.detach().clone() for p in m.params] for k, m in ms.items()}
        out = {k: dict(agree_bn=0, n=0, correct=0, accepted=0, grad_nonzero_steps=0) for k in ms}
        nb = dict(correct=0, n=0)
        for x, y in xs:
            x, y = x.to(ctx.dev), y.to(ctx.dev)
            pb = bn(x).argmax(1); nb["correct"] += int((pb == y).sum()); nb["n"] += len(y)
            for k, m in ms.items():
                before = [p.detach().clone() for p in m.params]
                if k == "eata":
                    with torch.no_grad(), XB._amp(x): o = m.model(x).float()
                    ent = XB.softmax_entropy(o); out[k]["accepted"] += int((ent < m.e_margin).sum())
                pk = m(x).argmax(1)
                moved = any(not torch.equal(b, p) for b, p in zip(before, m.params))
                out[k]["grad_nonzero_steps"] += int(moved)
                out[k]["agree_bn"] += int((pk == pb).sum()); out[k]["correct"] += int((pk == y).sum()); out[k]["n"] += len(y)
        for k, m in ms.items():
            num = sum(float((p - q).norm()) ** 2 for p, q in zip(m.params, p0[k])) ** 0.5
            den = sum(float(q.norm()) ** 2 for q in p0[k]) ** 0.5
            o = out[k]; o.update(rel_param_change=num / den, agree_bn=o["agree_bn"] / o["n"], err=100 * (1 - o["correct"] / o["n"]),
                                 steps_with_update=o.pop("grad_nonzero_steps"), batches=len(xs))
            if k == "sar": o["resets"] = m.n_resets
            if k == "eata": o["accepted_frac"] = o.pop("accepted") / o["n"]
            else: o.pop("accepted")
            o.pop("correct"); o["spec"] = specs[k]
        out["bn"] = dict(err=100 * (1 - nb["correct"] / nb["n"]))
        res[sname] = out; print(sname, json.dumps(out, indent=1), flush=True)
    json.dump(res, open(out_path(a.out, "grad_audit"), "w"), indent=1)


if __name__ == "__main__":
    main()
