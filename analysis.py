"""Mechanism checks requested in review (no adaptation, frozen source model).

1. Label invariance of the codes. For a fixed domain, compute the batch code of every batch (eta = 1, amax = 4) with
   class proportions p = oracle (true labels), mean prediction, EM, or uniform (uniform = plain BN statistics up to the
   affine reparametrization). Report the spread of the codes across batches (std of log a and of b / sigma_s, averaged
   over channels) for class-sorted and i.i.d. batches. Invariance means: sorted spread close to i.i.d. spread.
   Also reports how often the variance floor V(p) >= 0.05 var_s is active.
2. Affine residual. Per corruption, the class-conditional moments of the BN inputs of the source model on the RESISC45
   test images are compared with the source moments (training images): per channel, the class means are regressed on
   the source class means (target = a * source + b); reported: 1 - R^2 of that fit, and the relative error of the
   class variances under a^2 * source variance; also with a >= 0 and the fraction of channels with a < 0. "clean" measures
   the sampling floor (test vs. train images). This checks the model on the frozen source network's features; during
   adaptation LAC changes the inputs of later layers, which this check does not cover.

  python analysis.py --cache cache --out analysis/resnet50_seed0 --arch resnet50 --ckpt CKPT --seed 0

--seed k selects the images of the code-spread check (rng seed k) and the corruption realizations of both checks
(seed offset k * SEED_STRIDE); k = 0 reproduces the single-seed analysis. The paper's tab_mech averages seeds 0-2.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import run as RUN

SEED_STRIDE = 1_000_003
from lac.corruptions import TEST_CORRUPTIONS, corrupt
from lac.method import LAC, LACBN, em_proportions



@torch.no_grad()
def code_spread(ctx, domains, bs=64, n_batches=60, seed=0):
    X, Y, _ = ctx.pool(RUN.STREAMS["S1"]); X, Y = X.to(ctx.dev), Y.to(ctx.dev); rows = []
    lac = LAC(ctx.src, *ctx.cstats); bns = lac.bns
    L = [0, len(bns) // 4, len(bns) // 2, 3 * len(bns) // 4, len(bns) - 1]
    rng = np.random.default_rng(seed); labels = Y.cpu().numpy()
    nb = min(n_batches, len(labels) // bs); base = rng.choice(len(labels), bs * nb, replace=False)   # same images for both orders
    for dom in domains:
        Xc = torch.empty((len(base),) + tuple(X.shape[1:]), dtype=torch.uint8, device=ctx.dev)   # each image corrupted once,
        for c in range(0, len(base), 64):                                                        # identical in both orders
            xx = X[torch.as_tensor(base[c:c + 64], device=ctx.dev)].float() / 255
            if dom != "clean": xx = corrupt(xx, dom, 5, 1000 + c + SEED_STRIDE * seed)
            Xc[c:c + 64] = (xx * 255).round().to(torch.uint8)
        pos = {v: i for i, v in enumerate(base)}
        for order in ("sorted", "iid"):
            idx = base[np.argsort(labels[base], kind="stable")] if order == "sorted" else base
            codes = {k: {l: [] for l in L} for k in ("oracle", "mean", "em", "uniform")}; floor = {l: [] for l in L}
            # same-input test: one forward pass in a fixed regime; at each layer the codes of all four p are computed
            # from the same layer input, so differences between p are due to the estimator alone
            same = {(r, k): {l: [] for l in L} for r in ("oracle", "uniform") for k in codes}; cur = {}
            def hook(l):
                def f(mod, inp):
                    if not cur: return
                    keep = mod.ctl.p
                    for k, p in cur["props"].items():
                        mod.ctl.p = p; a_, b_ = mod.batch_code(inp[0])
                        same[(cur["regime"], k)][l].append(torch.stack([a_.log(), b_ / mod.var_s.sqrt()]).float().cpu())
                    mod.ctl.p = keep
                return f
            hs = [bns[l].register_forward_pre_hook(hook(l)) for l in L]
            for b in range(nb):
                ii = torch.as_tensor(idx[b * bs:(b + 1) * bs], device=ctx.dev)
                x = Xc[torch.as_tensor([pos[v] for v in idx[b * bs:(b + 1) * bs]], device=ctx.dev)].float() / 255
                lac.ctl.mode = "stored"; q = lac._forward(x); K = q.shape[1]
                props = dict(oracle=torch.bincount(Y[ii], minlength=K).float() / len(ii), mean=q.mean(0),
                             em=em_proportions(q), uniform=torch.full((K,), 1.0 / K, device=q.device))
                for r in ("oracle", "uniform"):
                    cur.update(props=props, regime=r); lac.ctl.mode, lac.ctl.p, lac.ctl.eta, lac.ctl.amax = "batch", props[r], 1.0, 4.0
                    lac._forward(x); cur.clear()
                for k, p in props.items():
                    lac.ctl.mode, lac.ctl.p, lac.ctl.eta, lac.ctl.amax = "batch", p, 1.0, 4.0; lac._forward(x)
                    for l in L:
                        a, bb = bns[l].last; codes[k][l].append(torch.stack([a.log(), bb / bns[l].var_s.sqrt()]).float().cpu())
                        if k == "oracle":
                            m = p @ bns[l].E1; V = p @ bns[l].E2 - m ** 2; floor[l].append((V < 0.05 * bns[l].var_s).float().mean().item())
            for h_ in hs: h_.remove()
            for k in codes:
                for l in L:
                    C = torch.stack(codes[k][l])            # batches x 2 x channels
                    rows.append(dict(domain=dom, order=order, bs=bs, inputs="own", p=k, layer=l, std_log_a=C[:, 0].std(0).mean().item(),
                                     std_b=C[:, 1].std(0).mean().item(), floor_active=np.mean(floor[l]) if k == "oracle" else np.nan))
            for (r, k), D in same.items():
                for l in L:
                    C = torch.stack(D[l])
                    rows.append(dict(domain=dom, order=order, bs=bs, inputs=r, p=k, layer=l, std_log_a=C[:, 0].std(0).mean().item(),
                                     std_b=C[:, 1].std(0).mean().item(), floor_active=np.nan))
            print(f"[codes] bs{bs} {dom} {order} done", flush=True)
    return pd.DataFrame(rows)


@torch.no_grad()
def affine_residual(ctx, domains, bs=128, seed=0):
    X, Y, _ = ctx.pool(RUN.STREAMS["S1"]); X, Y = X.to(ctx.dev), Y.to(ctx.dev); K = len(ctx.names); E1, E2 = ctx.cstats
    bns = [m for m in ctx.src.modules() if isinstance(m, nn.BatchNorm2d)]
    L = [0, len(bns) // 4, len(bns) // 2, 3 * len(bns) // 4, len(bns) - 1]; rows = []
    for dom in domains:
        S1 = {l: torch.zeros(K, bns[l].num_features, device=ctx.dev, dtype=torch.float64) for l in L}
        S2 = {l: torch.zeros_like(S1[l]) for l in L}; cnt = torch.zeros(K, device=ctx.dev, dtype=torch.float64); cur = [None]
        def hook(l):
            def f(mod, inp):
                h = inp[0].float(); S1[l].index_add_(0, cur[0], h.mean((2, 3)).double()); S2[l].index_add_(0, cur[0], (h * h).mean((2, 3)).double())
            return f
        hs = [bns[l].register_forward_pre_hook(hook(l)) for l in L]
        try:
            for b in range(0, len(Y), bs):
                ii = torch.arange(b, min(b + bs, len(Y)), device=ctx.dev); x = X[ii].float() / 255
                if dom != "clean": x = corrupt(x, dom, 5, 2000 + b + SEED_STRIDE * seed)
                cur[0] = Y[ii]
                with torch.autocast(device_type=ctx.dev.type, dtype=torch.float16, enabled=ctx.dev.type == "cuda"): ctx.src(x)
                cnt.index_add_(0, Y[ii], torch.ones(len(ii), device=ctx.dev, dtype=torch.float64))
        finally:
            for h in hs: h.remove()
        ok = cnt > 0
        for l in L:
            mt = (S1[l] / cnt.clamp_min(1)[:, None])[ok]; vt = (S2[l] / cnt.clamp_min(1)[:, None])[ok] - mt ** 2
            ms = E1[l][ok].double(); vs = (E2[l][ok].double() - ms ** 2).clamp_min(1e-8)
            mc, sc = ms - ms.mean(0), mt - mt.mean(0)                       # per-channel least squares over classes
            a = (mc * sc).sum(0) / (mc * mc).sum(0).clamp_min(1e-12); res = sc - a * mc
            r2 = 1 - (res ** 2).sum(0) / (sc ** 2).sum(0).clamp_min(1e-12)
            vres = ((vt - a ** 2 * vs).norm(dim=0) / vt.norm(dim=0).clamp_min(1e-12))
            ap_ = a.clamp_min(0); r2p = 1 - ((sc - ap_ * mc) ** 2).sum(0) / (sc ** 2).sum(0).clamp_min(1e-12)   # LAC needs a > 0
            rows.append(dict(domain=dom, layer=l, one_minus_r2_median=float((1 - r2).median()), one_minus_r2_pos_median=float((1 - r2p).median()),
                             neg_scale_frac=float((a < 0).double().mean()), var_rel_err_median=float(vres.median())))
        print(f"[affine] {dom} done", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache"); ap.add_argument("--ckpt", default=None); ap.add_argument("--out", default="analysis")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ctx = RUN.Context(a.cache, a.ckpt, a.workers, arch=a.arch)
    A = affine_residual(ctx, ["clean"] + TEST_CORRUPTIONS, seed=a.seed)
    A.insert(0, "seed", a.seed); A.insert(0, "arch", a.arch); A.insert(0, "ckpt_hash", ctx.ckpt_hash)
    A.to_csv(f"{a.out}/affine_residual.csv", index=False)
    C = pd.concat([code_spread(ctx, ["clean", "haze", "gaussian_noise", "low_resolution"], bs=bs, n_batches=60 * 64 // bs, seed=a.seed) for bs in (64, 16)])
    C.insert(0, "seed", a.seed); C.insert(0, "arch", a.arch); C.insert(0, "ckpt_hash", ctx.ckpt_hash)
    C.to_csv(f"{a.out}/code_spread.csv", index=False)
    pd.set_option("display.width", 200)
    txt = ["# Affine residual (median over channels)", A.pivot_table(index="domain", columns="layer", values="one_minus_r2_median").round(3).to_string(),
           "", "# with a >= 0 (as LAC requires)", A.pivot_table(index="domain", columns="layer", values="one_minus_r2_pos_median").round(3).to_string(),
           "", "# fraction of channels with a negative fitted scale", A.pivot_table(index="domain", columns="layer", values="neg_scale_frac").round(3).to_string(),
           "", A.pivot_table(index="domain", columns="layer", values="var_rel_err_median").round(3).to_string(),
           "", "# Code spread across batches (mean over channels of std log a); inputs = own: each p normalizes the network itself;",
           "# inputs = oracle / uniform: one pass in that regime, all p evaluated on the same layer inputs (isolates the estimator)",
           C.pivot_table(index=["inputs", "bs", "domain", "p"], columns=["order", "layer"], values="std_log_a").round(3).to_string(),
           "", "# std of b / sigma_s", C.pivot_table(index=["inputs", "bs", "domain", "p"], columns=["order", "layer"], values="std_b").round(3).to_string(),
           "", "# fraction of channels with the variance floor active (oracle p)",
           C[(C.p == "oracle") & (C.inputs == "own")].pivot_table(index=["bs", "domain", "order"], columns="layer", values="floor_active").round(3).to_string()]
    open(f"{a.out}/ANALYSIS.md", "w").write("\n".join(txt)); print("\n".join(txt))


if __name__ == "__main__":
    main()
