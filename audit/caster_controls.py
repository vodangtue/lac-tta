"""Controlled check of our CASTER implementation (lac.baselines.CASTER, certificate threshold tau = 0.8 as in the paper's runs)
on synthetic Gaussian features, CPU, deterministic:
  positive control: a class-shared positive affine shift of the features, i.i.d. batches drawn uniformly over the
                    classes (CASTER's assumptions hold) -> the gate should accept and transport should recover most of
                    the source accuracy;
  negative control: class-specific shifts (each class moves differently; the assumption is violated) -> the gate should
                    reject most batches;
  correlated batches: the positive-control shift, but each batch holds two classes (the composition differs from the
                    source, as on the paper's class-sorted streams).
Settings:
  small:  K = 6,  d = 16,  k_max = K - 1 (5),     batch 64 (the original control);
  paper:  K = 45, d = 128, k_max = 64 (k0 = min(64, K - 1) = 44 LDA directions), batch 16 and 64. CASTER uses
          k = min(44, B - 1) directions (15 at B = 16, 44 at B = 64) and the full map of Eq. 3 only if B >= 2k; here (as on
          the paper's streams) B < 2k at both batch sizes, so the diagonal-map fallback is what is exercised.
  Class means are N(0, s^2 I) with s = 1.2 sqrt(16 / d), so the expected distance between two class means is the same
  in both settings; the class-specific shifts of the negative control are scaled the same way. Within-class covariance
  0.6 I + a random low-rank-ish term; 600 source samples per class (small) / 200 (paper); frozen linear head fitted by
  least squares on the source samples.
Reports, per setting and control: gate acceptance rate, mean certificate ratio r / gamma_s of the batches on which the
certificate was evaluated, number of LDA directions k used and the map (full / diagonal), and the errors (%) of the
frozen head, of transport without the gate, and of CASTER with the gate.
  python audit/caster_controls.py [--out DIR] [--spec caster:tau=...]   (default: writes audit/caster_controls.json)
--spec: the CASTER configuration of the tables (its tau is used; default: CASTER's default spec); --out DIR writes
DIR/caster_controls.json (a path ending in .json is used as is). The spec is recorded under "_spec"."""
import json, math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lac import baselines as BL

BL.penultimate = lambda model, x: x                                  # features are the inputs in this synthetic check


def run_setting(K, d, k_max, B, n_src, n_batches=40, seed=0, tau=0.8):
    torch.manual_seed(seed)
    s = 1.2 * math.sqrt(16 / d)
    means = torch.randn(K, d) * s
    cov_c = torch.stack([torch.eye(d) * 0.6 + 0.1 * (lambda q: q @ q.T)(torch.randn(d, d) / d ** 0.5) for _ in range(K)])
    Lc = torch.linalg.cholesky(cov_c)

    def sample(cls):   # global random state, so that the small setting reproduces the earlier control exactly
        z = torch.randn(len(cls), d)
        return means[cls] + torch.einsum("bij,bj->bi", Lc[cls], z)

    Ys = torch.arange(K).repeat_interleave(n_src); Hs = sample(Ys)
    Xa = torch.cat([Hs, torch.ones(len(Hs), 1)], 1)
    W = torch.linalg.lstsq(Xa, torch.nn.functional.one_hot(Ys, K).float()).solution          # frozen linear head
    stats = BL.caster_stats(None, [(Hs, Ys)], K, torch.device("cpu"), k_max=k_max)
    k0 = stats["U"].shape[1]; k = min(k0, B - 1)

    class SynthCASTER(BL.CASTER):
        def _features(self, x): return x.float(), torch.cat([x, torch.ones(len(x), 1)], 1) @ W

    A_shift = torch.diag(torch.rand(d) * 2.2 + 0.3); b_shift = torch.randn(d) * 3.0          # class-shared positive affine map
    class_shift = torch.randn(K, d) * 1.5 * math.sqrt(16 / d)                                 # class-specific shifts

    def batches(kind):
        g = torch.Generator().manual_seed(seed + {"positive": 1, "negative": 2, "correlated": 3}[kind])
        for _ in range(n_batches):
            if kind == "correlated": cls = torch.randint(0, K, (2,), generator=g)[torch.randint(0, 2, (B,), generator=g)]
            else: cls = torch.randint(0, K, (B,), generator=g)
            h = sample(cls)
            h = h @ A_shift.T + b_shift if kind != "negative" else h + class_shift[cls]
            yield h, cls

    src_err = 100 * float(((Xa @ W).argmax(1) != Ys).float().mean())
    out = dict(config=dict(K=K, d=d, k_max=k_max, k0=k0, batch=B, k_used=k, map="full" if B >= 2 * k else "diagonal",
                           n_src_per_class=n_src, n_batches=n_batches, tau=tau, source_head_error=src_err))
    for kind in ("positive", "negative", "correlated"):
        gated, ungated = SynthCASTER(torch.nn.Identity(), stats, gate=True, tau=tau), SynthCASTER(torch.nn.Identity(), stats, gate=False)
        ratios = []
        err = dict(head=0, transport_no_gate=0, caster_gate=0); n = 0
        for h, y in batches(kind):
            head = (torch.cat([h, torch.ones(len(h), 1)], 1) @ W).argmax(1)
            err["head"] += int((head != y).sum()); err["transport_no_gate"] += int((ungated(h).argmax(1) != y).sum())
            err["caster_gate"] += int((gated(h).argmax(1) != y).sum()); n += len(y)
            if gated.last_ratio is not None: ratios.append(gated.last_ratio)
        out[kind] = dict(accept_rate=gated.n_accept / gated.n, certified_batches=len(ratios),
                         mean_cert_ratio=(sum(ratios) / len(ratios)) if ratios else None, **{kk: 100 * v / n for kk, v in err.items()})
    return out


if __name__ == "__main__":
    import argparse
    import run as RUN
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "caster_controls.json"))
    ap.add_argument("--spec", nargs="*", default=["caster"])
    a = ap.parse_args()
    spec = RUN.canonical_spec(a.spec[0] if a.spec else "caster"); name, kw = RUN.parse_spec(spec)
    if name != "caster": raise SystemExit(f"--spec must be a CASTER spec, got {spec}")
    tau = float(kw.get("tau", RUN.BL.CASTER.__init__.__defaults__[1]))
    res = {"_spec": spec}
    for name, kw in (("small_K6_d16_B64", dict(K=6, d=16, k_max=5, B=64, n_src=600)),
                     ("paper_K45_d128_B16", dict(K=45, d=128, k_max=64, B=16, n_src=200)),
                     ("paper_K45_d128_B64", dict(K=45, d=128, k_max=64, B=64, n_src=200))):
        res[name] = run_setting(**kw, tau=tau)
        print(name, json.dumps(res[name]), flush=True)
    out = a.out if a.out.endswith(".json") else os.path.join(a.out, "caster_controls.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(res, open(out, "w"), indent=1)
