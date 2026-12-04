"""LAC: label-invariant affine codes for backpropagation-free test-time adaptation.

In every BN layer a target domain is modelled as a channel-wise affine map shared by all classes,
h_tgt = a * h_src + b, applied to class-conditional source moments E1[k] = E[h | k], E2[k] = E[h^2 | k].
For class proportions p the batch satisfies  mu_B = a m(p) + b,  var_B = a^2 V(p),  so
    a = sqrt(var_B / V(p)),   b = mu_B - a m(p)        (the affine code, clipped to [1/a_max, a_max]),
and the layer normalizes with the statistics the code implies for balanced classes: a mu_s + b and a^2 var_s.

One running code per layer is updated from the mean prediction; the output of each batch is normalized with a code
computed from an EM estimate of the batch's class proportions that is never stored (transient EM).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from lac import precision


def _amp(x):
    """float16 autocast on CUDA, unless the runner disabled it (lac.precision.fp32(), the float32 fallback)."""
    dev = x.device.type if isinstance(x, torch.Tensor) else x.type
    return torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda" and precision.amp_enabled())


# ------------------------------- class-conditional source moments -------------------------------
@torch.no_grad()
def class_stats(model, loader, num_classes, device, per_class=100, modules=None):
    """E1[k], E2[k] (per BN layer, shape K x C) of the BN inputs, from the first `per_class` training images of each class.
    Raises if any class has fewer than `per_class` images in the loader (no silent averaging over fewer images).
    `modules`: the normalization layers whose inputs are measured (default: every BatchNorm2d; e.g. the instance-aware
    BN layers of an IABN model, run.refcheck)."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)] if modules is None else list(modules); K = num_classes
    S1 = [torch.zeros(K, b.num_features if hasattr(b, "num_features") else b.num_channels, device=device, dtype=torch.float64) for b in bns]
    S2 = [torch.zeros_like(s) for s in S1]; cnt = torch.zeros(K, device=device, dtype=torch.float64); cur_y = [None]

    def hook(i):
        def f(mod, inp):
            x = inp[0].float(); y = cur_y[0]
            S1[i].index_add_(0, y, x.mean((2, 3)).double()); S2[i].index_add_(0, y, (x * x).mean((2, 3)).double())
        return f

    hs = [b.register_forward_pre_hook(hook(i)) for i, b in enumerate(bns)]
    model.eval()
    try:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            keep = cnt[y] < per_class
            if keep.sum() == 0:
                if bool((cnt >= per_class).all()): break
                continue
            x, y = x[keep], y[keep]
            order = torch.argsort(y, stable=True); x, y = x[order], y[order]
            rank = torch.zeros_like(y)
            for c in y.unique():
                idx = (y == c).nonzero().flatten(); rank[idx] = torch.arange(len(idx), device=y.device)
            ok = (cnt[y] + rank) < per_class; x, y = x[ok], y[ok]
            if len(y) == 0: continue
            cur_y[0] = y
            with _amp(device): model(x)
            cnt.index_add_(0, y, torch.ones_like(y, dtype=torch.float64))
    finally:
        for h in hs: h.remove()
    if not bool((cnt == per_class).all()):
        short = {int(k): int(cnt[k]) for k in (cnt != per_class).nonzero().flatten()[:10]}
        raise ValueError(f"class_stats: every class needs exactly {per_class} images; got (class: count) {short}")
    n = cnt[:, None]
    return [(s / n).float() for s in S1], [(s / n).float() for s in S2]


# ------------------------------- LAC layer -------------------------------
class _Ctl:   # shared state of all LAC layers during one forward pass
    mode, p, eta, amax = "stored", None, 1.0, 2.0


class LACBN(nn.Module):
    """Drop-in replacement for BatchNorm2d (inference only)."""
    def __init__(self, bn, E1, E2, ctl):
        super().__init__()
        self.register_buffer("E1", E1.clone()); self.register_buffer("E2", E2.clone())
        mu = E1.mean(0); var = (E2.mean(0) - mu ** 2).clamp_min(1e-5)      # source statistics under balanced classes
        self.register_buffer("mu_s", mu); self.register_buffer("var_s", var)
        self.register_buffer("a", torch.ones_like(mu)); self.register_buffer("b", torch.zeros_like(mu))   # stored code
        self.weight, self.bias, self.eps, self.ctl, self.last = bn.weight, bn.bias, bn.eps, ctl, None

    def batch_code(self, x):
        # float32 throughout (autocast off): under float16 autocast the matmuls p @ E would run in half precision and
        # V = p @ E2 - m^2 would lose its digits to cancellation.
        with torch.autocast(device_type=x.device.type, enabled=False):
            bv, bm = torch.var_mean(x.float(), dim=[0, 2, 3], unbiased=False)
            p, amax = self.ctl.p.float(), self.ctl.amax
            # V is floored at 5% of the balanced source variance (one-class batches can have a tiny V(p)); a is clipped
            # before b is computed. When the floor or the clip is active, the code is no longer exactly label-invariant.
            m = p @ self.E1.float(); V = (p @ self.E2.float() - m ** 2).clamp_min(0.05 * self.var_s.float())
            a = ((bv + self.eps) / (V + self.eps)).sqrt().clamp(1.0 / amax, amax)
            return a, bm - a * m

    def forward(self, x):
        if self.ctl.mode == "stored":
            a, b = self.a, self.b
        else:   # "batch": compute the batch code, normalize with the stored code moved by a step eta towards it
            aB, bB = self.batch_code(x); self.last = (aB, bB); eta = self.ctl.eta
            a = (1 - eta) * self.a + eta * aB; b = (1 - eta) * self.b + eta * bB
        return F.batch_norm(x, (a * self.mu_s + b).float(), (a * a * self.var_s).float(), self.weight, self.bias, False, 0.0, self.eps)


def _replace_bns(model, factory):
    names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    for i, n in enumerate(names):
        parent, _, child = n.rpartition(".")
        mod = model.get_submodule(parent) if parent else model
        setattr(mod, child, factory(getattr(mod, child), i))
    return model


def em_proportions(q, alpha=4.0, iters=10):
    """Saerens EM estimate of the class proportions of a batch with softmax outputs q (B x K), Dirichlet shrinkage alpha."""
    K = q.shape[1]; u = torch.full((K,), 1.0 / K, device=q.device); prior = u.clone()
    for _ in range(iters):
        post = q * (prior / u); post = post / post.sum(1, keepdim=True); prior = post.mean(0)
        if alpha > 0: prior = (prior * len(q) + alpha / K) / (len(q) + alpha)
    return prior


def prior_correction(p):
    """Re-weight predictions by the batch's estimated label prior with additive smoothing (as in ROID)."""
    pr = p.mean(0); smooth = max(1 / p.shape[0], 1 / p.shape[1]) / torch.max(pr)
    return p * ((pr + smooth) / (1 + smooth * p.shape[1]))


# ------------------------------- method -------------------------------
class LAC:
    """Test-time adapter. Call it on each test batch (images in [0, 1]); returns log-probabilities.

    Per batch: (1) predictions q under the stored codes; (2) state pass: batch codes from the state proportions,
    normalization with the stored code moved by eta towards them, stored codes updated; (3) output pass: codes from the
    output proportions (eta = 1, clip amax_out), never stored. Defaults are the final configuration of the paper.

    state_p / out_p: class proportions for the state and output passes, "mean" (mean of q), "em" (Saerens EM with
      Dirichlet shrinkage alpha) or "uniform"; the state proportions are mixed with the uniform distribution by weight w.
      out_p="state" skips the output pass and returns the prediction of the state pass.
    amax: clip of the scale a in the state pass; prior: output prior correction (as in ROID).
    """
    def __init__(self, source_model, E1, E2, state_p="mean", out_p="em", w=1.0, amax=2.0, amax_out=4.0, alpha=4.0,
                 em_iters=10, prior=True, n0=4, eta_lo=0.1):
        bad = [f"{k}={v!r}" for k, v, ok in (
            ("state_p", state_p, state_p in ("mean", "em", "uniform")), ("out_p", out_p, out_p in ("mean", "em", "uniform", "state")),
            ("amax", amax, amax >= 1), ("amax_out", amax_out, amax_out >= 1), ("w", w, 0 <= w <= 1), ("alpha", alpha, alpha >= 0),
            ("em_iters", em_iters, int(em_iters) == em_iters and em_iters >= 1), ("n0", n0, int(n0) == n0 and n0 >= 0),
            ("eta_lo", eta_lo, 0 < eta_lo <= 1)) if not ok]
        if bad: raise ValueError("invalid LAC option(s): " + ", ".join(bad))
        self.ctl = _Ctl()
        self.model = _replace_bns(copy.deepcopy(source_model), lambda bn, i: LACBN(bn, E1[i], E2[i], self.ctl)).eval()
        self.bns = [m for m in self.model.modules() if isinstance(m, LACBN)]
        self.state_p, self.out_p, self.w, self.amax, self.amax_out = state_p, out_p, w, amax, amax_out
        self.alpha, self.em_iters, self.prior, self.n0, self.eta_lo, self.n = alpha, int(em_iters), prior, int(n0), eta_lo, 0

    def _forward(self, x):
        with _amp(x):
            return self.model(x).float().softmax(1)

    def _props(self, kind, q):
        K = q.shape[1]; u = torch.full((K,), 1.0 / K, device=q.device)
        if kind == "uniform": return u
        return q.mean(0) if kind == "mean" else em_proportions(q, self.alpha, self.em_iters)

    @torch.no_grad()
    def __call__(self, x):
        c = self.ctl
        c.mode = "stored"; q = self._forward(x)                                   # 1) predictions under the stored codes
        u = torch.full((q.shape[1],), 1.0 / q.shape[1], device=q.device)
        eta = max(self.eta_lo, 1.0 / (self.n0 + self.n + 1))
        c.mode, c.p, c.eta, c.amax = "batch", self.w * self._props(self.state_p, q) + (1 - self.w) * u, eta, self.amax
        p = self._forward(x)                                                       # 2) state pass
        state = [l.last for l in self.bns]
        if self.out_p != "state":                                                  # 3) output pass, not stored
            c.p, c.eta, c.amax = self._props(self.out_p, q), 1.0, self.amax_out
            p = self._forward(x)
        for l, (aB, bB) in zip(self.bns, state):                                   # update the stored codes
            l.a = (1 - eta) * l.a + eta * aB; l.b = (1 - eta) * l.b + eta * bB
        self.n += 1; c.mode = "stored"
        if self.prior: p = prior_correction(p)
        p = p.clamp_min(1e-12); return (p / p.sum(1, keepdim=True)).log()


class SourceRef(LAC):
    """No adaptation: the source model with LAC's reference statistics (identity codes, a = 1, b = 0), i.e. BN statistics
    recomputed from the class-conditional moments under balanced classes instead of the checkpoint's running statistics."""
    @torch.no_grad()
    def __call__(self, x):
        self.ctl.mode = "stored"; return self._forward(x).clamp_min(1e-12).log()


# ------------------------------- baselines -------------------------------
class Source:
    def __init__(self, model): self.model = copy.deepcopy(model).eval()
    @torch.no_grad()
    def __call__(self, x):
        with _amp(x):
            return self.model(x).float()


class BNAdapt(Source):
    """Normalize with the statistics of the current test batch."""
    def __init__(self, model):
        self.model = copy.deepcopy(model).train().requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d): m.track_running_stats = False; m.running_mean = None; m.running_var = None
