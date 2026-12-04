"""Diagnostic adapters (never part of a deployable ranking).

OracleLAC  LAC with the true class proportions of each batch in the state pass, the output pass, or both
           (bincount(y) / B, given by the runner through set_labels only for these methods); everything else
           (clip, momentum, passes, prior correction) unchanged. A conditional diagnostic, not an accuracy bound.
EMABN      component control: BN whose running mean / variance start from the checkpoint and move towards the batch
           statistics once per batch with the same step size as LAC's stored code (eta = max(0.1, 1/(n0 + n + 1)));
           one pass, weights fixed; optional LAC output prior correction. Not compute-matched to LAC by definition.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from lac.method import LAC, prior_correction, _replace_bns, _amp


class OracleLAC(LAC):
    def __init__(self, source_model, E1, E2, oracle="both", **kw):
        assert oracle in ("state", "out", "both"); super().__init__(source_model, E1, E2, **kw)
        self.oracle, self._y = oracle, None

    def set_labels(self, y):                  # called by the runner before each batch, only for diagnostic methods
        self._y = y

    def _props(self, kind, q):
        if kind == "oracle":
            return torch.bincount(self._y, minlength=q.shape[1]).float().to(q.device) / self._y.numel()
        return super()._props(kind, q)

    def __call__(self, x):
        assert self._y is not None and self._y.numel() == x.shape[0], "oracle method without labels for this batch"
        sp, op = self.state_p, self.out_p
        if self.oracle in ("state", "both"): self.state_p = "oracle"
        if self.oracle in ("out", "both"): self.out_p = "oracle"
        try: return super().__call__(x)
        finally: self.state_p, self.out_p, self._y = sp, op, None


class _EMABN2d(nn.Module):
    def __init__(self, bn, ctl):
        super().__init__()
        self.weight, self.bias, self.eps, self.ctl = bn.weight, bn.bias, bn.eps, ctl
        self.register_buffer("rm", bn.running_mean.clone().float()); self.register_buffer("rv", bn.running_var.clone().float())

    def forward(self, x):
        v, m = torch.var_mean(x.float(), dim=[0, 2, 3], unbiased=False)       # biased batch variance, as in BN-Adapt
        e = self.ctl["eta"]; self.rm = (1 - e) * self.rm + e * m; self.rv = (1 - e) * self.rv + e * v
        return F.batch_norm(x, self.rm, self.rv, self.weight, self.bias, False, 0.0, self.eps)


class EMABN:
    def __init__(self, model, prior=False, n0=4, eta_lo=0.1):
        self.ctl = {"eta": 1.0}
        self.model = _replace_bns(copy.deepcopy(model), lambda bn, i: _EMABN2d(bn, self.ctl)).eval()
        self.prior, self.n0, self.eta_lo, self.n = bool(prior), int(n0), eta_lo, 0

    @torch.no_grad()
    def __call__(self, x):
        self.ctl["eta"] = max(self.eta_lo, 1.0 / (self.n0 + self.n + 1)); self.n += 1
        with _amp(x):
            p = self.model(x).float().softmax(1)
        if self.prior: p = prior_correction(p)
        p = p.clamp_min(1e-12); return (p / p.sum(1, keepdim=True)).log()


class LoggedLAC(LAC):
    """LAC with identical outputs that records, per batch and averaged over BN layers (needs the true labels, given
    through set_labels): for the state pass and the output pass, the distance of the batch code from the code that the
    true class proportions would give on the same layer input (|log a - log a*| and |b - b*| / source std), and the
    fraction of channels at the clip; and the size of the persistent (stored) code after the update (|log a|, |b| / std).
    """
    def __init__(self, source_model, E1, E2, **kw):
        super().__init__(source_model, E1, E2, **kw); self._y, self.diag, self._acc = None, {}, None
        for l in self.bns: l.batch_code = self._wrap(l)

    def set_labels(self, y): self._y = y

    def _wrap(self, l):
        orig = l.batch_code
        def f(x):
            a, b = orig(x)
            if self._acc is not None:
                p, amax = l.ctl.p, l.ctl.amax
                l.ctl.p = torch.bincount(self._y, minlength=l.E1.shape[0]).float().to(x.device) / self._y.numel()
                a0, b0 = orig(x); l.ctl.p = p
                sd = l.var_s.sqrt()
                self._acc.append(((a.log() - a0.log()).abs().mean().item(), ((b - b0).abs() / sd).mean().item(),
                                  ((a >= amax * (1 - 1e-6)) | (a <= (1 + 1e-6) / amax)).float().mean().item()))
            return a, b
        return f

    def __call__(self, x):
        assert self._y is not None and self._y.numel() == x.shape[0], "logged method without labels for this batch"
        rec, orig_forward = {}, self._forward
        def fwd(z, _n=[0]):
            self._acc = [] if self.ctl.mode == "batch" else None
            out = orig_forward(z)
            if self._acc is not None:
                key = "state" if "state" not in rec else "out"; rec[key] = torch.tensor(self._acc).mean(0).tolist()
            self._acc = None; return out
        self._forward = fwd
        try: out = super().__call__(x)
        finally: self._forward, self._y = orig_forward, None
        d = {}
        for k, v in rec.items(): d.update({f"{k}_dloga": v[0], f"{k}_db": v[1], f"{k}_clip": v[2]})
        d["stored_loga"] = sum(l.a.log().abs().mean().item() for l in self.bns) / len(self.bns)
        d["stored_b"] = sum((l.b.abs() / l.var_s.sqrt()).mean().item() for l in self.bns) / len(self.bns)
        self.diag = d; return out
