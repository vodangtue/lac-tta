"""LoggedLAC: LAC with identical outputs that records mechanism statistics per batch (diagnostic, needs the true labels
through set_labels; never part of a ranking). Replaces the earlier LoggedLAC of lac/diagnostics.py (kept there unchanged so
that the code hash of the oracle and EMA-BN diagnostics does not change).

Per batch, averaged over channels and BN layers (log a and b / sd_s, sd_s = balanced source std of the layer):
  state_dloga, state_db    distance of the state-pass batch code from the code that the true class proportions give on
                           the same layer input; out_dloga, out_db: the same for the output pass (EM proportions)
  state_clip, out_clip     fraction of channels whose scale is at the clip
  stored_loga, stored_b    size of the persistent (stored) code after the update
  p_tv_state, p_tv_out     total-variation distance of the state / output class proportions from the true ones
  p_true_eff               effective number of classes of the batch (exp of the label entropy)
  drift_<k>_loga/_b        change from the previous batch of the same visit (NaN at the first batch of a visit), for
                           k = inst (state-pass batch code), true (batch code from the true proportions), stored
  disp_<k>_loga/_b         distance from the running mean of the same code over the earlier batches of the visit
                           (dispersion within a visit; NaN at the first batch)
The persistent code is the moving code of LAC; the instantaneous code is the batch code before averaging. A label-invariant
instantaneous code would have small drift / dispersion within a visit even when the class mix changes from batch to batch.
"""
import math

import torch

from lac.method import LAC


class LoggedLAC(LAC):
    KINDS = ("inst", "true", "stored")

    def __init__(self, source_model, E1, E2, **kw):
        super().__init__(source_model, E1, E2, **kw)
        self._y, self.diag, self._pass, self._new_visit = None, {}, 0, True
        self._rec = None
        self._prev = {}; self._sum = {}; self._cnt = 0
        for i, l in enumerate(self.bns): l.batch_code = self._wrap(i, l, l.batch_code)
        orig_forward = self._forward

        def fwd(x):
            if self.ctl.mode == "batch": self._pass += 1
            return orig_forward(x)
        self._forward = fwd

    def set_labels(self, y): self._y = y

    def set_batch_info(self, r, d, b): self._new_visit = (b == 0)

    def _true_p(self, K, dev):
        return torch.bincount(self._y, minlength=K).float().to(dev) / self._y.numel()

    def _wrap(self, i, l, orig):
        def f(x):
            a, b = orig(x)
            if self._rec is not None and self._pass in (1, 2):
                p, amax = l.ctl.p, l.ctl.amax
                if i == 0: self._rec[f"p{self._pass}"] = p.detach().clone()
                l.ctl.p = self._true_p(l.E1.shape[0], x.device)
                a0, b0 = orig(x); l.ctl.p = p
                sd = l.var_s.sqrt(); la, la0, bn, bn0 = a.log(), a0.log(), b / sd, b0 / sd
                key = "state" if self._pass == 1 else "out"
                self._rec[key].append(torch.stack([(la - la0).abs().mean(), (bn - bn0).abs().mean(),
                                                   ((a >= amax * (1 - 1e-6)) | (a <= (1 + 1e-6) / amax)).float().mean()]))
                if self._pass == 1: self._rec["codes"][i] = {"inst": (la, bn), "true": (la0, bn0)}
            return a, b
        return f

    @torch.no_grad()
    def __call__(self, x):
        assert self._y is not None and self._y.numel() == x.shape[0], "logged method without labels for this batch"
        self._rec = {"state": [], "out": [], "codes": {}}; self._pass = 0
        try: out = super().__call__(x)
        finally: rec, self._rec = self._rec, None
        K = self.bns[0].E1.shape[0]; pt = self._true_p(K, x.device); d = {}
        for key in ("state", "out"):
            if rec[key]:
                v = torch.stack(rec[key]).mean(0).tolist(); d.update({f"{key}_dloga": v[0], f"{key}_db": v[1], f"{key}_clip": v[2]})
        for j, key in ((1, "state"), (2, "out")):
            if f"p{j}" in rec: d[f"p_tv_{key}"] = 0.5 * float((rec[f"p{j}"] - pt).abs().sum())
        nz = pt[pt > 0]; d["p_true_eff"] = float(torch.exp(-(nz * nz.log()).sum()))
        if self._new_visit: self._prev, self._sum, self._cnt = {}, {}, 0
        stats = {f"{m}_{k}_{c}": [] for m in ("drift", "disp") for k in self.KINDS for c in ("loga", "b")}
        stored_la, stored_b = [], []
        for i, l in enumerate(self.bns):
            sd = l.var_s.sqrt(); codes = dict(rec["codes"].get(i, {})); codes["stored"] = (l.a.log(), l.b / sd)
            stored_la.append(codes["stored"][0].abs().mean()); stored_b.append(codes["stored"][1].abs().mean())
            for k in self.KINDS:
                if k not in codes: continue
                la, bn = codes[k]
                if (k, i) in self._prev:
                    pla, pbn = self._prev[k, i]; stats[f"drift_{k}_loga"].append((la - pla).abs().mean()); stats[f"drift_{k}_b"].append((bn - pbn).abs().mean())
                if (k, i) in self._sum and self._cnt > 0:
                    sla, sbn = self._sum[k, i]
                    stats[f"disp_{k}_loga"].append((la - sla / self._cnt).abs().mean()); stats[f"disp_{k}_b"].append((bn - sbn / self._cnt).abs().mean())
                self._prev[k, i] = (la, bn)
                sla, sbn = self._sum.get((k, i), (torch.zeros_like(la), torch.zeros_like(bn))); self._sum[k, i] = (sla + la, sbn + bn)
        self._cnt += 1
        for name, v in stats.items(): d[name] = float(torch.stack(v).mean()) if v else math.nan
        d["stored_loga"] = float(torch.stack(stored_la).mean()); d["stored_b"] = float(torch.stack(stored_b).mean())
        self.diag = d; self._y = None
        return out
