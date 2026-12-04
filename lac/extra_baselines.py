"""Baselines of the main table that the earlier release ran only in the research code (rsltta.py), ported unchanged so that
they can also run on the streams added later (X1/X3/X4): TENT, EATA, SAR, UnMix-TNS and Balanced BN (TRIBE's balanced
statistics alone, without its self-training; research-code version, kept as `bbn` for reproducibility of the earlier
table; the corrected row uses lac/bbn_v5.py, the official TRIBE_BBN procedure). EATA and SAR were changed in round 3 to
follow the official repositories where the research code differed (below).

Settings as in the paper's runs (research code, modal_decisive.py; decisive_selected.json):
  * TENT, EATA, SAR: optimizer selected on validation among SGD {1e-4, 2.5e-4, 1e-3} and Adam {1e-4, 1e-3}; SGD
    (momentum 0.9) with lr 1e-4 was selected for all three. e_margin = 0.4 ln K; Fisher regularization alpha = 2000 on
    2000 clean training images; SAR rho = 0.05, model-recovery constant 0.2. EATA d_margin: 0.4 in the research code,
    0.05 (official) since round 3.
  * UnMix-TNS: 16 components, momentum 1 - 0.9^(B/64) for nominal batch size B (port of the official code).
  * Balanced BN: per-class EMA with eta = max(0.0005 K, 0.01), gamma = 0.1 for K > 10.
tests/equivalence_extra_baselines.py checks every method against the research code (CPU, same inputs, same states; SAR
with research=True, EATA with d_margin=0.4); tests/test_r3_baselines_official.py checks EATA and SAR against copies of
the official functions and each round-3 behaviour separately.

Round 3: EATA and SAR follow the official repositories, fetched 2026-12-01 (github.com/mr-eggplant/SAR @
20f6e24b17525f34503510afccedc0629b67b7c4: sar.py, sam.py, main.py; github.com/mr-eggplant/EATA @
f739b3668cc7617e9b9f1979c1a358497a3472c3: eata.py, main.py, dataset/selectedRotateImageFolder.py). Old -> new:
  * SAR, trainable parameters: every BN layer -> the BN layers of the stem and layer1-3 (sar.collect_params skips
    module names containing 'layer4', also 'blocks.9/10/11', 'norm.' and 'norm' for ViTs; main.py builds SAM on those
    parameters only). layer4 still normalizes with batch statistics (sar.configure_model), its affine parameters stay
    at the source values.
  * SAR, model recovery: the loss EMA restarted after a reset -> it survives the reset (SAR.forward calls self.reset(),
    which sets self.ema = None, then self.ema = ema with the updated pre-reset value), so a low EMA can reset again
    on the next batches. The reset restores the model but no longer clears the SGD momentum: the official reset loads
    SAM.state_dict(), which holds SAM's own state (old_p) and the param groups only; the momentum buffers live in the
    separate base SGD optimizer (sam.py) and survive (found in this round, not in the audit's list; checked against the
    vendored official SAM in tests/test_r3_baselines_official.py).
  * SAR, empty filter: no step -> the full SAM step is taken (forward_and_adapt_sar has no early exit: the mean of an
    empty selection is NaN with zero gradients, first_step adds a zero perturbation, second_step restores old_p and
    calls SGD.step(), which moves the parameters by the momentum buffer); the EMA is not updated by a NaN loss
    (`if not np.isnan(loss_second.item())`). The same holds when only the second filter is empty.
  * SAR, perturbation removal: p - e(w) -> restore the saved parameters exactly (sam.py second_step: p.data = old_p).
  * EATA, d_margin 0.4 -> 0.05 (eata.py EATA default, main.py --d_margin default). The step rule already matched the
    official one and is unchanged: eata.py steps iff `x[ids1][ids2].size(0) != 0`, i.e. iff at least one sample passes
    BOTH filters (ids2 = all reliable samples while the moving average is None); when the redundancy filter empties
    the batch there is no step at all (no Fisher-only step).
  * EATA, Fisher: 2048 images (the batch that crossed 2000 counted whole) -> exactly 2000 (last batch cut to 16), as
    the official fisher_size subset of 2000 in batches of 64; squared gradients summed, divided by the number of
    batches (main.py).
Remaining deviations from the official EATA / SAR code:
  * learning rate: selected on our validation streams by suite.TUNE (official main.py: SAR 2.5e-4 for B >= 32
    (B/64 x 2.5e-4 x 2 below), EATA 2.5e-4); rho = 0.05, e_margin = 0.4 ln K, the recovery constant 0.2, momentum 0.9
    (no Nesterov, no weight decay), Fisher alpha 2000 and the 0.9 / 0.1 moving average follow the official defaults.
  * mixed precision on CUDA (official: float32); SAR uses a static loss scale divided out before the SAM steps and
    skips the step when a gradient is not finite (a float16 overflow guard the official code does not have).
  * EATA Fisher images: the first 2000 images of a shuffled loader over our clean training split (evaluation
    transform), i.e. a random 2000-subset in random order drawn with torch's RNG (official: random.shuffle subset of the
    ImageNet validation images, then a shuffled loader); BN batch statistics as the official configure_model.
  * SAR / EATA adapt BatchNorm2d only (the official code also LayerNorm / GroupNorm: none in our ResNet); no episodic
    reset (official default episodic=False).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import precision


def _amp(x): return precision.autocast(x)        # float16 autocast on CUDA unless inside lac.precision.fp32()


def _scaler(x): return precision.grad_scaler(x)  # gradient scaler on CUDA unless inside lac.precision.fp32()


def softmax_entropy(logits): return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def configure_norm(model):
    """Test-batch statistics in every BN layer; only the BN affine parameters are trainable."""
    model.train(); model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
    return model


def norm_params(model): return [p for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in (m.weight, m.bias)]


def make_opt(params, opt="sgd", lr=1e-4):
    if opt == "adam": return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return torch.optim.SGD(params, lr=lr, momentum=0.9)


def _bn_names(model): return [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]


def _swap(model, name, new):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


# ---------------------------------------------------------------------------------------------------- TENT / EATA / SAR
class Tent:
    def __init__(self, src, opt="sgd", lr=1e-4):
        self.model = configure_norm(copy.deepcopy(src)); self.params = norm_params(self.model)
        self.opt = make_opt(self.params, opt, lr); self.scaler = None

    def _step(self, loss, x):
        if self.scaler is None: self.scaler = _scaler(x)
        self.opt.zero_grad(set_to_none=True); self.scaler.scale(loss).backward()
        self.scaler.step(self.opt); self.scaler.update()

    def __call__(self, x):
        with _amp(x): out = self.model(x)
        out = out.float(); self._step(softmax_entropy(out).mean(), x)
        return out.detach()


@torch.enable_grad()
def compute_fisher(src, loader, n_samples, device):
    """EATA's Fisher information of the BN affine parameters on clean source images (pseudo-labels = predictions):
    squared gradients summed over the batches of exactly n_samples images (the last batch is cut to the remainder, as
    the official fisher_size subset of 2000 images in batches of 64: 31 x 64 + 16), divided by the number of batches."""
    m = configure_norm(copy.deepcopy(src)); params = norm_params(m)
    fis = [torch.zeros_like(p) for p in params]; it = seen = 0
    for x, _ in loader:
        x = x[:n_samples - seen].to(device); out = m(x)
        loss = F.cross_entropy(out, out.argmax(1)); m.zero_grad(set_to_none=True); loss.backward()
        for f, p in zip(fis, params): f += p.grad.detach() ** 2
        it += 1; seen += len(x)
        if seen >= n_samples: break
    return [(f / it, p.detach().clone()) for f, p in zip(fis, params)]


class EATA(Tent):
    """Official forward_and_adapt_eata (eata.py): entropy filter (e_margin), redundancy filter against the moving average
    of the probabilities (|cos| < d_margin, official default 0.05), reweighted entropy + Fisher penalty; a step only when
    a sample passes both filters (official `if x[ids1][ids2].size(0) != 0`); the moving average is updated with the
    samples that pass both filters (only the first one while it is None)."""
    def __init__(self, src, K, fishers=None, d_margin=0.05, fisher_alpha=2000.0, opt="sgd", lr=1e-4, e_margin=None):
        super().__init__(src, opt, lr)
        self.e_margin = 0.4 * math.log(K) if e_margin is None else e_margin
        self.d_margin, self.fishers, self.fisher_alpha = d_margin, fishers, fisher_alpha
        self.probs = None

    def __call__(self, x):
        with _amp(x): out = self.model(x)
        out = out.float(); ent = softmax_entropy(out)
        k1 = ent < self.e_margin; ent_k = ent[k1]; pr_k = out[k1].softmax(1)
        if self.probs is not None and k1.any():
            k2 = F.cosine_similarity(self.probs.unsqueeze(0), pr_k, dim=1).abs() < self.d_margin
            ent_k, pr_k = ent_k[k2], pr_k[k2]
        if pr_k.size(0) > 0:
            m = pr_k.detach().mean(0)
            self.probs = m if self.probs is None else 0.9 * self.probs + 0.1 * m
        if ent_k.numel() > 0:
            loss = (ent_k * torch.exp(-(ent_k.detach() - self.e_margin))).mean()
            if self.fishers is not None and self.fisher_alpha > 0:
                loss = loss + sum((self.fisher_alpha * f * (p - p0) ** 2).sum() for p, (f, p0) in zip(self.params, self.fishers))
            self._step(loss, x)
        return out.detach()


def sar_params(model):
    """Official sar.collect_params: affine parameters of the norm layers, skipping the top of the network (module names
    containing 'layer4', 'blocks.9', 'blocks.10', 'blocks.11' or 'norm.', or equal to 'norm'): for a ResNet the BN layers
    of the stem and layer1-3. Only BatchNorm2d here (configure_norm; the official also takes LayerNorm / GroupNorm)."""
    skip = lambda nm: any(s in nm for s in ("layer4", "blocks.9", "blocks.10", "blocks.11", "norm.")) or nm == "norm"
    return [p for nm, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) and not skip(nm) for p in (m.weight, m.bias)]


class SAR:
    """SAM + entropy filter + model recovery, as the official forward_and_adapt_sar / SAR.forward (sar.py) and SAM
    (sam.py). Mixed-precision forward; gradients use a static loss scale that is divided out before the SAM step, so
    both SAM steps are as in float32. research=True: the research code (all BN layers adapted, no step when a filter is
    empty, loss EMA restarted after a reset), for tests/equivalence_extra_baselines.py only."""
    def __init__(self, src, K, rho=0.05, reset_constant=0.2, lr=1e-4, loss_scale=1024.0, e_margin=None, research=False):
        self.model = configure_norm(copy.deepcopy(src)); self.research = research
        self.params = norm_params(self.model) if research else sar_params(self.model)   # official: layer4 frozen
        self.opt = torch.optim.SGD(self.params, lr=lr, momentum=0.9)                     # official: SAM(params, SGD, lr, momentum=0.9)
        self.m_state = copy.deepcopy(self.model.state_dict()); self.o_state = copy.deepcopy(self.opt.state_dict())
        self.e_margin = 0.4 * math.log(K) if e_margin is None else e_margin
        self.rho, self.rc, self.loss_scale = rho, reset_constant, loss_scale; self.ema = None; self.n_resets = 0

    def reset(self):
        """Model recovery. Official SAR.reset: load_model_and_optimizer(model, SAM optimizer): the model state is restored,
        but SAM.state_dict() holds only SAM's own state (old_p) and the param groups, not the base SGD's state, so the
        momentum buffers survive the reset (sam.py: the base optimizer is a separate object; load_state_dict re-links
        its param groups only). research=True: the research code's reset also clears the momentum."""
        self.model.load_state_dict(self.m_state)
        if self.research: self.opt.load_state_dict(self.o_state)
        self.ema = None

    def _backward(self, loss, ls):
        (loss * ls).backward(); ok = True
        for p in self.params:
            if p.grad is not None:
                p.grad.div_(ls); ok = ok and bool(torch.isfinite(p.grad).all())
        return ok

    def __call__(self, x):
        ls = self.loss_scale if x.device.type == "cuda" and precision.amp_enabled() else 1.0
        with _amp(x): out = self.model(x)
        out = out.float(); ent = softmax_entropy(out); k1 = ent < self.e_margin
        self.opt.zero_grad(set_to_none=True)
        if self.research and not k1.any(): return out.detach()
        # official: no early exit; with an empty filter the loss is the mean of nothing (NaN) and its gradients are 0,
        # so the SAM perturbation is 0 and the second step still moves the parameters by the SGD momentum
        if not self._backward(ent[k1].mean(), ls):   # non-finite gradients (float16 overflow): no step (not in official)
            self.opt.zero_grad(set_to_none=True); return out.detach()
        grads = [p.grad for p in self.params if p.grad is not None]
        scale = self.rho / (torch.norm(torch.stack([g.norm(2) for g in grads]), 2) + 1e-12)
        e_ws = []; old = None if self.research else [p.detach().clone() for p in self.params]   # SAM first_step: old_p
        with torch.no_grad():
            for p in self.params:
                e = p.grad * scale if p.grad is not None else torch.zeros_like(p); p.add_(e); e_ws.append(e)
        self.opt.zero_grad(set_to_none=True)
        with _amp(x): out2 = self.model(x)
        ent2 = softmax_entropy(out2.float())[k1]; k2 = ent2 < self.e_margin
        if self.research:
            loss2 = ent2[k2].mean() if k2.any() else None
            ok = self._backward(loss2, ls) if loss2 is not None else False
        else:
            loss2 = ent2[k2].mean(); ok = self._backward(loss2, ls)   # NaN loss if k2 is empty: zero gradients
        with torch.no_grad():
            if self.research:
                for p, e in zip(self.params, e_ws): p.sub_(e)
            else:
                for p, q in zip(self.params, old): p.copy_(q)         # SAM second_step: p.data = old_p
        v = loss2.item() if loss2 is not None else float("nan")
        if ok: self.opt.step()                                         # SAM second_step: base_optimizer.step()
        if (ok or not self.research) and not math.isnan(v):            # official: update_ema unless the loss is NaN
            self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
        self.opt.zero_grad(set_to_none=True)
        if self.ema is not None and self.ema < self.rc:
            ema = self.ema; self.reset(); self.n_resets += 1
            if not self.research: self.ema = ema                       # official SAR.forward: self.ema = ema after reset()
        return out.detach()


# ---------------------------------------------------------------------------------------------------- UnMix-TNS
class UnMixTNS2d(nn.Module):
    """Port of the official code (devavratTomar/unmixtns, ICLR 2024): K statistics components, per-image normalization."""
    def __init__(self, bn, K=16):
        super().__init__()
        self.momentum, self.K, self.eps = None, K, bn.eps
        rm, rv = bn.running_mean.clone().float(), bn.running_var.clone().float()
        coeff = 0.5 if K > 1 else 0.0
        noise = (math.sqrt(coeff * K / (K - 1)) * rv.sqrt()[None] * torch.randn(K, rm.numel(), device=rm.device)) if K > 1 else 0
        self.rmm = rm[None].repeat(K, 1) + noise; self.rvm = (1 - coeff) * rv[None].repeat(K, 1)
        self.weight, self.bias = bn.weight, bn.bias

    def forward(self, x):
        xf = x.float()
        im = xf.mean((2, 3)); iv = xf.var((2, 3), unbiased=False)
        with torch.no_grad():
            probs = torch.softmax(F.normalize(im, dim=1) @ F.normalize(self.rmm, dim=1).T / 0.07, dim=1)
        pm = probs.unsqueeze(-1)
        mean_mat = (1 - pm) * self.rmm[None] + pm * im[:, None]; var_mat = (1 - pm) * self.rvm[None] + pm * iv[:, None]
        mean = mean_mat.mean(1); var = var_mat.mean(1) + mean_mat.pow(2).mean(1) - mean.pow(2)
        with torch.no_grad():
            self.rmm = self.rmm + self.momentum * (pm * (im[:, None] - self.rmm[None])).mean(0)
            self.rvm = self.rvm + self.momentum * (pm * (iv[:, None] - self.rvm[None])).mean(0)
        b, c = mean.shape
        y = (xf - mean.view(b, c, 1, 1)) / torch.sqrt(var.view(b, c, 1, 1) + self.eps)
        return (y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)).to(x.dtype)


class UnMixTNS:
    def __init__(self, src, K=16):
        self.model = copy.deepcopy(src)
        for n in _bn_names(self.model): _swap(self.model, n, UnMixTNS2d(self.model.get_submodule(n), K))
        self.layers = [m for m in self.model.modules() if isinstance(m, UnMixTNS2d)]
        self.model.eval()

    @torch.no_grad()
    def __call__(self, x):
        if self.layers[0].momentum is None:   # nominal batch size of the stream = size of its first batch
            M = 1 - (1 - 0.1) ** (x.shape[0] / 64)       # BN momentum 0.1 rescaled to the batch size, as in the official code
            for l in self.layers: l.momentum = M
        with _amp(x): return self.model(x).float().log_softmax(1)


# ---------------------------------------------------------------------------------------------------- Balanced BN
class BalBN2d(nn.Module):
    """Per-class BN statistics (TRIBE's balanced estimate): mean = mean of the class means, variance = mean of the class
    variances + variance of the class means; updated after the forward pass from pseudo-labels with the per-image
    moments recorded in that pass."""
    def __init__(self, bn, K):
        super().__init__()
        self.register_buffer("src_mean", bn.running_mean.clone().float()); self.register_buffer("src_var", bn.running_var.clone().float())
        self.weight, self.bias, self.eps, self.K = bn.weight, bn.bias, bn.eps, K
        self.lm = self.src_mean[None].repeat(K, 1); self.lv = self.src_var[None].repeat(K, 1); self.refresh()
        self.record = False; self.s1 = self.s2 = None

    def refresh(self):
        self.gm = self.lm.mean(0); self.gv = (self.lv.mean(0) + self.lm.var(0, unbiased=False)).clamp_min(1e-5)

    def forward(self, x):
        if self.record:
            xf = x.float(); self.s1 = xf.mean((2, 3)); self.s2 = xf.pow(2).mean((2, 3))
        return F.batch_norm(x, self.gm, self.gv, self.weight, self.bias, False, 0.0, self.eps)

    @torch.no_grad()
    def update(self, oh, c, r, gamma):
        p = c > 0
        if not p.any(): return
        mu_hat = (oh.T @ self.s1)[p] / c[p, None]; e2 = (oh.T @ self.s2)[p] / c[p, None]
        v_hat = (e2 - mu_hat ** 2).clamp_min(0)
        rp = r[p, None]; dmu = mu_hat - self.lm[p]
        d_m = rp * dmu; d_v = rp * (v_hat - self.lv[p]) + rp * (1 - rp) * dmu ** 2
        self.lm[p] += (1 - gamma) * d_m; self.lv[p] += (1 - gamma) * d_v
        if gamma > 0: self.lm += gamma * d_m.mean(0, keepdim=True); self.lv += gamma * d_v.mean(0, keepdim=True)
        self.lv.clamp_(min=1e-5); self.refresh(); self.s1 = self.s2 = None


class BalancedBN:
    def __init__(self, src, K):
        self.model = copy.deepcopy(src)
        for n in _bn_names(self.model): _swap(self.model, n, BalBN2d(self.model.get_submodule(n), K))
        self.layers = [m for m in self.model.modules() if isinstance(m, BalBN2d)]
        self.model.eval(); self.K = K
        self.eta = max(0.0005 * K, 0.01); self.gamma = 0.0 if K <= 10 else 0.1

    @torch.no_grad()
    def __call__(self, x):
        for l in self.layers: l.record = True
        with _amp(x): p = self.model(x).float().softmax(1)
        y = p.argmax(1); oh = F.one_hot(y, self.K).float(); c = oh.sum(0)
        r = (self.eta * c).clamp(max=1.0); r[c == 0] = 0
        for l in self.layers: l.update(oh, c, r, self.gamma)
        for l in self.layers: l.record = False
        return p.clamp_min(1e-12).log()
