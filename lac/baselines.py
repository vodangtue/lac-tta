"""Baselines closest to LAC, ported for the RS-LTTA streams (same checkpoint, images, order and corruptions).

UniTTA (Du et al., 2024; github.com/LeapLabTHU/UniTTA): BDN + COFA, from core/adapter/unitta.py, core/utils/bdn.py and
  core/utils/balanced_bn_pyv.py. cofa=False gives UniTTA-BDN (core/adapter/unitta_bdn.py) as used in the paper's table.
  Kept from the official code, including its quirks: three forwards per batch; COFA averages each sample's feature with
  the previous sample's feature (across batches too) and keeps the more confident prediction; in the confidence filter
  between forwards 2 and 3 the official code (unitta.py update_model: probs2 = logit2.softmax(-1), where logit2 are
  already COFA probabilities) applies softmax to forward 2's probabilities a second time.
  Consequence of that quirk (kept): for the full variant (cofa=True) the filter compares max softmax(p2) <= e / (e + K - 1)
  (= 0.058 for K = 45) with forward 3's max probability >= 1 / K, so it replaces forward 3's prediction only when that
  prediction is almost uniform (max probability <= 0.058 for K = 45): the forward-2/3 confidence filter is effectively
  disabled in full UniTTA. UniTTA-BDN (cofa=False, unitta_bdn.py) applies a single softmax to the logits and its filter
  is active. Full UniTTA therefore differs from UniTTA-BDN by COFA and by this (in effect absent) filter.
  Hyper-parameters for K = 45 classes: eta = max(0.0005 K, 0.01) (the repository's rule), gamma = 0.1 (CIFAR-100
  setting, the closest class count), layer3.0.bn1, MODE_DOMAIN_PREDICTION single, PRUNE, MAX_DOMAINS 32, w2 distance.
TRIBE (Su et al., AAAI 2024; github.com/Gorilla-Lab-SCUT/TRIBE), ported from the UniTTA copy (core/adapter/tribe.py,
  core/utils/bn_layers.py BalancedRobustBN2dV5): balanced BN (V5) in a student, a teacher that shares the student's
  parameters but keeps its own statistics, and a frozen-parameter anchor; loss = CE(student on strong augmentation,
  teacher pseudo-label) + 0.5 MSE(teacher, anchor) on low-entropy samples (entropy < H0 ln K); Adam lr 1e-3 on BN affine
  parameters. K = 45: eta = 0.0225, gamma = 0.1, H0 = 0.2 (CIFAR-100 settings). The prediction is the teacher's output
  in eval mode before the batch updates anything (forward_and_adapt returns ema_out).
  As in the official code, the loss is back-propagated and Adam steps on every batch, also when no sample passes the
  entropy filter: the masked means are then NaN-valued, but their gradients are exactly zero, so every BN affine
  parameter receives a zero gradient and Adam still moves it by its first-moment (momentum) term and advances its step
  count; nothing NaN reaches the parameters (tests/equivalence_official_baselines.py checks this against the official
  module with H0 = 0.2 and a batch whose mask is empty).
  Strong augmentation: strong_aug below, a copy of the official core/utils/custom_transforms.get_tta_transforms (exact
  same random draws for the same torch random state; tests/test_baselines_aug.py).
  Deviations: mixed precision (float16 autocast and a gradient scaler on CUDA, disabled inside lac.precision.fp32()),
  and a prediction pass that overflows in float16 is repeated in float32.
CASTER (Khazem and Serouis, 2026): the public repository (github.com/salimkhazem/caster-adapt) does not contain the
  method's source (src/caster/methods/caster.py is not in it), so this is our implementation of Eqs. 3-9 of the paper:
  LDA subspace of the penultimate features, class-shared shrinkage whiten-colour map from batch moments, transported
  Gaussian discriminant, certificate gate (tau = 0.8) with the frozen head as fallback, no state across batches.
  Values the paper leaves open are our choices: k_max = 64, lambda = beta = 1e-3 (in the LDA-whitened space),
  epsilon = 1e-6, confidence threshold 0.5, at least 4 retained samples in at least 2 pseudo-classes.
  Subspace dimension per batch: the LDA subspace has k0 = min(k_max, K - 1) directions (44 for K = 45), and a batch of
  B samples uses its first k = min(k0, B - 1) of them (the batch covariance has rank at most B - 1): k = 15 for B = 16,
  k = 44 for B = 64. The full whiten-colour map of Eq. 3 is used only when B >= 2k; otherwise (B < 2k) the map falls
  back to a diagonal one (per-coordinate scale sqrt((Ct_jj + lambda) / (Cs_jj + lambda)), diagonal transported class
  covariances and a diagonal source within-class covariance in the certificate). With K = 45 this fallback is used at
  both batch sizes of the paper (B = 16: 16 < 30; B = 64: 64 < 88), i.e. our CASTER always transports with the
  diagonal map on the paper's streams.
Strong augmentation (TRIBE here; RoTTA and ROID / ReservoirTTA in lac/roid_rotta.py use the same function
  strong_aug): one random draw for the whole batch. TRIBE and RoTTA use the defaults, = UniTTA's
  core/utils/custom_transforms.get_tta_transforms(cfg) (called by its tribe.py and rotta.py) = get_tta_transforms(img_size)
  of the test-time-adaptation repository (augmentations/transforms_cotta.py), which its RoTTA uses: clip to [0, 1]; colour jitter with the five operations in a random order (torch.randperm(5)):
  brightness U(0.6, 1.4), contrast U(0.7, 1.3), saturation U(0.5, 1.5), hue U(-0.06, 0.06), gamma U(0.7, 1.3) (after
  clamping to [1e-8, 1]); edge padding by n/2 (n x n image -> 2n x 2n); RandomAffine on the padded image: angle
  U(-15, 15) deg, translation round(U(-n/8, n/8)) px per axis (1/16 of 2n), scale U(0.9, 1.1), bilinear, fill 0 (the
  filled corners never reach the centre crop); Gaussian blur 5 x 5 with sigma U(0.001, 0.5) on the padded image (its
  border mode never reaches the centre crop); centre crop n; horizontal flip p = 0.5; Gaussian noise std 0.005
  (drawn on the CPU as in the official code); clip to [0, 1]. The earlier tensor re-implementation (fixed colour order,
  translation +-n/16 px, i.e. half the official range, blur on the reflect-padded cropped image) is no longer used.
  ROID (and ReservoirTTA, built on ROID) uses the ROID authors' variant, strong_aug(x, padding_mode="reflect",
  cotta_augs=False), as mariodoebler/test-time-adaptation classification/methods/roid.py
  (get_tta_transforms(self.img_size, padding_mode="reflect", cotta_augs=False); checked by the coordinator in the
  repository, branch main): the same colour jitter, reflect padding by n/2, the same RandomAffine (fill 0), centre crop,
  flip p = 0.5, clip; no Gaussian blur and no Gaussian noise. (The UniTTA copy of ROID, core/adapter/roid.py, uses the
  default pipeline instead; we follow the ROID authors' code, as the paper describes ROID as a port of it.)
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from . import precision


def _amp(x): return precision.autocast(x)     # float16 autocast on CUDA unless inside precision.fp32()
def _out(p): p = p.clamp_min(1e-12); return (p / p.sum(1, keepdim=True)).log()


def _bn_names(model): return [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
def _swap(model, name, new):
    parent, _, child = name.rpartition("."); setattr(model.get_submodule(parent) if parent else model, child, new)


# =============================== balanced statistics (TRIBE V5 rule) ===============================
def _v5_update(local_mean, local_var, global_mean, global_var, momentum, data, label, gamma):
    """= balanced_bn_pyv.update_statistics_2d_v5 (training branch)."""
    l = label.unique(); l_map = torch.arange(l.size(0), device=l.device)
    rev = l.new_full((local_mean.size(0),), -1); rev[l] = l_map; label_local = rev[label]
    lm = local_mean[label]
    label_num = torch.zeros_like(l_map); label_num.scatter_add_(0, label_local, torch.ones_like(label_local))
    mask = label_num > (1.0 / momentum)
    m = torch.where(mask, 1.0 / label_num.float(), torch.full_like(label_num, momentum, dtype=torch.float))
    delta_pre = data - lm[..., None, None]
    delta_k = delta_pre.new_zeros((l.size(0), delta_pre.size(1)))
    delta_k.scatter_add_(0, label_local.unsqueeze(-1).expand(-1, delta_k.size(1)), delta_pre.mean((2, 3)))
    delta_k *= m.view(-1, 1)
    local_mean[l] = (1.0 - gamma) * delta_k + local_mean[l]
    local_mean[...] = gamma * delta_k.mean(0, keepdim=True) + local_mean
    dsq = delta_pre.new_zeros((l.size(0), delta_pre.size(1)))
    dsq.scatter_add_(0, label_local.unsqueeze(-1).expand(-1, delta_k.size(1)), delta_pre.pow(2).mean((2, 3)))
    local_var[l] = local_var[l] + (1.0 - gamma) * (m.view(-1, 1) * (dsq - label_num.view(-1, 1) * local_var[l]) - delta_k.pow(2))
    var_gap = (m.view(-1, 1) * dsq - delta_k.pow(2)).mean(0, keepdim=True)
    local_var[...] = local_var + gamma * (var_gap - (m * label_num).mean() * local_var)
    global_mean[...] = local_mean.mean(0)
    global_var[...] = local_var.mean(0) + local_mean.var(0)


def _bdn_update(local_mean, local_var, domain_mean, domain_var, m, data, label, domain, K, D):
    """= bdn.update_statistics_BDN_2d."""
    dl = domain * K + label
    uniq, inv = torch.unique(dl, return_inverse=True)
    lm, lv = local_mean[dl], local_var[dl]
    delta_pre = data - lm[:, :, None, None]
    dk = torch.zeros((uniq.size(0), data.size(1)), device=data.device).index_add_(0, inv, delta_pre.mean((2, 3))) * m
    local_mean[uniq] += dk
    dsk = torch.zeros_like(dk).index_add_(0, inv, delta_pre.pow(2).mean((2, 3)) - lv) * m
    local_var[uniq] -= dk.pow(2)
    local_var[uniq] += dsk
    lmr, lvr = local_mean.view(D, K, -1), local_var.view(D, K, -1)
    domain_mean.copy_(lmr.mean(1)); domain_var.copy_(lvr.mean(1) + lmr.var(1))


# =============================== UniTTA ===============================
class BDN2d(nn.Module):
    """BalancedDomainNormalization2d (dynamic domains, w2 distance, single-sample domain prediction)."""
    def __init__(self, bn, K, eta, gamma=0.0, max_domains=32, prune=True):
        super().__init__()
        dev = bn.running_mean.device
        self.K, self.m, self.eps, self.gamma = K, eta, bn.eps, gamma
        self.max_domains, self.pruning = max_domains, prune
        om, ov = bn.running_mean.detach().clone().float(), bn.running_var.detach().clone().float()
        self.ori_mean, self.ori_var = om, ov
        self.D = 2
        self.count_domain = torch.zeros(self.D, dtype=torch.int64, device=dev)
        self.domain_mean, self.domain_var = om.repeat(self.D, 1), ov.repeat(self.D, 1)
        self.local_mean, self.local_var = om.repeat(self.D * K, 1), ov.repeat(self.D * K, 1)
        self.g_mean, self.g_var = om.clone(), ov.clone()                 # global class-balanced statistics (V5)
        self.g_lmean, self.g_lvar = om.repeat(K, 1), ov.repeat(K, 1)
        self.weight, self.bias = bn.weight.detach().clone().float(), bn.bias.detach().clone().float()
        self.label = self.domain = self.domain_pred = None
        self.do_predict = self.do_expand = self.do_prune = False

    def _bbn(self, x):
        if self.label is not None:
            if self.training: _v5_update(self.g_lmean, self.g_lvar, self.g_mean, self.g_var, self.m, x, self.label, self.gamma)
        elif self.training:
            bv, bm = torch.var_mean(x, dim=[0, 2, 3], unbiased=False)
            self.g_mean = (1 - self.m) * self.g_mean + self.m * bm
            self.g_var = (1 - self.m) * self.g_var + self.m * bv
        x = (x - self.g_mean[None, :, None, None]) / torch.sqrt(self.g_var[None, :, None, None] + self.eps)
        return self.weight[None, :, None, None] * x + self.bias[None, :, None, None]

    def _expand(self):
        self.D += 1
        self.count_domain = torch.cat([self.count_domain, self.count_domain.new_zeros(1)])
        self.local_mean = torch.cat([self.local_mean, self.ori_mean.repeat(self.K, 1)])
        self.local_var = torch.cat([self.local_var, self.ori_var.repeat(self.K, 1)])
        self.domain_mean = torch.cat([self.domain_mean, self.ori_mean[None]])
        self.domain_var = torch.cat([self.domain_var, self.ori_var[None]])
        self.do_expand = False

    def _prune(self, target_cover=0.5):
        idx = torch.zeros(self.D, dtype=torch.bool, device=self.count_domain.device); idx[: int(self.D * target_cover)] = True
        pm = (self.count_domain == self.count_domain[idx].min()) & idx
        if pm.sum() == 0: return
        keep = ~pm
        self.domain_mean, self.domain_var, self.count_domain = self.domain_mean[keep], self.domain_var[keep], self.count_domain[keep]
        ek = keep.repeat_interleave(self.K)
        self.local_mean, self.local_var = self.local_mean[ek], self.local_var[ek]
        self.D -= int(pm.sum()); self.do_prune = False

    def _predict(self, x):
        bv, bm = torch.var_mean(x, dim=[2, 3], unbiased=False)
        bm, bv = bm[:, None], bv[:, None]
        dm, dv = self.domain_mean[None], self.domain_var[None]
        dist = ((bm - dm) ** 2 + bv + dv - 2 * bv.sqrt() * dv.sqrt()).sum(2)   # w2
        self.domain_pred = F.softmax(-dist, dim=1).argmax(1)

    def forward(self, x):
        dt = x.dtype; x = x.float()
        if self.domain is not None:
            if self.label is not None:
                self.count_domain += torch.bincount(self.domain, minlength=self.D)
                if self.do_expand: self._expand()
                _bdn_update(self.local_mean, self.local_var, self.domain_mean, self.domain_var, self.m, x, self.label, self.domain, self.K, self.D)
            x = (x - self.domain_mean[self.domain][:, :, None, None]) / torch.sqrt(self.domain_var[self.domain][:, :, None, None] + 1e-5)
            if self.do_prune: self._prune()
            out = self.weight[None, :, None, None] * x + self.bias[None, :, None, None]
        else:
            if self.label is not None and self.do_predict:
                self._predict(x.detach())
                cnt = self.count_domain + torch.bincount(self.domain_pred, minlength=self.D)
                if cnt[-1] > 0:
                    self.do_expand = True
                    if self.D >= self.max_domains and self.pruning: self.do_prune = True
            out = self._bbn(x)
        return out.to(dt)


class UniTTA:
    def __init__(self, model, num_classes, cofa=True, gamma=None, layer="layer3.0.bn1", filt=True, prune=True, max_domains=32):
        self.model = copy.deepcopy(model); K = num_classes; eta = max(0.0005 * K, 0.01)
        gamma = (0.1 if cofa else 0.0) if gamma is None else gamma      # unitta_bdn.py hard-codes gamma = 0
        self.layers, self.pred_layer = [], None
        for n in _bn_names(self.model):
            b = BDN2d(self.model.get_submodule(n), K, eta, gamma, max_domains, prune); _swap(self.model, n, b); self.layers.append(b)
            if n.endswith(layer): b.do_predict = True; self.pred_layer = b
        assert self.pred_layer is not None, layer
        self.cofa = cofa
        if cofa:   # classifier split off, the network returns pooled features
            net = self.model[1]; self.classifier = copy.deepcopy(net.fc).float(); net.fc = nn.Identity()
            self.last = {1: None, 2: None, 3: None}
        self.model.requires_grad_(False); self.filt = filt

    def _set(self, label, domain, expand=False, prune=False):
        for l in self.layers: l.label, l.domain, l.do_expand, l.do_prune = label, domain, expand, prune

    def _cofa(self, feats, flag):
        probas = self.classifier(feats).softmax(-1); max_probs = probas.max(-1).values
        new = torch.zeros_like(feats); new[1:] = (feats[1:] + feats[:-1]) / 2
        new[0] = (feats[0] + self.last[flag]) / 2 if self.last[flag] is not None else feats[0]
        self.last[flag] = feats[-1]
        new_probs = self.classifier(new).softmax(-1)
        mask = max_probs.ge(new_probs.max(-1).values); new_probs[mask, :] = probas[mask, :]
        return new_probs

    @torch.no_grad()
    def __call__(self, x):
        if not self.cofa:   # UniTTA-BDN
            with _amp(x):
                self.model.eval(); self._set(None, None); p_l = self.model(x).float().argmax(1)
                self.model.train(); self._set(p_l, None); probs2 = self.model(x).float().softmax(1)
                pl = self.pred_layer; dp, ex, pr = pl.domain_pred, pl.do_expand, pl.do_prune
                self._set(p_l, dp, ex, pr); probs3 = self.model(x).float().softmax(1)
        else:
            with _amp(x):
                self.model.eval(); self._set(None, None); f1 = self.model(x).float()
            p1 = self._cofa(f1, 1); p_l = p1.argmax(1)
            with _amp(x):
                self.model.train(); self._set(p_l, None); f2 = self.model(x).float()
            probs2 = self._cofa(f2, 2).softmax(-1)          # second softmax as in the official code
            pl = self.pred_layer; dp, ex, pr = pl.domain_pred, pl.do_expand, pl.do_prune
            self._set(p_l, dp, ex, pr)
            with _amp(x): f3 = self.model(x).float()
            probs3 = self._cofa(f3, 3)
        self.model.eval(); self._set(None, None)
        if self.filt:
            mask = probs2.max(1).values >= probs3.max(1).values; probs3[mask] = probs2[mask]
        return _out(probs3)


# =============================== TRIBE ===============================
class BBN2d(nn.Module):
    """BalancedRobustBN2dV5: class-balanced statistics updated with pseudo-labels; trainable affine parameters."""
    def __init__(self, bn, K, eta, gamma):
        super().__init__()
        self.eps, self.momentum, self.gamma = bn.eps, eta, gamma
        self.register_buffer("global_mean", bn.running_mean.detach().clone().float())
        self.register_buffer("global_var", bn.running_var.detach().clone().float())
        self.register_buffer("local_mean", bn.running_mean.detach().clone().float()[None].repeat(K, 1))
        self.register_buffer("local_var", bn.running_var.detach().clone().float()[None].repeat(K, 1))
        self.weight = nn.Parameter(bn.weight.detach().clone().float()); self.bias = nn.Parameter(bn.bias.detach().clone().float())
        self.label = None

    def forward(self, x):
        dt = x.dtype; x = x.float()
        self.global_mean, self.global_var = self.global_mean.detach(), self.global_var.detach()
        self.local_mean, self.local_var = self.local_mean.detach(), self.local_var.detach()
        if self.label is not None:
            if self.training:
                _v5_update(self.local_mean, self.local_var, self.global_mean, self.global_var, self.momentum, x, self.label, self.gamma)
            self.label = None
        elif self.training:
            bv, bm = torch.var_mean(x, dim=[0, 2, 3], unbiased=False)
            self.global_mean = (1 - self.momentum) * self.global_mean + self.momentum * bm
            self.global_var = (1 - self.momentum) * self.global_var + self.momentum * bv
        x = (x - self.global_mean[None, :, None, None]) / torch.sqrt(self.global_var[None, :, None, None] + self.eps)
        return (self.weight[None, :, None, None] * x + self.bias[None, :, None, None]).to(dt)


# Strong augmentation: copy of the official UniTTA core/utils/custom_transforms.py (get_tta_transforms, ColorJitterPro,
# GaussianNoise, Clip; the same pipeline as CoTTA's / the test-time-adaptation repository's get_tta_transforms with its
# defaults). Torchvision transforms applied to the whole batch tensor, so one random draw per batch, from the global
# torch random state in the same order as the official code (tests/test_baselines_aug.py checks exact equality).
class _Clip(nn.Module):
    def __init__(self, lo=0.0, hi=1.0): super().__init__(); self.lo, self.hi = lo, hi
    def forward(self, img): return torch.clip(img, self.lo, self.hi)


class _GaussianNoise(nn.Module):
    def __init__(self, mean=0.0, std=1.0): super().__init__(); self.mean, self.std = mean, std
    def forward(self, img): return img + (torch.randn(img.size()) * self.std + self.mean).to(img.device)   # CPU draw, as official


class _ColorJitterPro(T.ColorJitter):
    """custom_transforms.ColorJitterPro.forward: brightness, contrast, saturation, hue, gamma in the order of
    torch.randperm(5), each factor drawn uniformly from its range when its operation comes up."""
    def __init__(self, brightness, contrast, saturation, hue, gamma):
        super().__init__(brightness, contrast, saturation, hue); self.gamma = self._check_input(gamma, "gamma")

    def forward(self, img):
        for fn_id in torch.randperm(5):
            if fn_id == 0 and self.brightness is not None:
                img = TF.adjust_brightness(img, torch.tensor(1.0).uniform_(self.brightness[0], self.brightness[1]).item())
            if fn_id == 1 and self.contrast is not None:
                img = TF.adjust_contrast(img, torch.tensor(1.0).uniform_(self.contrast[0], self.contrast[1]).item())
            if fn_id == 2 and self.saturation is not None:
                img = TF.adjust_saturation(img, torch.tensor(1.0).uniform_(self.saturation[0], self.saturation[1]).item())
            if fn_id == 3 and self.hue is not None:
                img = TF.adjust_hue(img, torch.tensor(1.0).uniform_(self.hue[0], self.hue[1]).item())
            if fn_id == 4 and self.gamma is not None:
                g = torch.tensor(1.0).uniform_(self.gamma[0], self.gamma[1]).item()
                img = TF.adjust_gamma(img.clamp(1e-8, 1.0), g)
        return img


def get_tta_transforms(n_pixels, gaussian_std=0.005, soft=False, padding_mode="edge", cotta_augs=True):
    """Defaults = UniTTA custom_transforms.get_tta_transforms(cfg) with cfg.INPUT.SIZE[0] = n_pixels (image height), which
    is also the test-time-adaptation repository's get_tta_transforms(img_size) (augmentations/transforms_cotta.py) with
    its defaults (padding_mode "edge", cotta_augs=True). padding_mode / cotta_augs as in that repository: with
    cotta_augs=False there is no Gaussian blur and no Gaussian noise (ROID uses padding_mode="reflect", cotta_augs=False)."""
    if not cotta_augs:
        return T.Compose([
            _Clip(0.0, 1.0),
            _ColorJitterPro(brightness=[0.8, 1.2] if soft else [0.6, 1.4], contrast=[0.85, 1.15] if soft else [0.7, 1.3],
                            saturation=[0.75, 1.25] if soft else [0.5, 1.5], hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
                            gamma=[0.85, 1.15] if soft else [0.7, 1.3]),
            T.Pad(padding=int(n_pixels / 2), padding_mode=padding_mode),
            T.RandomAffine(degrees=[-8, 8] if soft else [-15, 15], translate=(1 / 16, 1 / 16),
                           scale=(0.95, 1.05) if soft else (0.9, 1.1), shear=None,
                           interpolation=T.InterpolationMode.BILINEAR, fill=0),
            T.CenterCrop(size=n_pixels),
            T.RandomHorizontalFlip(p=0.5),
            _Clip(0.0, 1.0),
        ])
    return T.Compose([
        _Clip(0.0, 1.0),
        _ColorJitterPro(brightness=[0.8, 1.2] if soft else [0.6, 1.4], contrast=[0.85, 1.15] if soft else [0.7, 1.3],
                        saturation=[0.75, 1.25] if soft else [0.5, 1.5], hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
                        gamma=[0.85, 1.15] if soft else [0.7, 1.3]),
        T.Pad(padding=int(n_pixels / 2), padding_mode=padding_mode),
        T.RandomAffine(degrees=[-8, 8] if soft else [-15, 15], translate=(1 / 16, 1 / 16),
                       scale=(0.95, 1.05) if soft else (0.9, 1.1), shear=None,
                       interpolation=T.InterpolationMode.BILINEAR, fill=None),
        T.GaussianBlur(kernel_size=5, sigma=[0.001, 0.25] if soft else [0.001, 0.5]),
        T.CenterCrop(size=n_pixels),
        T.RandomHorizontalFlip(p=0.5),
        _GaussianNoise(0, gaussian_std),
        _Clip(0.0, 1.0),
    ])


_TTA = {}


def strong_aug(x, padding_mode="edge", cotta_augs=True):
    """Official get_tta_transforms applied to the batch x (B, 3, n, n) in [0, 1]: one random draw for the whole batch.
    Defaults: TRIBE and RoTTA (UniTTA code; test-time-adaptation repository defaults). ROID / ReservoirTTA:
    padding_mode="reflect", cotta_augs=False (no blur, no noise), as the ROID authors' methods/roid.py."""
    key = (int(x.shape[-2]), padding_mode, bool(cotta_augs))
    if key not in _TTA: _TTA[key] = get_tta_transforms(key[0], padding_mode=padding_mode, cotta_augs=cotta_augs)
    return _TTA[key](x)


class TRIBE:
    def __init__(self, model, num_classes, eta=None, gamma=0.1, h0=0.2, lam=0.5, lr=1e-3):
        K = num_classes; eta = max(0.0005 * K, 0.01) if eta is None else eta
        self.student = copy.deepcopy(model).requires_grad_(False)
        for n in _bn_names(self.student): _swap(self.student, n, BBN2d(self.student.get_submodule(n), K, eta, gamma))
        self.params = [p for m in self.student.modules() if isinstance(m, BBN2d) for p in (m.weight, m.bias)]
        self.teacher = copy.deepcopy(self.student)        # shares the student's parameters, keeps its own statistics
        for (n, p) in self.student.named_parameters():
            parent, _, child = n.rpartition("."); setattr(self.teacher.get_submodule(parent), child, p)
        self.anchor = copy.deepcopy(self.student).requires_grad_(False)
        self.opt = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.scaler = None; self.h0, self.lam, self.K = h0, lam, K

    def _label(self, model, y):
        for m in model.modules():
            if isinstance(m, BBN2d): m.label = y

    def __call__(self, x):
        if self.scaler is None: self.scaler = precision.grad_scaler(x)
        with torch.no_grad(), _amp(x):
            self.teacher.eval(); out = self.teacher(x).float()
        if not torch.isfinite(out).all():   # float16 overflow (the official code runs in float32): redo this pass in float32
            with torch.no_grad(): out = self.teacher(x.float()).float()
        p_l = out.argmax(1)
        self.anchor.train(); self.teacher.train(); self.student.train()
        xs = strong_aug(x)
        # The two loss terms depend on different graphs (teacher -> MSE, student -> CE), so they are back-propagated one
        # after the other; the gradient is the same as for their sum and only one graph is held in memory at a time.
        with torch.no_grad(), _amp(x):
            self._label(self.anchor, p_l); anc = self.anchor(x).float()
        self.opt.zero_grad(set_to_none=True)
        with _amp(x):
            self._label(self.teacher, p_l); ema = self.teacher(x).float()
        ent = -(ema.softmax(-1) * ema.log_softmax(-1)).sum(-1); mask = ent < self.h0 * math.log(self.K); target = ema.argmax(-1).detach()
        # No branch on an empty mask, as in the official code: the means are then NaN, their gradients are zero, and the
        # Adam step below still applies its momentum term (see the module docstring).
        self.scaler.scale(self.lam * F.mse_loss(ema, anc, reduction="none")[mask].mean()).backward()
        del ema
        with _amp(x):
            self._label(self.student, p_l); stu = self.student(xs).float()
        self.scaler.scale(F.cross_entropy(stu, target, reduction="none")[mask].mean()).backward()
        self.scaler.step(self.opt); self.scaler.update()
        return out.detach().log_softmax(1)


# =============================== CASTER (our implementation) ===============================
@torch.no_grad()
def penultimate(model, x):
    net = model[1]; h = net.conv1(model[0](x)); h = net.maxpool(net.relu(net.bn1(h)))
    h = net.layer4(net.layer3(net.layer2(net.layer1(h))))
    return torch.flatten(net.avgpool(h), 1)


@torch.no_grad()
def caster_stats(model, loader, num_classes, device, k_max=64):
    """LDA subspace of the penultimate features and projected class statistics, from labelled source images."""
    H, Y = [], []
    for x, y in loader:
        with _amp(x.to(device)): H.append(penultimate(model, x.to(device)).double()); Y.append(y.to(device))
    H, Y = torch.cat(H), torch.cat(Y); K = num_classes; N, d = H.shape
    mu = torch.stack([H[Y == c].mean(0) for c in range(K)]); m = H.mean(0)
    pri = torch.bincount(Y, minlength=K).double() / N
    R = H - mu[Y]; Sw = R.T @ R / N; Sw += 1e-4 * Sw.diagonal().mean() * torch.eye(d, device=device, dtype=H.dtype)
    Sb = ((mu - m) * pri[:, None]).T @ (mu - m)
    ew, ev = torch.linalg.eigh(Sw); Wh = ev @ torch.diag(ew.rsqrt()) @ ev.T          # Sw^{-1/2}
    k0 = min(k_max, K - 1); lw, lv = torch.linalg.eigh(Wh @ Sb @ Wh)
    U = Wh @ lv[:, torch.argsort(lw, descending=True)[:k0]]                         # LDA directions, Sw-whitened
    Z = H @ U; muz = torch.stack([Z[Y == c].mean(0) for c in range(K)])
    Sc = torch.stack([torch.cov((Z[Y == c] - muz[c]).T, correction=0) for c in range(K)])
    Rz = Z - muz[Y]
    return dict(U=U.float(), mu=muz.float(), Sigma=Sc.float(), prior=pri.float(), m_s=Z.mean(0).float(),
                C_s=torch.cov(Z.T, correction=0).float(), Sigma_s=(Rz.T @ Rz / N).float())


class CASTER:
    def __init__(self, model, stats, gate=True, tau=0.8, lam=1e-3, beta=1e-3, eps=1e-6, conf=0.5, min_samples=4, min_classes=2):
        # The discriminant and the certificate run on the CPU in float64: small matrices, and batched cholesky_solve on
        # CUDA raised "illegal memory access" on Kaggle T4s (torch 2.x), which corrupts the CUDA context of the process.
        self.model = copy.deepcopy(model).eval(); self.S = {k: v.detach().double().cpu() for k, v in stats.items()}
        self.gate, self.tau, self.lam, self.beta, self.eps, self.conf = gate, tau, lam, beta, eps, conf
        self.min_samples, self.min_classes = min_samples, min_classes; self.n_accept = 0; self.n = 0; self.last_accepted = None
        self.last_ratio = None    # certificate ratio r / (gamma_s + eps) of the last batch (None if not evaluated); diagnostic only

    @staticmethod
    def _sqrtm(M, inv=False):
        w, v = torch.linalg.eigh(M); w = w.clamp_min(1e-12); return v @ torch.diag(w.rsqrt() if inv else w.sqrt()) @ v.T

    def _features(self, x):
        """Penultimate features and logits (torchvision ResNet wrapped as Sequential(normalize, net)); other
        architectures override this."""
        h = penultimate(self.model, x).float(); return h, self.model[1].fc(h).float()

    @torch.no_grad()
    def __call__(self, x):
        with _amp(x):
            h, head = self._features(x)
        dev = x.device; head = head.double().cpu(); h = h.double().cpu()
        S, B = self.S, x.shape[0]; k = min(S["U"].shape[1], B - 1); self.n += 1
        z = h @ S["U"][:, :k]; mu, Sig, Ss, ms, Cs = S["mu"][:, :k], S["Sigma"][:, :k, :k], S["Sigma_s"][:k, :k], S["m_s"][:k], S["C_s"][:k, :k]
        I = torch.eye(k, dtype=z.dtype); mt = z.mean(0); Ct = torch.cov(z.T, correction=0) if B > 1 else torch.zeros(k, k, dtype=z.dtype)
        if B >= 2 * k:                                                                    # full map (Eq. 3)
            A = self._sqrtm(Ct + self.lam * I) @ self._sqrtm(Cs + self.lam * I, inv=True)
            Sig_t = A @ Sig @ A.T + self.beta * I; Ss_use = Ss
        else:                                                                             # diagonal map
            A = torch.diag(((Ct.diagonal() + self.lam) / (Cs.diagonal() + self.lam)).sqrt())
            Sig_t = torch.diag_embed(Sig.diagonal(dim1=1, dim2=2) * A.diagonal() ** 2 + self.beta); Ss_use = torch.diag(Ss.diagonal())
        b = mt - A @ ms; mu_t = mu @ A.T + b                                              # Eq. 4
        L = torch.linalg.cholesky(Sig_t)                                                  # Gaussian discriminant (Eq. 5)
        diff = z[None] - mu_t[:, None]                                                    # K x B x k
        sol = torch.cholesky_solve(diff.transpose(1, 2), L)                               # K x k x B
        maha = (diff.transpose(1, 2) * sol).sum(1)                                        # K x B
        logdet = 2 * L.diagonal(dim1=1, dim2=2).log().sum(1)
        logit = (-0.5 * (maha + logdet[:, None]) + S["prior"].clamp_min(1e-12).log()[:, None]).T
        post = logit.softmax(1)
        self.last_accepted = False; self.last_ratio = None
        if not self.gate: self.n_accept += 1; self.last_accepted = True; return post.clamp_min(1e-12).log().float().to(dev)
        cf, pc = post.max(1); keep = cf > self.conf                                       # certificate (Eqs. 6-9)
        if keep.sum() < self.min_samples or pc[keep].unique().numel() < self.min_classes: return head.log_softmax(1).float().to(dev)
        zbar = torch.linalg.solve(A, (z - b).T).T
        Ssi = torch.linalg.inv(Ss_use)
        dmu = mu[:, None] - mu[None]; dd = torch.einsum("abk,kl,abl->ab", dmu, Ssi, dmu).clamp_min(0).sqrt()
        gamma_s = dd[~torch.eye(len(mu), dtype=torch.bool)].min()
        r = 0.0
        for c in pc[keep].unique():
            delta = zbar[keep & (pc == c)].mean(0) - mu[c]; r = max(r, float((delta @ Ssi @ delta).clamp_min(0).sqrt()))
        self.last_ratio = r / (float(gamma_s) + self.eps)
        if self.last_ratio <= self.tau: self.n_accept += 1; self.last_accepted = True; return post.clamp_min(1e-12).log().float().to(dev)
        return head.log_softmax(1).float().to(dev)


# =============================== MemBN and alpha-BN (from the research code used for the paper's table) ===============================
class AlphaBN2d(nn.Module):
    """alpha-BN (Schneider et al., 2020): source statistics as a prior, alpha = 0.1."""
    def __init__(self, bn, alpha=0.1):
        super().__init__()
        self.register_buffer("src_mean", bn.running_mean.clone()); self.register_buffer("src_var", bn.running_var.clone())
        self.weight, self.bias, self.eps, self.alpha = bn.weight, bn.bias, bn.eps, alpha

    def forward(self, x):
        n = x.numel() / x.size(1)
        b_var, b_mean = torch.var_mean(x.float(), dim=[0, 2, 3], unbiased=False)
        b_var = b_var * n / max(n - 1, 1)
        mean = (1 - self.alpha) * self.src_mean + self.alpha * b_mean
        var = (1 - self.alpha) * self.src_var + self.alpha * b_var
        return F.batch_norm(x, mean.float(), var.float(), self.weight, self.bias, False, 0.0, self.eps)


class AlphaBN:
    def __init__(self, model, alpha=0.1):
        self.model = copy.deepcopy(model)
        for n in _bn_names(self.model): _swap(self.model, n, AlphaBN2d(self.model.get_submodule(n), alpha))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, x):
        with _amp(x): return self.model(x).float().log_softmax(1)


class _MemCtrl:
    def __init__(self, k): self.layers, self.k, self.n_resets, self.min_len = [], k, 0, 8


class MemBN2d(nn.Module):
    """Our re-implementation of MemBN (no public code): a queue of recent batch statistics per layer, mixed with the source
    statistics by a distance-based weight; the queues are reset when the first layer detects a domain change
    (z-score of the distance of the batch statistics to the queue mean > k, once the queue holds >= 8 batches)."""
    def __init__(self, bn, ctrl, first, N=128, gamma=0.3):
        super().__init__()
        self.src_mean, self.src_var = bn.running_mean.clone().float(), bn.running_var.clone().float()
        self.weight, self.bias, self.eps = bn.weight, bn.bias, bn.eps
        self.ctrl, self.first, self.N, self.gamma = ctrl, first, N, gamma
        self.qm, self.qv = [], []

    def reset(self): self.qm, self.qv = [], []

    def forward(self, x):
        v_in, m_in = torch.var_mean(x.float(), dim=[0, 2, 3], unbiased=False)
        if self.first and len(self.qm) >= self.ctrl.min_len:
            S = torch.cat([torch.stack(self.qm), torch.stack(self.qv)], 1); s_mem = S.mean(0)
            d = (S - s_mem).norm(dim=1); d_in = (torch.cat([m_in, v_in]) - s_mem).norm()
            if (d_in - d.mean()) / (d.std(unbiased=False) + 1e-8) > self.ctrl.k:
                for l in self.ctrl.layers: l.reset()
                self.ctrl.n_resets += 1
        self.qm.append(m_in.detach()); self.qv.append(v_in.detach())
        if len(self.qm) > self.N: self.qm.pop(0); self.qv.pop(0)
        M, V = torch.stack(self.qm), torch.stack(self.qv)
        m_mem = M.mean(0); v_mem = V.mean(0) + (M ** 2).mean(0) - m_mem ** 2
        d_src = (m_in - self.src_mean).norm() + (v_in - self.src_var).norm()
        d_mem = (m_in - m_mem).norm() + (v_in - v_mem).norm()
        a = (1 - d_src / (d_mem + d_src + 1e-12)).clamp(0, 1) ** self.gamma
        mu = a * self.src_mean + (1 - a) * m_mem
        var = a * self.src_var + (1 - a) * v_mem + a * (1 - a) * (self.src_mean - m_mem) ** 2
        return F.batch_norm(x, mu, var.clamp_min(1e-5), self.weight, self.bias, False, 0.0, self.eps)


class MemBN:
    """Shift-detection threshold k = 6.5 for batch 64 (or 200) and 10 otherwise (set from the first batch), at least 8
    stored batches before a shift can be detected, queue N = 128, gamma = 0.3, as in the paper's runs.
    Provenance of k and the minimum queue length: hard-coded in the research code (rsltta_decisive.py, MemBN.__init__:
    `k = 6.5 if R.CFG["BATCH_SIZE"] in (64, 200) else 10.0`; _MemCtrl.min_len = 8), identical in every copy of that
    file found (handover/research_code, modal_decisive/). They were NOT selected on the validation streams: the
    research validation selection (modal_decisive.py select(); decisive_val_selection.csv / decisive_selected.json)
    covers only the optimizer profiles of TENT, EATA, SAR, ROID, ReservoirTTA and the descriptor thresholds, and MemBN
    has no rows there; no record of how 6.5 / 10 were chosen exists in the research code or its outputs. MemBN has no
    public code, and these values are our choice, not the MemBN authors'. The paper must say so."""
    def __init__(self, model):
        self.src = model; self.model = None

    def _build(self, B):
        self.ctrl = _MemCtrl(6.5 if B in (64, 200) else 10.0); self.model = copy.deepcopy(self.src)
        for i, n in enumerate(_bn_names(self.model)): _swap(self.model, n, MemBN2d(self.model.get_submodule(n), self.ctrl, first=(i == 0)))
        self.model.eval(); self.ctrl.layers = [m for m in self.model.modules() if isinstance(m, MemBN2d)]

    @torch.no_grad()
    def __call__(self, x):
        if self.model is None: self._build(x.shape[0])
        with _amp(x): return self.model(x).float().log_softmax(1)
