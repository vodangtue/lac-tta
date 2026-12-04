"""Balanced BN (the "Balanced BN" row of the paper): TRIBE's balanced statistics alone, without self-training, as the
official TRIBE_BBN adapter of the UniTTA code (core/adapter/tribe_bbn.py with core/utils/bn_layers.BalancedRobustBN2dV5
in every BN layer, commit c41bce75). Per batch, exactly as TRIBE_BBN.forward_and_adapt:
  1. ema_out = teacher(x) in eval mode with no label: every layer normalizes with its current global (class-balanced)
     statistics and nothing is updated. This is the prediction that is returned.
  2. p_l = ema_out.argmax(1); teacher(x) in train mode with label p_l: every BalancedRobustBN2dV5 updates its
     statistics with the official V5 rule (lac.baselines._v5_update = balanced_bn_pyv.update_statistics_2d_v5, training
     branch) from the batch, then normalizes the batch with the updated statistics, which feeds the next layer's update.
     The output of this pass is discarded.
So the returned prediction for a batch never uses statistics updated with that batch (fixed 2026-12: the earlier version
returned the output of pass 2). The commented-out self-training of tribe_bbn.py is not run there either.
Hyper-parameters: eta = max(0.0005 K, 0.01), gamma = 0.1 for K > 10 (0 otherwise), as for TRIBE.
Mixed precision: float16 autocast on CUDA (unless inside lac.precision.fp32()); the statistics update and normalization
run in float32. tests/equivalence_official_baselines.py checks the outputs against the official TRIBE_BBN on CPU.
"""
import copy

import torch
import torch.nn as nn

from . import precision
from .baselines import _v5_update


class BalBNV5(nn.Module):
    """BalancedRobustBN2dV5 (affine parameters frozen: nothing is trained)."""
    def __init__(self, bn, K, eta, gamma):
        super().__init__()
        om, ov = bn.running_mean.detach().clone().float(), bn.running_var.detach().clone().float()
        self.lm, self.lv = om.repeat(K, 1), ov.repeat(K, 1); self.gm, self.gv = om.clone(), ov.clone()
        self.weight, self.bias, self.eps, self.eta, self.gamma = bn.weight, bn.bias, bn.eps, eta, gamma
        self.label = None

    def forward(self, x):
        xf = x.float()
        if self.label is not None:   # train-mode pass with labels: update, then normalize with the updated statistics
            with torch.no_grad(): _v5_update(self.lm, self.lv, self.gm, self.gv, self.eta, xf, self.label, self.gamma)
        y = (xf - self.gm[None, :, None, None]) / torch.sqrt(self.gv[None, :, None, None] + self.eps)
        return (self.weight[None, :, None, None] * y + self.bias[None, :, None, None]).to(x.dtype)


class BalancedBNV5:
    def __init__(self, src, K):
        self.model = copy.deepcopy(src).eval()
        eta, gamma = max(0.0005 * K, 0.01), (0.0 if K <= 10 else 0.1)
        names = [n for n, m in self.model.named_modules() if isinstance(m, nn.BatchNorm2d)]
        for n in names:
            parent, _, leaf = n.rpartition(".")
            setattr(self.model.get_submodule(parent) if parent else self.model, leaf, BalBNV5(self.model.get_submodule(n), K, eta, gamma))
        self.layers = [m for m in self.model.modules() if isinstance(m, BalBNV5)]

    @torch.no_grad()
    def __call__(self, x):
        for l in self.layers: l.label = None
        with precision.autocast(x): ema_out = self.model(x).float()     # 1. prediction, statistics unchanged
        p_l = ema_out.argmax(1)
        for l in self.layers: l.label = p_l
        with precision.autocast(x): self.model(x)                       # 2. update with the batch (output discarded)
        for l in self.layers: l.label = None
        return ema_out.log_softmax(1)
