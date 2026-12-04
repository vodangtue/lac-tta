"""ROID, RoTTA and ReservoirTTA (built on ROID), ported from the research code that produced the paper's numbers, so that
they can also run on the streams added later. Changed since (2026-12): the strong augmentation (official
get_tta_transforms, below) and, in round 2 of the audit, ROID's loss normalisation and output prior correction, which
now follow the ROID authors' code instead of the research code (deviation 3 below); in round 3, ROID's SGD (Nesterov)
and ReservoirTTA as a whole follow the official code (section "Round 3" below; the research behaviour is kept behind
research=True for the equivalence test only).
tests/test_r2_roid_official.py checks ROID against a reference written from the official forward_and_adapt (exact, CPU);
tests/test_r3_baselines_official.py checks ReservoirTTA against a reference written from the official
roid_reservoirtta.py / reservoirtta_utils.py and each round-3 behaviour separately;
tests/equivalence_roid_rotta.py checks each class (research=True) against the research code (CPU, same network, same
inputs, same random state) with the research code's augmentation and, for ROID / ReservoirTTA, its prior correction
injected.

Round 3 (official code fetched 2026-12-01: LTS5/ReservoirTTA @ f87664096f223fafc8fb04d072030606cb0049fb,
mariodoebler/test-time-adaptation @ 8b2ed63255d906b6b0afaefc6ae630b9ec4bdaa1), old -> new:
  * ROID and ReservoirTTA, SGD: momentum 0.9 -> momentum 0.9 with Nesterov (both repositories: conf.py
    _C.OPTIM.NESTEROV = True, methods/base.py setup_optimizer passes it; no ROID / ReservoirTTA yaml overrides it).
    Adam unchanged. The learning rate stays the validation-selected one (suite.TUNE).
  * ReservoirTTA base learner: full ROID -> ROID without consistency loss and without prior correction
    (cfgs/{imagenet_c/resnet50,cifar10_c/Standard,cifar100_c/Standard}/roid_reservoir.yaml: ROID.USE_CONSISTENCY False,
    ROID.USE_PRIOR_CORRECTION False); the returned output is the logits of the cluster-mixed parameters
    (roid_reservoirtta.py forward_and_adapt: prior correction only if use_prior_correction). The standalone ROID row
    keeps both (mariodoebler cfgs/imagenet_c/roid.yaml does not override the conf.py defaults True).
  * ReservoirTTA update rule: always step -> step and weight-ensemble only if sum(weights) > 0 (roid_reservoirtta.py
    loss_calculation `perform_update = sum(weights) > 0`, forward_and_adapt `if perform_update`); the min-max
    normalisation of the weights has no 1e-12 here (official), so a degenerate batch (e.g. one sample: 0/0 = NaN
    weights) skips the update exactly as the official code; the class-probability EMA is updated in either case.
  * ReservoirTTA new cluster: copy of the parent's class-probability EMA -> uniform (roid_reservoirtta.py __init__ makes
    MAX_NUM_MODELS uniform vectors; reservoirtta_utils.py add_reservoir_mi copies bn_params_reservoir[best_idx] and
    optimizer_reservoir[best_idx] only).
  * ReservoirTTA reservoir buffer: 4 -> 64 features per cluster (reservoirtta_utils.py Plug_in_Bowl:
    reservoir_size_per_domain = int(SIZE_OF_BUFFER / MAX_NUM_MODELS); every roid_reservoir.yaml for ImageNet-C,
    CIFAR-10-C, CIFAR-100-C sets 1024 / 16; conf.py default 64 / 16 = 4 is not used by those configs).
  * ReservoirTTA initialization: shuffled batches of the whole training set -> of a fixed subset of 2000 training
    images (SOURCE.NUM_SAMPLES: 2000 in roid_reservoir.yaml; datasets/data_loading.py get_source_loader:
    random.sample of the samples with python `random`, DataLoader(shuffle=True, drop_last=False), iterated epoch after
    epoch by Plug_in_Bowl.initialize until 1000 features). Reproduced with the job's seeded python `random`
    (reservoir_init, n_source).
  * ReservoirTTA style features: log(var + 1e-12) -> log(var) (reservoirtta_utils.py log_var).
Remaining deviations of ReservoirTTA from the official code:
  * source images: the training split of our dataset with the evaluation transform (official: ImageNet val split for
    ImageNet-C, train split for CIFAR), as for every source-statistics baseline here;
  * mixed precision on CUDA (official MIXED_PRECISION False; its mixed-precision branch would not run, it unpacks two
    of the three values loss_calculation returns), including the scoring of clusters for a new cluster;
  * the gradient scaler (CUDA only) is shared by all clusters; optimizer states are deep copies (official stores
    optimizer.state_dict() without copying; load_state_dict then reuses the stored tensors, which gives the same values);
  * the class-probability vectors of all 16 clusters are not pre-allocated (a uniform vector is made when a cluster is
    created: same values).

Provenance (research code, canonical copy handover/research_code/research_code/):
  * ROID (Marsden et al., WACV 2024): rsltta.py, class ROID, with its helpers configure_norm, norm_params,
    make_opt, OPT_PROFILES / prof(). The research code is itself a port of the official test-time-adaptation repository
    (mariodoebler/test-time-adaptation, MIT licence).
  * RoTTA (Yuan et al., CVPR 2023): rsltta.py, classes RobustBN2d, _MemItem, CSTU, RoTTA (and replace_bns).
  * ReservoirTTA (Vray et al., NeurIPS 2025), "res_roid" in the research code: rsltta_decisive.py, classes StyleExtractor,
    MIUniform, ReservoirROID and the functions style_extractor, reservoir_init (port of the official LTS5/ReservoirTTA
    code, variant wrapped around ROID). make_method("res_roid") builds ReservoirROID(SRC).
  In the paper's runs modal_decisive.py also imports rsltta_astar.py, which replaces configure_norm / norm_params; for a
  CNN (any network with BatchNorm2d) the replacements call the originals, so nothing changes for ResNets.

Hyper-parameters (all as in the paper's runs):
  ROID
    * optimizer: SGD (momentum 0.9), lr 1e-4. Selected on validation among SGD {1e-4, 2.5e-4, 1e-3} and Adam
      {1e-4, 1e-3} (modal_decisive.py: GRAD, PROFILES, val_tasks, select; profiles defined in rsltta_decisive.py);
      the selection decisive_selected.json in decisive_outputs.zip gives {"roid": "sgd1e-4", "res_roid": "sgd1e-4"}.
      Adam uses betas (0.9, 0.999) (rsltta.py make_opt). No weight decay. SGD is Nesterov since round 3 (official
      cfg.OPTIM.NESTEROV = True; the research code used plain momentum, research=True).
    * momentum_src 0.99 (weight ensembling with the source BN affine parameters), momentum_probs 0.9 (EMA of the class
      probabilities for the diversity weights), temperature 1/3 (certainty/diversity weights): defaults of
      rsltta.py ROID.__init__ (= official ROID defaults).
    * loss: self-likelihood ratio (clip 0.99, eps 1e-5) on the samples kept by the diversity mask, plus the symmetric
      cross-entropy (alpha 0.5) between the outputs on a strongly augmented copy (strong_aug, see below) and the outputs on
      the original images; both weighted by exp(w_div * w_cert / temperature) and divided by the NOMINAL batch size of
      the stream (official: self.batch_size = cfg.TEST.BATCH_SIZE), also for a shorter last batch.
    * output (prior_correct, verbatim official): prior = softmax(logits).mean(0), smooth = max(1/B, 1/K) / max(prior),
      smoothed_prior = (prior + smooth) / (1 + smooth K); the pre-update LOGITS are multiplied by smoothed_prior and
      returned (B = actual batch size). Multiplying logits and multiplying probabilities give different argmaxes in
      general.
  RoTTA (official configuration, not tuned; paper: "Adam 1e-3, memory 64 (official)")
    * Adam lr 1e-3, betas (0.9, 0.999); memory (CSTU) capacity 64, lambda_t = lambda_u = 1; update every 64 samples;
      teacher EMA nu = 0.001; robust BN momentum alpha = 0.05 (rsltta.py RoTTA.__init__ defaults). RoTTA always uses
      Adam 1e-3 in the research code (it does not read the optimizer profile).
    * strong augmentation: strong_aug(x) (default pipeline, below), one random transform per memory batch.
  ReservoirTTA (official LTS5/ReservoirTTA roid_reservoirtta.py + reservoirtta_utils.py, ImageNet-C ResNet-50
  roid_reservoir.yaml; the research port rsltta_decisive.py differed as listed under "Round 3", research=True)
    * base learner: ROID without consistency loss and prior correction, with the skip rule sum(weights) > 0, and the
      validation-selected optimizer (same profile mechanism as ROID; SGD Nesterov).
    * style features: log of the per-channel variance (over batch and space, unbiased, no eps) of VGG19 feature-layer
      outputs 2, 5 and 7 (conv layers; inplace ReLUs replaced by ordinary ReLUs), after ImageNet normalization.
      VGG19 weights: torchvision VGG19_Weights.DEFAULT (= IMAGENET1K_V1), as the official code (weights=None for tests).
    * online clustering MIUniform: centroid offsets trained with AdamW lr 1e-4 (default weight decay 0.01) on
      entropy + class-marginal loss; new cluster when the distance of a full-size batch to every centroid exceeds the
      threshold and fewer than 16 clusters exist; reservoir buffer of 64 features per cluster (python `random`).
    * threshold and initial style: reservoir_init: 1000 style features of shuffled batches (batch size = nominal batch
      size of the stream) of a fixed subset of 2000 clean training images (evaluation transform); init_style = their
      mean, threshold = 0.999 quantile of the non-zero upper-triangle pairwise distances.
    * a new cluster copies the BN affine parameters and optimizer state of the existing cluster with the smallest
      entropy + class-marginal score on the batch and starts from uniform class probabilities; prediction with the BN
      affine parameters mixed by the cluster probabilities (logits returned as they are); adaptation of the selected
      cluster by one ROID step (loss divided by the nominal batch size).
    * "valid" batches (allowed to open a cluster) are those whose size equals the nominal batch size.

Memory (round 2): RoTTA's memory bank stores copies of the images (x[i].clone()), not views that keep the whole test
batch alive (same values, same outputs).

Mixed precision: as in extra_baselines.py, autocast and the gradient scaler are enabled only on CUDA (the research code:
USE_AMP and a CUDA device), and never inside lac.precision.fp32(). The research code computed RoTTA's timeliness weights and ROID's class-probability vector
on its global DEVICE; here they live on the device of the inputs / of the source model.

Strong augmentation: lac.baselines.strong_aug (shared with TRIBE; parameters in the lac/baselines.py docstring), a copy
of get_tta_transforms of the test-time-adaptation repository (augmentations/transforms_cotta.py), whose default
pipeline is also UniTTA's core/utils/custom_transforms.get_tta_transforms. One random draw per batch.
  * ROID and ReservoirTTA (ROID consistency loss): strong_aug(x, padding_mode="reflect", cotta_augs=False), as the ROID
    authors' classification/methods/roid.py: colour jitter (random order), reflect padding by n/2, RandomAffine
    (+-15 deg, translation 1/16 of the padded image, scale 0.9-1.1, fill 0), centre crop, flip; NO blur, NO noise.
  * RoTTA (student input): strong_aug(x) with the defaults (edge padding, blur, noise), as get_tta_transforms(img_size)
    in that repository's RoTTA and in UniTTA's rotta.py.
tests/test_baselines_aug.py checks both pipelines for exact equality with reference pipelines built from the official
classes. The research code had used the same two variants (ROID strong_aug(x, cotta_augs=False) with reflection
padding, RoTTA the full one), but in its own tensor re-implementation (see deviation 0).

Deviations from the research code:
  0. The strong augmentation (above); and, since round 3, ROID's Nesterov SGD and the ReservoirTTA changes listed under
     "Round 3" (research=True restores the research behaviour). The research code's strong_aug was a tensor
     re-implementation of get_tta_transforms that differed from it in distribution: colour operations in a fixed order
     (official: random order), translation of at most n/16 px (official: n/8 px, 1/16 of the 2n padded image), a
     continuous translation (official: whole pixels), and the blur applied to the reflect-padded, already cropped image
     (official: blur on the edge-padded 2n image before the centre crop).
  1. Caching of the ReservoirTTA style network and of its initialization. The research code kept one process-wide VGG19
     (style_extractor(), _STYLE) and cached (init_style, threshold) per batch size (RES_INIT, cleared when the source
     model was reloaded). Building VGG19 (random init before the weights are loaded) and the shuffled training loader
     consume the global torch random state, so in the research runs only the first res_roid job of a worker process
     (for a given batch size) consumed it, and the initialization of later jobs came from the random state of that first
     job: the research runs therefore depended on job scheduling. Here a ReservoirTTA builds its style network (unless
     `style` is given) and computes its initialization (unless `init` is given) itself, so every run is a function of
     its seed only. With research=True values of the initialization differ between the two only through which shuffled
     training batches are drawn; the procedure is identical (the official procedure uses a 2000-image subset, Round 3).
  2. The nominal batch size (research: CFG["BATCH_SIZE"]) is passed as `batch_size` (run.make_method passes the
     stream's batch size, so the initialization runs in the constructor and its cost is part of runtime_s; bench.py
     calls ReservoirTTA.prepare() before its timer); with batch_size=None it is taken from the first batch of the stream
     and the initialization is computed at that first call (or at prepare()). Neither the stream construction nor the
     corruptions of this repository use the global random state, so the random-number sequence is the same as
     initializing in the constructor.
  3. ROID (and ReservoirTTA's ROID steps; its output only with research=True, the official ReservoirTTA has no prior
     correction), round 2 of the audit: the research code differed from the ROID
     authors' code in two places, and the port now follows the authors' code:
       * prior correction: the research code multiplied the softmax PROBABILITIES by the smoothed prior and returned
         their log (log of unnormalised probabilities); the official code multiplies the LOGITS and returns them. The two
         do not have the same argmax in general (the earlier docstring claimed they did; that was wrong), so ROID and
         ReservoirTTA predictions change;
       * loss normalisation: the research code divided both loss terms by the actual batch size x.size(0); the official
         code divides by the nominal batch size (cfg.TEST.BATCH_SIZE), which differs on the shorter last batch of a visit.
     Kept from the research code: the 1e-12 in the min-max normalisation of the diversity and certainty weights (the
     official code has none and gives NaN weights when all samples of a batch have the same weight, e.g. a batch of one;
     otherwise the difference is ~1e-12 relative, and NaN weights would make the official ROID's parameters NaN). The
     ReservoirTTA base learner has no 1e-12 (official), because there NaN weights only skip the update (Round 3).

Quirks of the research implementations, kept unchanged:
  * ROID: the consistency loss back-propagates through both the augmented and the original outputs (no detach).
  * RoTTA: the teacher EMA is taken over all parameters (frozen ones included), after every update_frequency samples
    even when the memory is empty; CSTU caps each class at ceil(capacity / K) items, so with few predicted classes the
    memory holds far fewer than 64 images.
  * ReservoirTTA (also official): the adapted parameters are always stored in the cluster (official update_kth_model
    with progressive_update False: weight 1); the initialization loops over the shuffled loader epoch after epoch (last,
    smaller batch of each epoch included) until 1000 features are collected; the centroid optimizer (AdamW) is
    re-created, with fresh state, whenever a cluster is added (official create_new_centroid).
tests/equivalence_roid_rotta.py checks every class against the research code (research=True; ROID / ReservoirTTA with
the research prior correction injected, see deviation 3).
"""
import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lac import precision
from lac.baselines import strong_aug   # official get_tta_transforms (shared with TRIBE); module-level name, tests may swap it
from lac.data import Normalize


def _amp(x): return precision.autocast(x)        # float16 autocast on CUDA unless inside lac.precision.fp32()


def _scaler(x): return precision.grad_scaler(x)  # gradient scaler on CUDA unless inside lac.precision.fp32()


def configure_norm(model):
    """Test-batch statistics in every BN layer; only the BN affine parameters are trainable (rsltta.configure_norm)."""
    model.train(); model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
    return model


def norm_params(model): return [p for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in (m.weight, m.bias)]


def make_opt(params, opt="sgd", lr=1e-4, nesterov=False):
    """Adam (betas 0.9, 0.999) or SGD (momentum 0.9; Nesterov as the official setup_optimizer with its default
    cfg.OPTIM.NESTEROV = True, plain momentum in the research code). No weight decay, no dampening."""
    if opt == "adam": return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=nesterov)


def replace_bns(model, factory):
    names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    for i, n in enumerate(names):
        parent, _, leaf = n.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf, factory(model.get_submodule(n), i, len(names)))
    return model


# ---------------------------------------------------------------------------------------------------- ROID
def prior_correct(outputs):
    """ROID's output prior correction, verbatim from the ROID authors' classification/methods/roid.py: the LOGITS are
    multiplied by the smoothed batch prior and returned (not the probabilities)."""
    prior = outputs.softmax(1).mean(0)
    smooth = max(1 / outputs.shape[0], 1 / outputs.shape[1]) / torch.max(prior)
    smoothed_prior = (prior + smooth) / (1 + smooth * outputs.shape[1])
    return outputs * smoothed_prior


class ROID:
    """Certainty and diversity weighting, weight ensembling with the source parameters, prior correction of the output,
    as the ROID authors' forward_and_adapt (classification/methods/roid.py). The model is kept in eval mode; its BN
    layers have no running statistics, so they normalize with batch statistics. Returns the prior-corrected logits
    (prior_correct: logits times the smoothed prior), like the official code.
    batch_size: the NOMINAL batch size of the stream (official: cfg.TEST.BATCH_SIZE); both loss terms are divided by it,
    also for a shorter last batch. None: the size of the first batch (callers that know the stream pass it).
    consistency / prior_correction: cfg.ROID.USE_CONSISTENCY / USE_PRIOR_CORRECTION (both on for the ROID row, both off
    for ReservoirTTA's base learner, as roid_reservoir.yaml). minmax_eps: added to the min-max denominators of the two
    weights (1e-12, deviation 3; 0 = official). skip_zero_weights: the ReservoirTTA ROID rule perform_update =
    sum(weights) > 0 (roid_reservoirtta.py): otherwise no step and no weight ensembling (the class-probability EMA is
    still updated). research=True: the research code's SGD (no Nesterov), for tests/equivalence_roid_rotta.py only."""
    def __init__(self, src, K, opt="sgd", lr=1e-4, momentum_src=0.99, momentum_probs=0.9, temperature=1 / 3, batch_size=None,
                 consistency=True, prior_correction=True, minmax_eps=1e-12, skip_zero_weights=False, research=False):
        if batch_size is not None and int(batch_size) < 1: raise ValueError(f"ROID: invalid batch_size {batch_size!r}")
        self.model = configure_norm(copy.deepcopy(src)); self.model.eval()
        self.params = norm_params(self.model); self.src_params = [p.detach().clone() for p in self.params]
        self.opt = make_opt(self.params, opt, lr, nesterov=not research); self.scaler = None
        self.ms, self.mp, self.temp = momentum_src, momentum_probs, temperature
        self.consistency, self.prior_correction, self.eps, self.skip_zero = consistency, prior_correction, minmax_eps, skip_zero_weights
        self.batch_size = None if batch_size is None else int(batch_size)
        self.class_probs = torch.full((K,), 1.0 / K, device=self.params[0].device)
        self.n_skipped = 0   # updates skipped by the skip_zero_weights rule

    def _output(self, out):
        with torch.no_grad(): return prior_correct(out) if self.prior_correction else out

    @staticmethod
    def _slr(logits, clip=0.99, eps=1e-5):
        p = logits.softmax(1).clamp(0.0, clip)
        return -(p * torch.log(p / (1 - p) + eps)).sum(1)

    @staticmethod
    def _sce(x, x_ema, alpha=0.5):
        return -(1 - alpha) * (x_ema.softmax(1) * x.log_softmax(1)).sum(1) - alpha * (x.softmax(1) * x_ema.log_softmax(1)).sum(1)

    def __call__(self, x):
        if self.scaler is None: self.scaler = _scaler(x)
        if self.batch_size is None: self.batch_size = x.size(0)      # nominal batch size not given: the first batch's
        bs = self.batch_size                                          # official: loss / self.batch_size (nominal)
        with _amp(x): out = self.model(x)
        out = out.float()
        with torch.no_grad():
            wd = 1 - F.cosine_similarity(self.class_probs.unsqueeze(0), out.softmax(1), dim=1)
            wd = (wd - wd.min()) / (wd.max() - wd.min() + self.eps); mask = wd < wd.mean()
            wc = (out.softmax(1) * out.log_softmax(1)).sum(1)   # = -entropy
            wc = (wc - wc.min()) / (wc.max() - wc.min() + self.eps)
            w = torch.exp(wd * wc / self.temp); w[mask] = 0.0
            self.class_probs = self.mp * self.class_probs + (1 - self.mp) * out.softmax(1).mean(0)
        if self.skip_zero and not bool(w.sum() > 0):   # official perform_update = sum(weights) > 0 (False for NaN weights)
            self.opt.zero_grad(set_to_none=True); self.n_skipped += 1
            return self._output(out.detach())
        loss = (self._slr(out) * w)[~mask].sum() / bs
        if self.consistency and (~mask).any():
            with _amp(x): out_aug = self.model(strong_aug(x[~mask], padding_mode="reflect", cotta_augs=False))
            loss = loss + (self._sce(out_aug.float(), out[~mask]) * w[~mask]).sum() / bs
        self.opt.zero_grad(set_to_none=True); self.scaler.scale(loss).backward(); self.scaler.step(self.opt); self.scaler.update()
        with torch.no_grad():
            for p, p0 in zip(self.params, self.src_params): p.mul_(self.ms).add_(p0, alpha=1 - self.ms)
        return self._output(out.detach())


# ---------------------------------------------------------------------------------------------------- RoTTA
class RobustBN2d(nn.Module):
    """RoTTA's robust BN: EMA of the statistics (momentum alpha), updated only in train mode (the update uses the
    statistics of the batch being normalized, which is then normalized with the updated EMA)."""
    def __init__(self, bn, momentum=0.05):
        super().__init__()
        self.register_buffer("source_mean", bn.running_mean.clone()); self.register_buffer("source_var", bn.running_var.clone())
        self.weight = nn.Parameter(bn.weight.detach().clone()); self.bias = nn.Parameter(bn.bias.detach().clone())
        self.eps, self.momentum = bn.eps, momentum

    def forward(self, x):
        if self.training:
            b_var, b_mean = torch.var_mean(x.float(), dim=[0, 2, 3], unbiased=False)
            mean = (1 - self.momentum) * self.source_mean + self.momentum * b_mean
            var = (1 - self.momentum) * self.source_var + self.momentum * b_var
            self.source_mean, self.source_var = mean.detach().clone(), var.detach().clone()
        else:
            mean, var = self.source_mean, self.source_var
        x = (x - mean.view(1, -1, 1, 1).to(x.dtype)) / torch.sqrt(var.view(1, -1, 1, 1).to(x.dtype) + self.eps)
        return x * self.weight.view(1, -1, 1, 1).to(x.dtype) + self.bias.view(1, -1, 1, 1).to(x.dtype)


class _MemItem:
    def __init__(self, data, uncertainty, age=0): self.data, self.uncertainty, self.age = data, uncertainty, age


class CSTU:
    """Category-balanced sampling with timeliness and uncertainty (RoTTA's memory bank)."""
    def __init__(self, capacity, num_class, lambda_t=1.0, lambda_u=1.0):
        self.capacity, self.num_class = capacity, num_class
        self.per_class = capacity / num_class; self.lambda_t, self.lambda_u = lambda_t, lambda_u
        self.data = [[] for _ in range(num_class)]

    def occupancy(self): return sum(len(d) for d in self.data)

    def score(self, age, unc):
        return self.lambda_t * 1 / (1 + math.exp(-age / self.capacity)) + self.lambda_u * unc / math.log(self.num_class)

    def add(self, x, pred, unc):
        # a stored item is a copy: a view x[i] would keep the whole test batch alive as long as the item is in the bank
        if self._remove(pred, self.score(0, unc)): self.data[pred].append(_MemItem(x.detach().clone(), unc))
        for d in self.data:
            for it in d: it.age += 1

    def _remove(self, cls, base):
        if len(self.data[cls]) < self.per_class:
            if self.occupancy() < self.capacity: return True
            occ = [len(d) for d in self.data]; mx = max(occ)
            return self._remove_from([i for i, o in enumerate(occ) if o == mx], base)
        return self._remove_from([cls], base)

    def _remove_from(self, classes, base):
        best = None
        for c in classes:
            for i, it in enumerate(self.data[c]):
                s = self.score(it.age, it.uncertainty)
                if best is None or s >= best[0]: best = (s, c, i)
        if best is None: return True
        if best[0] > base:
            self.data[best[1]].pop(best[2]); return True
        return False

    def get(self):
        xs, ages = [], []
        for d in self.data:
            for it in d: xs.append(it.data); ages.append(it.age / self.capacity)
        return xs, ages


class RoTTA:
    """Robust BN + CSTU memory + teacher-student self-training on the memory (strong augmentation, timeliness
    re-weighting). Predictions are the teacher's logits (eval mode) before the memory is updated with the batch."""
    def __init__(self, src, K, memory_size=64, update_frequency=64, nu=0.001, alpha=0.05, lr=1e-3):
        m = replace_bns(copy.deepcopy(src), lambda bn, i, L: RobustBN2d(bn, alpha))
        m.requires_grad_(False)
        for mod in m.modules():
            if isinstance(mod, RobustBN2d): mod.weight.requires_grad_(True); mod.bias.requires_grad_(True)
        self.model = m; self.ema = copy.deepcopy(m)
        for p in self.ema.parameters(): p.detach_()
        self.params = [p for p in m.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.999)); self.scaler = None
        self.mem = CSTU(memory_size, K); self.update_frequency = update_frequency; self.nu = nu; self.count = 0

    def _loss(self):
        self.model.train(); self.ema.train()
        xs, ages = self.mem.get()
        if not xs: return None
        sup = torch.stack(xs)
        with _amp(sup):
            ema_out = self.ema(sup); stu_out = self.model(strong_aug(sup))
        w = torch.tensor(ages, device=sup.device).float(); w = torch.exp(-w) / (1 + torch.exp(-w))
        return ((-(ema_out.float().softmax(1) * stu_out.float().log_softmax(1)).sum(1)) * w).mean()

    def __call__(self, x):
        if self.scaler is None: self.scaler = _scaler(x)
        with torch.no_grad():
            self.model.eval(); self.ema.eval()
            with _amp(x): ema_out = self.ema(x).float()
            p = ema_out.softmax(1); pl = p.argmax(1).tolist(); ent = (-(p * torch.log(p + 1e-6)).sum(1)).tolist()
        for i in range(x.size(0)):
            self.mem.add(x[i], pl[i], ent[i]); self.count += 1
            if self.count % self.update_frequency == 0:
                loss = self._loss()
                if loss is not None:
                    self.opt.zero_grad(set_to_none=True); self.scaler.scale(loss).backward()
                    self.scaler.step(self.opt); self.scaler.update()
                with torch.no_grad():
                    for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
                        pe.mul_(1 - self.nu).add_(pm.detach(), alpha=self.nu)
        return ema_out


# ---------------------------------------------------------------------------------------------------- ReservoirTTA
class StyleExtractor(nn.Module):
    """Style descriptor of a batch: log channel variance of VGG19 feature layers 2, 5, 7 (rsltta_decisive.StyleExtractor).
    weights="DEFAULT" loads torchvision's VGG19_Weights.DEFAULT, as in the paper's runs; weights=None gives a randomly
    initialized VGG19 (tests only). eps: added to the variance before the log (official log_var: none, 0; research
    code: 1e-12)."""
    def __init__(self, idx=(2, 5, 7), weights="DEFAULT", device=None, eps=0.0):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights
        vgg = vgg19(weights=VGG19_Weights.DEFAULT if weights == "DEFAULT" else weights).features[:max(idx) + 1].eval().requires_grad_(False)
        self.vgg = nn.Sequential(*[nn.ReLU() if isinstance(l, nn.ReLU) else l for l in vgg.children()]).to(device)
        self.idx = idx; self.norm = Normalize().to(device); self.eps = eps

    @torch.no_grad()
    def forward(self, x):
        h, out = self.norm(x.float()), []
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if i in self.idx:
                v = torch.var(h.float(), dim=(0, 2, 3)); out.append(torch.log(v + self.eps if self.eps else v))
        return torch.cat(out)[None]


class MIUniform(nn.Module):
    """Online style clustering of ReservoirTTA (centroids = init_style + learned offsets, reservoir feature buffer)."""
    def __init__(self, d, thr, init_style, buf_per_domain=64, max_k=16):
        super().__init__()
        dev = init_style.device
        self.k, self.d, self.thr, self.max_k, self.per = 1, d, thr, max_k, buf_per_domain
        self.total = 0; self.feats = torch.empty(0, d, device=dev); self.init_style = init_style
        self.delta = nn.Parameter(torch.zeros(1, d, device=dev)); self.opt = torch.optim.AdamW([self.delta], lr=1e-4)

    def update(self, f, valid=True):
        with torch.enable_grad():
            self.opt.zero_grad()
            res = torch.cat([self.feats, f]); scores = -torch.cdist(res, self.delta + self.init_style)
            new = False
            if valid and (-scores[-1]).amin() > self.thr and self.k < self.max_k:
                self.k += 1; new = True
                self.delta = nn.Parameter(torch.cat([self.delta.data, f - self.init_style])); self.opt = torch.optim.AdamW([self.delta], lr=1e-4)
                scores = -torch.cdist(res, self.delta + self.init_style)
            probs = scores.softmax(-1); avg = probs.mean(0)
            loss = (-(probs * scores.log_softmax(-1)).sum(-1)).mean() + (avg * torch.log(avg + 1e-8)).sum()
            loss.backward(); self.opt.step(); self.opt.zero_grad()
        p = probs[-1].detach(); idx = int(p.argmax())
        if self.feats.size(0) < self.per * self.k: self.feats = torch.cat([self.feats, f])
        else:
            j = random.randint(0, max(0, self.total - 1))
            if j < self.per * self.k: self.feats[j] = f[0]
            if self.total > 10 * self.per * self.k: self.total = self.per * self.k
        self.total += 1
        return idx, p, new


@torch.no_grad()
def reservoir_init(se, make_loader, bs, n_feats=1000, n_source=None):
    """(init_style, threshold) from n_feats style features of shuffled batches of clean training images.
    make_loader(bs) must return a shuffled loader of (images in [0, 1], labels) with the evaluation transform.
    n_source None (research code, rsltta_decisive.reservoir_init): the whole training set; make_loader is called again
    whenever an epoch ends before n_feats features are collected.
    n_source N (official, cfg.SOURCE.NUM_SAMPLES = 2000 in roid_reservoir.yaml): a fixed subset of min(N, len) samples
    drawn once with python `random` exactly as the official get_source_loader (random.sample of the dataset's samples:
    same positions as random.sample(range(len), N)), served by ONE shuffled loader (batch bs, drop_last False) that is
    iterated epoch after epoch, as Plug_in_Bowl.initialize; make_loader(bs) is called once, for its dataset and its
    loader settings."""
    dev = next(se.parameters()).device; feats = []
    if n_source is not None:
        ld = make_loader(bs); ds = ld.dataset
        idx = random.sample(range(len(ds)), min(int(n_source), len(ds)))
        sub = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=bs, shuffle=True, drop_last=False,
                                          num_workers=ld.num_workers, pin_memory=ld.pin_memory, collate_fn=ld.collate_fn,
                                          persistent_workers=ld.persistent_workers)
        make_loader = lambda _bs: sub
    while len(feats) < n_feats:
        for x, _ in make_loader(bs):
            feats.append(se(x.to(dev)))
            if len(feats) >= n_feats: break
    F_ = torch.cat(feats); D = torch.cdist(F_, F_); tri = D.triu(1); thr = torch.quantile(tri[tri > 0], 0.999)
    return F_.mean(0, keepdim=True), float(thr)


class ReservoirTTA:
    """ReservoirTTA wrapped around ROID (research name "res_roid"): one set of BN affine parameters, optimizer state and
    class probabilities per style cluster. Arguments:
      batch_size  nominal batch size of the stream (research: CFG["BATCH_SIZE"]; also ROID's loss divisor). Given: the
                  reservoir initialization runs in the constructor (run.make_method passes the stream's nominal batch
                  size). None: size of the first batch, initialization at the first call or at prepare().
      make_loader callable bs -> shuffled loader of clean training images (needed unless `init` is given).
      init        precomputed (init_style, threshold) from reservoir_init, optional.
      style       StyleExtractor to use, optional (default: a new one with VGG19_Weights.DEFAULT; log variance without eps
                  as the official log_var, with 1e-12 when research=True).
      buf_per_domain  reservoir features per cluster (None: 64 = SIZE_OF_BUFFER 1024 / MAX_NUM_MODELS 16 of every
                  official roid_reservoir.yaml; research code: 4).
      source_samples  size of the fixed source subset of the initialization (official SOURCE.NUM_SAMPLES 2000; ignored
                  when research=True: whole training set).
      research    True: the research code's behaviour (rsltta_decisive.ReservoirROID; tests/equivalence_roid_rotta.py):
                  full ROID base learner (consistency + prior correction, 1e-12 min-max, no skip, SGD without Nesterov),
                  prior-corrected output, a new cluster copies the class probabilities of its parent, 4 features per
                  cluster, initialization from the whole training set, 1e-12 in the log variance."""
    def __init__(self, src, K, opt="sgd", lr=1e-4, batch_size=None, make_loader=None, init=None, style=None,
                 buf_per_domain=None, max_k=16, source_samples=2000, research=False):
        self.research, self.K = research, K
        if research: self.base = ROID(src, K, opt, lr, batch_size=batch_size, research=True)
        else:   # official base learner (roid_reservoir.yaml): no consistency loss, no prior correction; skip rule
            self.base = ROID(src, K, opt, lr, batch_size=batch_size, consistency=False, prior_correction=False,
                             minmax_eps=0.0, skip_zero_weights=True)
        self.se = style if style is not None else StyleExtractor(device=self.base.params[0].device, eps=1e-12 if research else 0.0)
        if buf_per_domain is None: buf_per_domain = 4 if research else 1024 // 16
        self.n_source = None if research else source_samples
        self.make_loader, self.bs, self.buf, self.max_k = make_loader, (None if batch_size is None else int(batch_size)), buf_per_domain, max_k
        self.cl = None
        if batch_size is not None or init is not None: self._init(init)
        self.theta = [[p.detach().clone() for p in self.base.params]]
        self.opts = [copy.deepcopy(self.base.opt.state_dict())]; self.cprobs = [self.base.class_probs.clone()]
        self.mem_id = 0; self.n_switches = 0

    def prepare(self, batch_size=None):
        """Run the reservoir initialization now (eagerly), e.g. before timing (bench.py). batch_size: the nominal batch
        size, if not given at construction (it must agree when both are given). Idempotent; returns self. In run.py jobs
        the initialization runs in the constructor, so its cost is part of runtime_s; bench.py calls prepare() before
        its timer, so its per-batch times exclude it."""
        if batch_size is not None:
            if self.bs is not None and self.bs != int(batch_size):
                raise ValueError(f"ReservoirTTA.prepare: batch size {batch_size} != nominal batch size {self.bs}")
            self.bs = int(batch_size)
        if self.bs is None: raise ValueError("ReservoirTTA.prepare: the nominal batch size is unknown (pass batch_size)")
        if self.base.batch_size is None: self.base.batch_size = self.bs
        if self.cl is None: self._init()
        return self

    def _init(self, init=None):
        if init is None: init = reservoir_init(self.se, self.make_loader, self.bs, n_source=self.n_source)
        init_style, thr = init
        self.cl = MIUniform(init_style.shape[1], thr, init_style, self.buf, self.max_k)

    def _set(self, ps):
        with torch.no_grad():
            for p, q in zip(self.base.params, ps): p.copy_(q)

    def _score(self, x):
        with torch.no_grad(), _amp(x): o = self.base.model(x).float()
        pr = o.softmax(1); avg = pr.mean(0)
        return float(-(pr * o.log_softmax(1)).sum(1).mean() + (avg * torch.log(avg + 1e-8)).sum())

    def __call__(self, x):
        if self.bs is None: self.bs = len(x)
        if self.base.batch_size is None: self.base.batch_size = self.bs
        if self.cl is None: self._init()
        f = self.se(x)
        idx, prob, new = self.cl.update(f, valid=len(x) == self.bs)
        if new:   # new cluster: BN affine parameters and optimizer state of the existing cluster that fits this batch best
            sc = []
            for th in self.theta: self._set(th); sc.append(self._score(x))
            b = int(np.argmin(sc))
            self.theta.append([t.clone() for t in self.theta[b]]); self.opts.append(copy.deepcopy(self.opts[b]))
            # class probabilities: official add_reservoir_mi copies only parameters and optimizer state, the class-prob
            # EMA of a new cluster is one of the MAX_NUM_MODELS uniform vectors made in __init__; research: parent's copy
            self.cprobs.append(self.cprobs[b].clone() if self.research else torch.full_like(self.cprobs[0], 1.0 / self.K))
        if idx != self.mem_id: self.n_switches += 1
        self.mem_id = idx
        # prediction: parameters mixed by the cluster probabilities
        mix = [sum(prob[k] * self.theta[k][j] for k in range(len(self.theta))) for j in range(len(self.base.params))]
        self._set(mix)
        with torch.no_grad(), _amp(x): out = self.base.model(x).float()
        # adaptation of the selected cluster (one ROID step; its own output is not used)
        self._set(self.theta[idx]); self.base.opt.load_state_dict(self.opts[idx]); self.base.class_probs = self.cprobs[idx]
        self.base(x)
        self.theta[idx] = [p.detach().clone() for p in self.base.params]
        self.opts[idx] = copy.deepcopy(self.base.opt.state_dict()); self.cprobs[idx] = self.base.class_probs
        # official (USE_PRIOR_CORRECTION False): the mixed-parameter logits; research: prior correction as in ROID
        return self.base._output(out)
