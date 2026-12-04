"""Round-3 checks: ReservoirTTA (lac/roid_rotta.py), SAR and EATA (lac/extra_baselines.py) follow the official code.
CPU, tiny random ResNet-18 (K = 5), random VGG19 (no download), no data, no research code:
  python tests/test_r3_baselines_official.py

Vendored official code (TEST ONLY, below; copied from the repositories with device handling (.cuda()), logging /
print, torch.jit.script, the unused bookkeeping (cluster losses, sample counters, unused assignments) and the
non-ResNet branches removed; the dataset object of get_source_loader replaced by a torch Subset with the same
random.sample rule; the CPU branch (non-mixed-precision) of every forward_and_adapt):
  * LTS5/ReservoirTTA @ f87664096f223fafc8fb04d072030606cb0049fb
      https://github.com/LTS5/ReservoirTTA/blob/f87664096f223fafc8fb04d072030606cb0049fb/methods/roid_reservoirtta.py
        (ROID_ReservoirTTA.loss_calculation, forward_and_adapt non-mixed-precision branch, configure_model,
        collect_params; cfgs/imagenet_c/resnet50/roid_reservoir.yaml: USE_CONSISTENCY False, USE_PRIOR_CORRECTION False,
        MAX_NUM_MODELS 16, SIZE_OF_BUFFER 1024, SOURCE.NUM_SAMPLES 2000; conf.py: OPTIM.NESTEROV True)
      .../methods/reservoirtta_utils.py (Plug_in_Bowl.initialize / clustering, Plug_in_Reservoir add_reservoir_mi /
        forward / update_kth_model, clone_params, set_bn_params, log_var, StyleExtractor, MI_Uniform.update)
      .../datasets/data_loading.py (get_source_loader: random.sample subset, shuffle=True, drop_last=False)
      .../utils/losses.py (Entropy, SoftLikelihoodRatio), .../utils/misc.py (ema_update_model)
  * mr-eggplant/SAR @ 20f6e24b17525f34503510afccedc0629b67b7c4: sar.py (SAR, forward_and_adapt_sar, update_ema,
      collect_params, configure_model, copy/load_model_and_optimizer), sam.py (SAM), main.py (SAM(params, SGD, lr,
      momentum=0.9))
  * mr-eggplant/EATA @ f739b3668cc7617e9b9f1979c1a358497a3472c3: eata.py (EATA.forward, forward_and_adapt_eata,
      update_model_probs, collect_params, configure_model), main.py lines 141-171 (Fisher computation)

Checks, one by one:
  A0 configuration: ROID / ReservoirTTA SGD Nesterov (research=True: not); ReservoirTTA base ROID without consistency /
     prior correction, no 1e-12, skip rule; 64 features per cluster (research: 4); 2000 source samples; no log-var eps.
  A1 MIUniform buffer of 64 per cluster.
  A2 initialization from a fixed 2000-sample subset (random.sample, one shuffled loader) = vendored official initialize.
  A3 ReservoirTTA = vendored official ROID_ReservoirTTA over a stream with new clusters, a batch of one and a short batch.
  A4 a new cluster starts from uniform class probabilities (research=True: the parent's).
  A5 the base learner draws no strong augmentation and no prior correction (research=True: both).
  A6 zero-weight skip (batch of one: NaN weights): no step, no weight ensembling; standalone ROID still steps.
  B1 SAR adapts the BN layers outside layer4 only (= official collect_params); layer4 stays at the source values.
  B2 SAR = vendored official SAR over a stream with empty filters and model resets (momentum survives a reset).
  B3 SAR, empty filter: the parameters move by the SGD momentum (research=True: they do not).
  B4 SAR, the loss EMA survives a reset (research=True: None).
  C1 EATA d_margin 0.05 and the step rule (= vendored official forward_and_adapt_eata, incl. batches whose redundancy
     filter empties the batch: no step).
  C2 EATA Fisher on exactly 2000 images (= vendored official main.py loop on a 2000-image subset).
"""
import copy, math, os, random, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as transforms
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lac import data as D, roid_rotta as RR, extra_baselines as XB

torch.manual_seed(0)
K = 5
src = D.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():
    if isinstance(m, nn.BatchNorm2d): m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)


def maxdiff(A, B): return max((a - b).abs().max().item() for a, b in zip(A, B))


# ====================================================================================================================
# vendored official ReservoirTTA (LTS5/ReservoirTTA @ f876640, see the module docstring)
# ====================================================================================================================
def off_entropy(logits): return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)                 # utils/losses.py


def off_slr(logits, clip=0.99, eps=1e-5):                                                             # utils/losses.py
    probs = logits.softmax(1)
    probs = torch.clamp(probs, min=0.0, max=clip)
    return - (probs * torch.log((probs / (torch.ones_like(probs) - probs)) + eps)).sum(1)


def ema_update_model(model_to_update, model_to_merge, momentum, device, update_all=False):           # utils/misc.py
    if momentum < 1.0:
        for param_to_update, param_to_merge in zip(model_to_update.parameters(), model_to_merge.parameters()):
            if param_to_update.requires_grad or update_all:
                param_to_update.data = momentum * param_to_update.data + (1 - momentum) * param_to_merge.data.to(device)
    return model_to_update


@torch.no_grad()
def update_model_probs(x_ema, x, momentum=0.9): return momentum * x_ema + (1 - momentum) * x


def clone_params(input_params):
    params = []
    for p in input_params: params.append(p.data.clone())
    return params


def set_bn_params(bn_params, target_params):
    for curr_p, tgt_p in zip(bn_params, target_params): curr_p.data.zero_().add_(tgt_p)


def log_var(features):
    var = torch.var(features, dim=(0, 2, 3))
    var = torch.log(var)
    return var[None, ...]


class OffStyle(nn.Module):        # StyleExtractor, style_format LOGVAR (VGG given: the port's random VGG19)
    def __init__(self, vgg, style_idx=(2, 5, 7)):
        super().__init__()
        self.vgg = copy.deepcopy(vgg); self.style_idx = style_idx
        self.transform = transforms.Compose([transforms.Normalize(torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225]))])
        self.features = {}
        for s_idx in self.style_idx: self.vgg[s_idx].register_forward_hook(self.get_hook(s_idx))

    def get_hook(self, layer_name):
        def hook(module, args, output):
            with torch.no_grad(): self.features[layer_name] = output
        return hook

    @torch.no_grad()
    def forward(self, x):
        x = self.transform(x); self.vgg(x)
        return torch.cat([log_var(self.features[idx]) for idx in self.style_idx], dim=1)


@torch.no_grad()
def off_initialize(domain_extractor, dataset, batch_size, num_samples, quantile_thr=0.999):
    """Plug_in_Bowl.initialize with get_source_loader(num_samples=...) (subset by random.sample, shuffled loader)."""
    nr_src_samples = len(dataset); nr_reduced = min(num_samples, nr_src_samples)
    samples = random.sample(list(range(nr_src_samples)), nr_reduced)        # source_dataset.samples = random.sample(...)
    source_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, samples), batch_size=batch_size,
                                                shuffle=True, num_workers=0, drop_last=False)
    all_feats = torch.Tensor()
    while len(all_feats) < 1000:
        for data in source_loader:
            x = data[0]
            domain_vec = domain_extractor(x)
            all_feats = torch.cat([all_feats, domain_vec])
            if len(all_feats) >= 1000: break
    mean_style = all_feats.mean(0, keepdim=True)
    pairwise_dists = torch.cdist(all_feats, all_feats)
    upper_tri_dists = pairwise_dists.triu(diagonal=1)
    valid_dists = upper_tri_dists[upper_tri_dists > 0]
    thr = torch.quantile(valid_dists, q=quantile_thr)
    return mean_style, thr


class OffMI(nn.Module):           # MI_Uniform, memory_updates 'reservoir'
    def __init__(self, k, d, thr, reservoir_size_per_domain, init_style, max_num_of_reservoirs=16):
        super().__init__()
        self.k, self.d, self.thr, self.max_num_of_reservoirs = k, d, thr, max_num_of_reservoirs
        self.memory_updates = 'reservoir'; self.reservoir_size_per_domain = reservoir_size_per_domain
        self.count_reset_ratio = 10; self.total_counts = 0
        self.register_buffer("reservoir_feats", torch.empty(0, d)); self.register_buffer("init_style", init_style)
        self.delta_centroids = torch.nn.Parameter(torch.zeros(self.k, self.d), requires_grad=True)
        self.optimizer = torch.optim.AdamW(params=[self.delta_centroids], lr=1e-4)

    def create_new_centroid(self, feats):
        self.delta_centroids = torch.nn.Parameter(torch.cat([self.delta_centroids.data, feats - self.init_style]), requires_grad=True)
        self.optimizer = torch.optim.AdamW(params=[self.delta_centroids], lr=1e-4)

    def update(self, feats, is_valid_batch: bool = True):
        self.optimizer.zero_grad()
        centroids = self.delta_centroids + self.init_style
        reservoir = torch.cat([self.reservoir_feats, feats], dim=0)
        scores = -torch.cdist(reservoir, centroids)
        new_cluster = False
        if is_valid_batch:
            with torch.no_grad():
                min_dist = (-scores[-1]).amin()
                if min_dist > self.thr and ((self.k < self.max_num_of_reservoirs)):
                    self.k += 1
                    new_cluster = True
            if new_cluster:
                self.create_new_centroid(feats)
                centroids = self.delta_centroids + self.init_style
                scores = -torch.cdist(reservoir, centroids)
        probs = F.softmax(scores, dim=-1)
        avg_probs = probs.mean(dim=0)
        log_probs = F.log_softmax(scores, dim=-1)
        entropy = torch.sum(-probs * log_probs, dim=-1).mean()
        class_marginal = torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        loss = entropy + class_marginal
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        with torch.no_grad():
            probs_models = probs[-1:]
            model_idx = torch.argmax(probs_models, dim=-1)[0]
            if self.reservoir_feats.size(0) < self.reservoir_size_per_domain * self.k:
                self.reservoir_feats = torch.cat([self.reservoir_feats, feats], dim=0)
            else:
                replace_index = random.randint(0, self.total_counts - 1)
                if replace_index < self.reservoir_size_per_domain * self.k:
                    self.reservoir_feats[replace_index] = feats[0]
                if self.total_counts > self.count_reset_ratio * self.reservoir_size_per_domain * self.k:
                    self.total_counts = self.reservoir_size_per_domain * self.k
            self.total_counts += 1
        return model_idx, probs_models.detach(), new_cluster


class OffReservoir:               # Plug_in_Reservoir, init_method 'mi', ensembling True
    def __init__(self, ptr_bn_params, optimizer, model):
        self.ensembling = True; self.model = model; self.ptr_bn_params = ptr_bn_params
        with torch.no_grad(): self.bn_params = clone_params(self.ptr_bn_params)
        self.bn_params_reservoir = [copy.deepcopy(self.bn_params)]
        self.optimizer_reservoir = [copy.deepcopy(optimizer.state_dict())]

    @torch.no_grad()
    def add_reservoir_mi(self, x):
        best_idx = 0; min_ent = torch.inf
        for i in range(len(self.bn_params_reservoir)):
            self.forward(i, None, emsembling=False)
            pred = self.model(x)
            ent = off_entropy(pred).mean()
            probs = F.softmax(pred, dim=-1)
            avg_probs = probs.mean(dim=0)
            class_marginal = torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
            if ent + class_marginal < min_ent:
                best_idx = i; min_ent = (ent + class_marginal).clone()
        self.bn_params_reservoir.append(clone_params(self.bn_params_reservoir[best_idx]))
        self.optimizer_reservoir.append(copy.deepcopy(self.optimizer_reservoir[best_idx]))

    @torch.no_grad()
    def forward(self, model_idx, model_prob, emsembling=False):
        if not emsembling or not self.ensembling:
            set_bn_params(self.ptr_bn_params, self.bn_params_reservoir[model_idx])
        else:
            ensembled_weights = []
            for curr_param_weights in zip(*self.bn_params_reservoir):
                curr_param_weights = model_prob * torch.stack(curr_param_weights, dim=-1)
                ensembled_weights.append(torch.sum(curr_param_weights, dim=-1))
            set_bn_params(self.ptr_bn_params, ensembled_weights)

    def update_kth_model(self, model_idx, model_idx_prob, curr_optimizer=None):
        k = model_idx; p = model_idx_prob
        for param_k_model, curr_param in zip(self.bn_params_reservoir[k], self.ptr_bn_params):
            param_k_model.mul_(1 - p).add_((p) * curr_param)
        if curr_optimizer is not None: self.optimizer_reservoir[k] = curr_optimizer.state_dict()


class OffReservoirROID:           # ROID_ReservoirTTA (resnet, use_weighting True, consistency / prior correction False)
    def __init__(self, model, num_classes, batch_size, lr, init_style, thr, vgg, per=64, max_num=16):
        self.model = copy.deepcopy(model); self.num_classes = num_classes; self.batch_size = batch_size
        self.model.eval(); self.model.requires_grad_(False)                         # configure_model
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
        self.params = [p for nm, m in self.model.named_modules() if isinstance(m, nn.BatchNorm2d)   # collect_params
                       for np_, p in m.named_parameters() if np_ in ['weight', 'bias'] and p.requires_grad]
        self.optimizer = torch.optim.SGD(self.params, lr=lr, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True)
        self.momentum_src, self.momentum_probs, self.temperature = 0.99, 0.9, 1 / 3
        self.class_probs_ema = []
        for _ in range(max_num): self.class_probs_ema.append(1 / self.num_classes * torch.ones(self.num_classes))
        self.src_model = copy.deepcopy(self.model)
        for param in self.src_model.parameters(): param.detach_()
        self.domain_extractor = OffStyle(vgg)
        self.online_cluster = OffMI(1, init_style.shape[1], thr, per, init_style, max_num)
        self.student = OffReservoir(self.params, self.optimizer, self.model)
        self.model_idx = 0; self.model_prob = None; self.performed = []; self.new_flags = []

    def clustering(self, x):                                                        # Plug_in_Bowl.clustering
        with torch.no_grad(): style_vector = self.domain_extractor(x)
        model_idx, model_prob, new_cluster = self.online_cluster.update(style_vector, len(x) == self.batch_size)
        if new_cluster: self.student.add_reservoir_mi(x)
        self.model_idx = int(model_idx); self.model_prob = model_prob; self.new_flags.append(new_cluster)

    def loss_calculation(self, imgs_test):
        self.clustering(imgs_test)
        with torch.no_grad():
            self.student.forward(self.model_idx, self.model_prob, emsembling=True)
            ensembled_outputs = self.model(imgs_test)
        self.student.forward(self.model_idx, self.model_prob, emsembling=False)
        self.optimizer.load_state_dict(self.student.optimizer_reservoir[self.model_idx])
        self.optimizer.zero_grad()
        outputs = self.model(imgs_test)
        with torch.no_grad():
            weights_div = 1 - F.cosine_similarity(self.class_probs_ema[self.model_idx].unsqueeze(dim=0), outputs.softmax(1), dim=1)
            weights_div = (weights_div - weights_div.min()) / (weights_div.max() - weights_div.min())
            mask = weights_div < weights_div.mean()
            weights_cert = - off_entropy(logits=outputs)
            weights_cert = (weights_cert - weights_cert.min()) / (weights_cert.max() - weights_cert.min())
            weights = torch.exp(weights_div * weights_cert / self.temperature)
            weights[mask] = 0.
            perform_update = sum(weights) > 0
            self.class_probs_ema[self.model_idx] = update_model_probs(x_ema=self.class_probs_ema[self.model_idx], x=outputs.softmax(1).mean(0), momentum=self.momentum_probs)
        if perform_update:
            loss_out = off_slr(logits=outputs)
            loss_out = loss_out * weights
            loss_out = loss_out[~mask]
            loss = loss_out.sum() / self.batch_size
        return ensembled_outputs, loss if perform_update else torch.Tensor([0.]), perform_update

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        outputs, loss, perform_update = self.loss_calculation(x)
        if perform_update:
            loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad()
        if perform_update:
            self.model = ema_update_model(model_to_update=self.model, model_to_merge=self.src_model, momentum=self.momentum_src, device="cpu")
        self.performed.append(bool(perform_update))
        self.student.update_kth_model(self.model_idx, 1.0, self.optimizer)
        return outputs


# ====================================================================================================================
# vendored official SAR (mr-eggplant/SAR @ 20f6e24: sar.py, sam.py)
# ====================================================================================================================
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                                       for group in self.param_groups for p in group["params"] if p.grad is not None]), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def sar_update_ema(ema, new_data):
    if ema is None: return new_data
    with torch.no_grad(): return 0.9 * ema + (1 - 0.9) * new_data


@torch.enable_grad()
def forward_and_adapt_sar(x, model, optimizer, margin, reset_constant, ema):
    optimizer.zero_grad()
    outputs = model(x)
    entropys = off_entropy(outputs)
    filter_ids_1 = torch.where(entropys < margin)
    entropys = entropys[filter_ids_1]
    loss = entropys.mean(0)
    loss.backward()
    optimizer.first_step(zero_grad=True)
    entropys2 = off_entropy(model(x))
    entropys2 = entropys2[filter_ids_1]
    filter_ids_2 = torch.where(entropys2 < margin)
    loss_second = entropys2[filter_ids_2].mean(0)
    if not np.isnan(loss_second.item()):
        ema = sar_update_ema(ema, loss_second.item())
    loss_second.backward()
    optimizer.second_step(zero_grad=True)
    reset_flag = False
    if ema is not None:
        if ema < 0.2: reset_flag = True                    # (print removed)
    return outputs, ema, reset_flag


def sar_collect_params(model):
    params, names = [], []
    for nm, m in model.named_modules():
        if 'layer4' in nm: continue
        if 'blocks.9' in nm: continue
        if 'blocks.10' in nm: continue
        if 'blocks.11' in nm: continue
        if 'norm.' in nm: continue
        if nm in ['norm']: continue
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for np_, p in m.named_parameters():
                if np_ in ['weight', 'bias']: params.append(p); names.append(f"{nm}.{np_}")
    return params, names


def sar_configure_model(model):
    model.train(); model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)): m.requires_grad_(True)
    return model


class OffSAR(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False, margin_e0=0.4 * math.log(1000), reset_constant_em=0.2):
        super().__init__()
        self.model, self.optimizer, self.steps, self.episodic = model, optimizer, steps, episodic
        self.margin_e0, self.reset_constant_em, self.ema = margin_e0, reset_constant_em, None
        self.model_state, self.optimizer_state = copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.optimizer.state_dict())
        self.n_resets = 0

    def forward(self, x):
        for _ in range(self.steps):
            outputs, ema, reset_flag = forward_and_adapt_sar(x, self.model, self.optimizer, self.margin_e0, self.reset_constant_em, self.ema)
            if reset_flag:
                self.reset(); self.n_resets += 1
            self.ema = ema
        return outputs

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)   # load_model_and_optimizer
        self.optimizer.load_state_dict(self.optimizer_state)
        self.ema = None


# ====================================================================================================================
# vendored official EATA (mr-eggplant/EATA @ f739b36: eata.py)
# ====================================================================================================================
def eata_update_model_probs(current_model_probs, new_probs):
    if current_model_probs is None:
        if new_probs.size(0) == 0: return None
        with torch.no_grad(): return new_probs.mean(0)
    if new_probs.size(0) == 0:
        with torch.no_grad(): return current_model_probs
    with torch.no_grad(): return 0.9 * current_model_probs + (1 - 0.9) * new_probs.mean(0)


@torch.enable_grad()
def forward_and_adapt_eata(x, model, optimizer, fishers, e_margin, current_model_probs, fisher_alpha=50.0, d_margin=0.05, scale_factor=2, num_samples_update=0):
    outputs = model(x)
    entropys = off_entropy(outputs)
    filter_ids_1 = torch.where(entropys < e_margin)
    ids1 = filter_ids_1
    ids2 = torch.where(ids1[0] > -0.1)
    entropys = entropys[filter_ids_1]
    if current_model_probs is not None:
        cosine_similarities = F.cosine_similarity(current_model_probs.unsqueeze(dim=0), outputs[filter_ids_1].softmax(1), dim=1)
        filter_ids_2 = torch.where(torch.abs(cosine_similarities) < d_margin)
        entropys = entropys[filter_ids_2]
        ids2 = filter_ids_2
        updated_probs = eata_update_model_probs(current_model_probs, outputs[filter_ids_1][filter_ids_2].softmax(1))
    else:
        updated_probs = eata_update_model_probs(current_model_probs, outputs[filter_ids_1].softmax(1))
    coeff = 1 / (torch.exp(entropys.clone().detach() - e_margin))
    entropys = entropys.mul(coeff)
    loss = entropys.mean(0)
    if fishers is not None:
        ewc_loss = 0
        for name, param in model.named_parameters():
            if name in fishers:
                ewc_loss += fisher_alpha * (fishers[name][0] * (param - fishers[name][1]) ** 2).sum()
        loss += ewc_loss
    stepped = x[ids1][ids2].size(0) != 0
    if x[ids1][ids2].size(0) != 0:
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()
    return outputs, entropys.size(0), filter_ids_1[0].size(0), updated_probs, stepped


def eata_configure_model(model):
    model.train(); model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
    return model


def eata_collect_params(model):
    params, names = [], []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for np_, p in m.named_parameters():
                if np_ in ['weight', 'bias']: params.append(p); names.append(f"{nm}.{np_}")
    return params, names


# ====================================================================================================================
# A. ReservoirTTA
# ====================================================================================================================
BS = 8
style = RR.StyleExtractor(weights=None)            # random VGG19, as the official (no eps)
assert style.eps == 0.0
xg = torch.rand(4, 3, 32, 32)
h = style.norm(xg); feats_manual = []
for i, layer in enumerate(style.vgg):
    h = layer(h)
    if i in (2, 5, 7): feats_manual.append(torch.log(torch.var(h, dim=(0, 2, 3))))
assert torch.equal(style(xg), torch.cat(feats_manual)[None]) and torch.allclose(style(xg), OffStyle(style.vgg)(xg), atol=1e-5)
D_STYLE = style(xg).shape[1]

# ---- A0 configuration
ro = RR.ROID(src, K); ro_r = RR.ROID(src, K, research=True)
assert ro.opt.param_groups[0]["nesterov"] and not ro_r.opt.param_groups[0]["nesterov"]
assert ro.consistency and ro.prior_correction and ro.eps == 1e-12 and not ro.skip_zero       # the ROID row: unchanged
init0 = (torch.zeros(1, D_STYLE), 1.0)
rt = RR.ReservoirTTA(src, K, batch_size=BS, init=init0, style=style)
b = rt.base
assert b.opt.param_groups[0]["nesterov"] and not b.consistency and not b.prior_correction and b.eps == 0.0 and b.skip_zero
assert rt.buf == 64 and rt.cl.per == 64 and rt.n_source == 2000 and rt.max_k == 16
rr = RR.ReservoirTTA(src, K, batch_size=BS, init=init0, style=style, research=True)
assert rr.buf == 4 and rr.n_source is None and rr.base.consistency and rr.base.prior_correction and rr.base.eps == 1e-12
assert not rr.base.skip_zero and not rr.base.opt.param_groups[0]["nesterov"]
print("A0 configuration: ROID / ReservoirTTA SGD Nesterov; ReservoirTTA base ROID without consistency / prior correction, "
      "no 1e-12, skip rule; 64 features per cluster; 2000 source samples; log var without eps (research=True: as before): ok")

# ---- A1 MIUniform buffer of 64 per cluster
cl = RR.MIUniform(D_STYLE, float("inf"), torch.zeros(1, D_STYLE))
assert cl.per == 64
random.seed(0)
for t in range(80): cl.update(torch.randn(1, D_STYLE))
assert cl.k == 1 and cl.feats.size(0) == 64, cl.feats.shape
print("A1 MIUniform keeps 64 reservoir features per cluster (SIZE_OF_BUFFER 1024 / MAX_NUM_MODELS 16): ok")


# ---- A2 initialization from a fixed subset of 2000 source images
class RecDS(torch.utils.data.Dataset):
    def __init__(self, n):
        g = torch.Generator().manual_seed(1); self.x = torch.rand(n, 3, 8, 8, generator=g); self.seen = []
    def __len__(self): return len(self.x)
    def __getitem__(self, i): self.seen.append(int(i)); return self.x[i], 0


class TinyStyle(nn.Module):       # cheap stand-in for VGG19 (reservoir_init only needs se(x) and se.parameters())
    def __init__(self):
        super().__init__(); torch.manual_seed(2); self.conv = nn.Conv2d(3, 6, 3)
    @torch.no_grad()
    def forward(self, x): return torch.log(torch.var(self.conv(x), dim=(0, 2, 3)))[None]


ds = RecDS(2500); tiny = TinyStyle(); n_calls = [0]


def make_loader(bs):
    n_calls[0] += 1; return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True)


random.seed(5); torch.manual_seed(5); port_init = RR.reservoir_init(tiny, make_loader, 64, n_source=2000)
seen_port = set(ds.seen); ds.seen = []
random.seed(5); expected = set(random.sample(range(2500), 2000))
random.seed(5); torch.manual_seed(5); off_init = off_initialize(tiny, ds, 64, 2000)
assert n_calls[0] == 1 and seen_port == expected and set(ds.seen) == expected
assert torch.equal(port_init[0], off_init[0]) and port_init[1] == float(off_init[1]), (port_init[1], float(off_init[1]))
ds.seen = []; random.seed(5); torch.manual_seed(5); RR.reservoir_init(tiny, make_loader, 64)      # research rule
assert len(set(ds.seen)) == 2500
print(f"A2 initialization: 1000 features from a fixed random.sample subset of 2000 of {len(ds)} images, one shuffled "
      f"loader (= vendored official initialize: init_style equal, threshold {port_init[1]:.5f}); research rule uses all: ok")

# ---- A3 ReservoirTTA = vendored official ROID_ReservoirTTA over a stream
g = torch.Generator().manual_seed(123)
DOM = {"a": lambda u: u * 0.6, "b": lambda u: u ** 3, "c": lambda u: (0.5 + 2.0 * (u - 0.5)).clamp(0, 1),
       "d": lambda u: 0.3 + 0.4 * u.mean(1, keepdim=True).expand_as(u)}
PLAN = ["a", "a", "b", "b", "b", "c", "c", "a", "d", "d", "b", "1", "c", "a", "a", "s"]   # "1": one image, "s": 5 images
stream = []
for d in PLAN:
    n = 1 if d == "1" else 5 if d == "s" else BS
    stream.append(DOM["a" if d in "1s" else d](torch.rand(n, 3, 64, 64, generator=g)).contiguous())
init_style = style(DOM["a"](torch.rand(BS, 3, 64, 64, generator=g)))
fs = [style(x) for x in stream if len(x) == BS]
dist = torch.cdist(torch.cat(fs), init_style)[:, 0]
THR = float(dist.median())                          # some batches open clusters, others do not
LR = 1e-3


def run_official():
    random.seed(11); torch.manual_seed(11)
    o = OffReservoirROID(src, K, BS, LR, init_style.clone(), THR, style.vgg)
    outs = [o.forward_and_adapt(x).detach().clone() for x in stream]
    return o, outs


def run_port(research=False):
    """The port over the stream, instrumented (A4 / A5): class probabilities at the start of every base ROID step,
    new-cluster flags, strong_aug / prior_correct calls, and after every batch the selected cluster, the cluster
    parameters and class probabilities."""
    entry_cp, flags, n_aug, n_prior = [], [], [0], [0]
    _call, _aug, _prior, _upd = RR.ROID.__call__, RR.strong_aug, RR.prior_correct, RR.MIUniform.update

    def rec_call(self, x): entry_cp.append(self.class_probs.clone()); return _call(self, x)

    def rec_upd(self, f, valid=True):
        r = _upd(self, f, valid); flags.append(r[2]); return r

    def rec_aug(x, **kw): n_aug[0] += 1; return _aug(x, **kw)

    def rec_prior(o): n_prior[0] += 1; return _prior(o)

    RR.ROID.__call__, RR.strong_aug, RR.prior_correct, RR.MIUniform.update = rec_call, rec_aug, rec_prior, rec_upd
    try:
        random.seed(11); torch.manual_seed(11)
        m = RR.ReservoirTTA(src, K, lr=LR, batch_size=BS, init=(init_style.clone(), THR), style=style, research=research)
        outs, hist = [], []
        for x in stream:
            outs.append(m(x).detach().clone())
            hist.append(dict(idx=m.mem_id, theta=[[t.clone() for t in th] for th in m.theta], cprobs=[c.clone() for c in m.cprobs]))
    finally:
        RR.ROID.__call__, RR.strong_aug, RR.prior_correct, RR.MIUniform.update = _call, _aug, _prior, _upd
    return m, outs, dict(entry_cp=entry_cp, flags=flags, aug=n_aug[0], prior=n_prior[0], hist=hist)


port, P, I = run_port()
port_r, P_r, I_r = run_port(research=True)
flags_off = I["flags"]
off, O = run_official()
md = maxdiff(P, O); scale = max(o.abs().max().item() for o in O)
print(f"A3 ReservoirTTA vs vendored official ROID_ReservoirTTA ({len(stream)} batches, sizes {[len(x) for x in stream]}): "
      f"max |diff| = {md:.2e} (logits up to {scale:.2f}); clusters {port.cl.k} vs {off.online_cluster.k}; "
      f"new-cluster flags {flags_off} ; official perform_update {off.performed}")
assert port.cl.k == off.online_cluster.k >= 3, (port.cl.k, off.online_cluster.k)
assert flags_off == off.new_flags
assert md < 1e-4 * max(1.0, scale), md
assert all(torch.equal(a.argmax(1), b.argmax(1)) for a, b in zip(P, O))
for th, ref in zip(port.theta, off.student.bn_params_reservoir):
    assert maxdiff(th, ref) < 1e-5
assert maxdiff(port.cprobs, off.class_probs_ema[:port.cl.k]) < 1e-6
for so, ref in zip(port.opts, off.student.optimizer_reservoir):      # momentum buffers per cluster
    bufs = [s["momentum_buffer"] for s in so["state"].values()]; rb = [s["momentum_buffer"] for s in ref["state"].values()]
    assert len(bufs) == len(rb) and (not bufs or maxdiff(bufs, rb) < 1e-5)
assert torch.allclose(port.cl.feats, off.online_cluster.reservoir_feats) and port.cl.total == off.online_cluster.total_counts
print("   outputs, cluster parameters, class probabilities, optimizer states and reservoir buffer agree: ok")

# ---- A4 new clusters start from uniform class probabilities
uni = torch.full((K,), 1.0 / K)


def starts_at_creation(info):
    """(class probabilities at the start of the step, uniform?) for every batch that created a cluster and selected it."""
    out = []
    for t, f in enumerate(info["flags"]):
        k_new = sum(info["flags"][:t + 1])           # index of the cluster created at batch t
        if f and info["hist"][t]["idx"] == k_new: out.append(torch.equal(info["entry_cp"][t], uni))
    return out


s_off, s_res = starts_at_creation(I), starts_at_creation(I_r)
assert s_off and all(s_off), s_off
assert s_res and not any(s_res), s_res
print(f"A4 a new cluster starts from uniform class probabilities ({len(s_off)} new clusters selected at creation); "
      f"research=True copies the parent's ({len(s_res)} non-uniform starts): ok")

# ---- A5 base learner without consistency loss and prior correction
assert I["aug"] == 0 and I["prior"] == 0, (I["aug"], I["prior"])
assert I_r["aug"] > 0 and I_r["prior"] > 0
print(f"A5 official base learner: 0 strong augmentations and 0 prior corrections over the stream "
      f"(research=True: {I_r['aug']} / {I_r['prior']}): ok")

# ---- A6 zero-weight skip
t1 = PLAN.index("1")
assert port.base.n_skipped == 1 and off.performed[t1] is False and sum(off.performed) == len(stream) - 1
H = I["hist"]; idx1 = H[t1]["idx"]
assert all(torch.equal(a, b) for a, b in zip(H[t1 - 1]["theta"][idx1], H[t1]["theta"][idx1]))     # no step, no ensembling
assert not torch.equal(H[t1 - 1]["cprobs"][idx1], H[t1]["cprobs"][idx1])                          # class probs EMA updated
r1 = RR.ROID(src, K, batch_size=BS); p0 = [p.detach().clone() for p in r1.params]; r1(stream[t1])
assert r1.n_skipped == 0 and maxdiff(p0, r1.params) > 0                                               # the ROID row still steps
print("A6 zero-weight skip: a batch of one (NaN weights) leaves the cluster's parameters unchanged, updates its class "
      "probabilities (= official perform_update False); the standalone ROID still steps: ok")

# ====================================================================================================================
# B. SAR
# ====================================================================================================================
xs = [torch.rand(BS * 2, 3, 32, 32) * (0.6 + 0.03 * t) for t in range(10)]
mid = copy.deepcopy(src)                              # some samples pass the entropy filters
with torch.no_grad(): mid[1].fc.weight.mul_(3.0)
E0 = 0.4 * math.log(K)
lr_sar = 1e-3

# ---- B1 trainable parameters
sar = XB.SAR(mid, K, lr=lr_sar)
names = {id(p): n for n, p in sar.model.named_parameters()}
om = sar_configure_model(copy.deepcopy(mid)); _, off_names = sar_collect_params(om)
port_names = [names[id(p)] for p in sar.params]
assert port_names == off_names and not any("layer4" in n for n in port_names) and any("layer1" in n for n in port_names)
assert len(XB.SAR(src, K, research=True).params) == 2 * sum(isinstance(m, nn.BatchNorm2d) for m in src.modules())
for x in xs[:3]: sar(x)
l4 = [(n, p) for n, p in sar.model.named_parameters() if "layer4" in n and ("bn" in n or "downsample.1" in n)]
src_sd = dict(mid.named_parameters())
assert l4 and all(torch.equal(p, src_sd[n]) for n, p in l4)
assert any(not torch.equal(p, src_sd[n]) for n, p in sar.model.named_parameters() if "layer1" in n)
print(f"B1 SAR adapts {len(port_names)} BN tensors (stem + layer1-3, = official collect_params); layer4 BN unchanged: ok")


# ---- B2 SAR = vendored official SAR over streams with empty filters and model resets
def official_sar(model_src, margin):
    m = sar_configure_model(copy.deepcopy(model_src)); params, _ = sar_collect_params(m)
    opt = SAM(params, torch.optim.SGD, lr=lr_sar, momentum=0.9)
    return OffSAR(m, opt, margin_e0=margin)


MARG_R = [E0, E0, E0, 0.0, E0, E0, 0.0, E0, E0, E0]


def official_resets(scale):   # per-batch reset counts of the official SAR on a model with fc scaled by `scale`
    m = copy.deepcopy(src)
    with torch.no_grad(): m[1].fc.weight.mul_(scale)
    o = official_sar(m, E0); r = []
    for x, mg in zip(xs, MARG_R): o.margin_e0 = mg; o(x); r.append(o.n_resets)
    return m, r


def adapts_after_reset(rs):   # a reset at batch t, none at t + 1 (a step with the surviving momentum), t + 2 exists
    d = [b - a for a, b in zip([0] + rs[:-1], rs)]
    return any(d[t] > 0 and d[t + 1] == 0 for t in range(len(d) - 2))


for sc in [5.0 + 0.25 * i for i in range(21)]:   # a model whose loss EMA falls below 0.2, then rises above it again
    conf, rs = official_resets(sc)
    if adapts_after_reset(rs): break
assert adapts_after_reset(rs), rs
for label, msrc, margins in (("ordinary", mid, [E0, E0, 0.0, E0, 0.0, 0.0, E0, E0, E0, E0]),
                             (f"fc x{sc}, resets", conf, MARG_R)):
    p_sar, o_sar = XB.SAR(msrc, K, lr=lr_sar), official_sar(msrc, E0)
    A, B, ema_p, ema_o = [], [], [], []
    for x, mg in zip(xs, margins):
        p_sar.e_margin = o_sar.margin_e0 = mg
        A.append(p_sar(x)); B.append(o_sar(x).detach()); ema_p.append(p_sar.ema); ema_o.append(o_sar.ema)
    md = maxdiff(A, B)
    pp = [p.detach() for p in p_sar.params]; op = sar_collect_params(o_sar.model)[0]
    print(f"B2 SAR vs vendored official ({label}): max |diff| = {md:.2e}, params {maxdiff(pp, op):.2e}, "
          f"resets {p_sar.n_resets} vs {o_sar.n_resets}, EMA {['-' if e is None else round(e, 4) for e in ema_p]}")
    assert md < 1e-4 and maxdiff(pp, op) < 1e-6 and p_sar.n_resets == o_sar.n_resets
    assert all((a is None and b is None) or abs(a - b) < 1e-6 for a, b in zip(ema_p, ema_o))
    if "resets" in label:
        # the earlier port (momentum cleared and EMA restarted at a reset) differs from the official code on this stream
        old = XB.SAR(msrc, K, lr=lr_sar, research=True); C = []
        for x, mg in zip(xs, margins): old.e_margin = mg; C.append(old(x))
        print(f"   earlier behaviour (research=True) on the same stream: max |diff| to official = {maxdiff(C, B):.2e} (> 0)")
        assert maxdiff(C, B) > 1e-6
        # the momentum alone: official parameters / EMA rule, but the momentum cleared at every reset
        clr = XB.SAR(msrc, K, lr=lr_sar); _reset = clr.reset
        clr.reset = lambda: (_reset(), clr.opt.load_state_dict(clr.o_state))
        C2 = []
        for x, mg in zip(xs, margins): clr.e_margin = mg; C2.append(clr(x))
        print(f"   momentum cleared at a reset (everything else official): max |diff| to official = {maxdiff(C2, B):.2e} (> 0)")
        assert maxdiff(C2, B) > 1e-6
# official reset keeps the base SGD momentum (SAM.state_dict holds old_p only): check on the vendored code itself
o_sar = official_sar(conf, E0); o_sar(xs[0])
buf_before = [o_sar.optimizer.base_optimizer.state[p]["momentum_buffer"].clone() for p in sar_collect_params(o_sar.model)[0]]
o_sar.reset()
assert all(torch.equal(a, o_sar.optimizer.base_optimizer.state[p]["momentum_buffer"]) for a, p in zip(buf_before, sar_collect_params(o_sar.model)[0]))
print("   official reset restores the model and keeps the SGD momentum buffers (port: same): ok")

# ---- B3 empty filter: the parameters move by the momentum
for research in (False, True):
    s = XB.SAR(mid, K, lr=lr_sar, research=research); s(xs[0])            # one ordinary step builds the momentum
    before = [p.detach().clone() for p in s.params]; bufs = [s.opt.state[p]["momentum_buffer"].clone() for p in s.params]
    s.e_margin = 0.0; ema0 = s.ema; s(xs[1])                              # no sample passes
    after = [p.detach() for p in s.params]
    if research:
        assert all(torch.equal(a, b) for a, b in zip(before, after))
    else:   # SGD with zero gradient: buf <- 0.9 buf, p <- p - lr buf
        exp = [b0 - lr_sar * 0.9 * m for b0, m in zip(before, bufs)]
        assert maxdiff(after, exp) < 1e-7 and maxdiff(after, before) > 0
    assert s.ema == ema0                                                   # NaN loss: EMA unchanged
print("B3 SAR with an empty filter: parameters move by the SGD momentum (p - lr * 0.9 * buf), EMA unchanged; "
      "research=True: no step: ok")

# ---- B4 the loss EMA survives a reset
conf40 = copy.deepcopy(src)                           # very confident model: EMA < 0.2 after the first batch
with torch.no_grad(): conf40[1].fc.weight.mul_(40.0)
for research in (False, True):
    s = XB.SAR(conf40, K, lr=lr_sar, research=research)
    for x in xs[:3]:
        n0 = s.n_resets; s(x)
        if s.n_resets > n0: break
    assert s.n_resets >= 1
    if research: assert s.ema is None
    else: assert s.ema is not None and s.ema < 0.2
print("B4 SAR: after a reset the (low) loss EMA is kept, as SAR.forward (self.ema = ema after reset()); "
      "research=True: None: ok")

# ====================================================================================================================
# C. EATA
# ====================================================================================================================
assert XB.EATA(src, K).d_margin == 0.05
xe = [torch.rand(BS * 2, 3, 32, 32) * (0.6 + 0.03 * t) for t in range(10)]
with torch.no_grad():
    ent0 = XB.softmax_entropy(XB.configure_norm(copy.deepcopy(mid))(xe[0]))
EM = float(ent0.median())                             # about half of the samples pass the entropy filter
torch.manual_seed(4)
fis_list = [(torch.rand_like(p), p.detach().clone()) for p in XB.norm_params(XB.configure_norm(copy.deepcopy(mid)))]
lr_e = 1e-4
port_e = XB.EATA(mid, K, fis_list, fisher_alpha=2000.0, lr=lr_e, e_margin=EM)
om = eata_configure_model(copy.deepcopy(mid)); oparams, onames = eata_collect_params(om)
fis_dict = {n: [f, p0] for n, (f, p0) in zip(onames, fis_list)}
oopt = torch.optim.SGD(oparams, lr_e, momentum=0.9)
probs = None
DM = [0.05, 0.05, 1.01, 0.05, 1.01, 0.05, 0.3, 1.01, 0.05, 1.01]   # 0.05: the official default (redundancy filter)
A, B, steps_off, steps_port, n1s, n2s = [], [], [], [], [], []
for x, dm in zip(xe, DM):
    port_e.d_margin = dm
    before = [p.detach().clone() for p in port_e.params]
    A.append(port_e(x))
    steps_port.append(any(not torch.equal(a, b) for a, b in zip(before, port_e.params)))
    out, n2, n1, probs, st = forward_and_adapt_eata(x, om, oopt, fis_dict, EM, probs, fisher_alpha=2000.0, d_margin=dm)
    B.append(out.detach()); steps_off.append(st); n1s.append(n1); n2s.append(n2)
md = maxdiff(A, B)   # not 0 only because the port writes exp(-(e - E0)) and the official 1 / exp(e - E0) (checked: 0 otherwise)
print(f"C1 EATA vs vendored official forward_and_adapt_eata: max |diff| = {md:.2e}; reliable {n1s}, reliable and "
      f"non-redundant {n2s}; official steps {steps_off}")
assert md < 1e-4 and steps_port == steps_off
assert any(a > 0 and b == 0 for a, b in zip(n1s, n2s)), "need a batch whose redundancy filter empties it"
assert all(st == (b > 0) for st, b in zip(steps_off, n2s))
assert maxdiff([p.detach() for p in port_e.params], oparams) < 1e-6 and torch.allclose(port_e.probs, probs)
print("   EATA d_margin default 0.05; a step iff a sample passes both filters (no Fisher-only step): ok")

# ---- C2 Fisher on exactly 2000 images
g2 = torch.Generator().manual_seed(9)
fds = torch.utils.data.TensorDataset(torch.rand(2100, 3, 32, 32, generator=g2), torch.zeros(2100, dtype=torch.long))
fis_port = XB.compute_fisher(src, torch.utils.data.DataLoader(fds, batch_size=64, shuffle=False), 2000, "cpu")
subnet = eata_configure_model(copy.deepcopy(src)); params, _ = eata_collect_params(subnet)
ewc_optimizer = torch.optim.SGD(params, 0.001); fishers = {}
fisher_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(fds, range(2000)), batch_size=64, shuffle=False)
for iter_, (images, targets) in enumerate(fisher_loader, start=1):          # main.py lines 152-169
    outputs = subnet(images)
    _, targets = outputs.max(1)
    loss = nn.CrossEntropyLoss()(outputs, targets)
    loss.backward()
    for name, param in subnet.named_parameters():
        if param.grad is not None:
            if iter_ > 1: fisher = param.grad.data.clone().detach() ** 2 + fishers[name][0]
            else: fisher = param.grad.data.clone().detach() ** 2
            if iter_ == len(fisher_loader): fisher = fisher / iter_
            fishers.update({name: [fisher, param.data.clone().detach()]})
    ewc_optimizer.zero_grad()
_, fnames = eata_collect_params(subnet)
off_f = [fishers[n] for n in fnames]
rel = max(((a[0] - b[0]).abs().max() / b[0].abs().max().clamp_min(1e-30)).item() for a, b in zip(fis_port, off_f))
assert rel < 1e-4 and all(torch.equal(a[1], b[1]) for a, b in zip(fis_port, off_f)), rel
print(f"C2 EATA Fisher on exactly 2000 images (31 x 64 + 16) = official main.py loop (max rel. diff {rel:.2e}): ok")
print("test_r3_baselines_official: all ok")
