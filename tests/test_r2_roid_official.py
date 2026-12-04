"""Round-2 checks of ROID / RoTTA / ReservoirTTA (lac/roid_rotta.py), CPU, no data, no external code:
  python tests/test_r2_roid_official.py

1. ROID against a reference written from the ROID authors' forward_and_adapt (mariodoebler/test-time-adaptation,
   classification/methods/roid.py, loss_calculation + forward_and_adapt; non-mixed-precision branch, use_weighting /
   use_prior_correction / use_consistency on): weights under no_grad, loss terms divided by the NOMINAL batch size
   self.batch_size, weight ensembling of the trainable (BN affine) parameters (ema_update_model, update_all=False),
   prior correction multiplying the logits in place. Loss helpers as utils/losses.py (SoftLikelihoodRatio,
   SymmetricCrossEntropy, Entropy). Same network, inputs, random state and augmentation; a stream with short batches in
   the middle and at the end. The optimizer is the official setup_optimizer with the conf.py defaults (SGD momentum 0.9,
   Nesterov; round 3: the port's SGD is Nesterov too, the research code's was not).
2. The nominal batch size matters (dividing by the actual batch size of a short batch gives different later outputs),
   and logit vs. probability prior correction do not have the same argmax in general.
3. RoTTA: memory items are copies (no view of a test batch); outputs identical to storing views.
4. ReservoirTTA.prepare(): eager initialization, idempotent, batch-size checks, same outputs as lazy initialization;
   run.make_method passes the nominal batch size to ROID and ReservoirTTA.
"""
import copy, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lac import data as D, roid_rotta as RR, baselines as BL
import run

torch.manual_seed(0)
K, BS = 10, 16
src = D.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():
    if isinstance(m, nn.BatchNorm2d): m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)
g = torch.Generator().manual_seed(5)
SIZES = [BS, BS, 7, BS, BS, 11, BS, 5]                      # short batches in the middle and at the end
xs = [(torch.rand(n, 3, 64, 64, generator=g) * (0.5 + 0.1 * t)).clamp(0, 1) for t, n in enumerate(SIZES)]


# ------------------------------------------------------------------ reference: the official forward_and_adapt
def softmax_entropy(logits): return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def symmetric_cross_entropy(x, x_ema, alpha=0.5):
    return -(1 - alpha) * (x_ema.softmax(1) * x.log_softmax(1)).sum(1) - alpha * (x.softmax(1) * x_ema.log_softmax(1)).sum(1)


def self_likelihood_ratio_loss(logits, clip=0.99, eps=1e-5):
    probs = logits.softmax(1)
    probs = torch.clamp(probs, min=0.0, max=clip)
    return -(probs * torch.log((probs / (torch.ones_like(probs) - probs)) + eps)).sum(1)


def update_model_probs(x_ema, x, momentum=0.9): return momentum * x_ema + (1 - momentum) * x


def ema_update_model(model_to_update, model_to_merge, momentum, device, update_all=False):
    if momentum < 1.0:
        for param_to_update, param_to_merge in zip(model_to_update.parameters(), model_to_merge.parameters()):
            if param_to_update.requires_grad or update_all:
                param_to_update.data = momentum * param_to_update.data + (1 - momentum) * param_to_merge.data.to(device)
    return model_to_update


class OfficialROID:
    def __init__(self, model, num_classes, batch_size, lr=1e-4, momentum_src=0.99, momentum_probs=0.9, temperature=1 / 3):
        self.model = copy.deepcopy(model); self.batch_size = batch_size
        self.model.eval(); self.model.requires_grad_(False)                       # configure_model
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True); m.track_running_stats = False; m.running_mean = None; m.running_var = None
        self.params = [p for m in self.model.modules() if isinstance(m, nn.BatchNorm2d) for p in (m.weight, m.bias)]
        # official setup_optimizer (methods/base.py) with conf.py defaults: momentum 0.9, dampening 0, wd 0, NESTEROV True
        self.optimizer = torch.optim.SGD(self.params, lr=lr, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True)
        self.src_model = copy.deepcopy(self.model)
        for param in self.src_model.parameters(): param.detach_()
        self.momentum_src, self.momentum_probs, self.temperature = momentum_src, momentum_probs, temperature
        self.class_probs_ema = 1 / num_classes * torch.ones(num_classes)
        self.tta_transform = lambda x: BL.strong_aug(x, padding_mode="reflect", cotta_augs=False)

    @torch.enable_grad()
    def forward_and_adapt(self, imgs_test):
        outputs = self.model(imgs_test)                                           # loss_calculation
        with torch.no_grad():
            weights_div = 1 - F.cosine_similarity(self.class_probs_ema.unsqueeze(dim=0), outputs.softmax(1), dim=1)
            weights_div = (weights_div - weights_div.min()) / (weights_div.max() - weights_div.min())
            mask = weights_div < weights_div.mean()
            weights_cert = - softmax_entropy(logits=outputs)
            weights_cert = (weights_cert - weights_cert.min()) / (weights_cert.max() - weights_cert.min())
            weights = torch.exp(weights_div * weights_cert / self.temperature)
            weights[mask] = 0.
            self.class_probs_ema = update_model_probs(x_ema=self.class_probs_ema, x=outputs.softmax(1).mean(0), momentum=self.momentum_probs)
        loss_out = self_likelihood_ratio_loss(logits=outputs)
        loss_out = loss_out * weights
        loss_out = loss_out[~mask]
        loss = loss_out.sum() / self.batch_size
        outputs_aug = self.model(self.tta_transform(imgs_test[~mask]))
        loss += (symmetric_cross_entropy(x=outputs_aug, x_ema=outputs[~mask]) * weights[~mask]).sum() / self.batch_size
        loss.backward(); self.optimizer.step(); self.optimizer.zero_grad()           # forward_and_adapt
        self.model = ema_update_model(model_to_update=self.model, model_to_merge=self.src_model, momentum=self.momentum_src, device="cpu")
        with torch.no_grad():
            prior = outputs.softmax(1).mean(0)
            smooth = max(1 / outputs.shape[0], 1 / outputs.shape[1]) / torch.max(prior)
            smoothed_prior = (prior + smooth) / (1 + smooth * outputs.shape[1])
            outputs *= smoothed_prior
        return outputs


def run_stream(make, seed=0):
    torch.manual_seed(seed); m = make(); return m, [m(x).detach().clone() for x in xs]


_, A = run_stream(lambda: (lambda o: o.forward_and_adapt)(OfficialROID(src, K, BS)))
port, B = run_stream(lambda: RR.ROID(src, K, batch_size=BS))
md = max((a - b).abs().max().item() for a, b in zip(A, B))
scale = max(a.abs().max().item() for a in A)
print(f"ROID vs official forward_and_adapt (nominal batch size {BS}, batches {SIZES}): max |diff| = {md:.2e} (logits up to {scale:.2f})")
assert md < 1e-5 * max(1.0, scale), md
assert all(torch.equal(a.argmax(1), b.argmax(1)) for a, b in zip(A, B))
assert port.batch_size == BS
# lazy nominal batch size (first batch, full size here) = given nominal batch size
_, B2 = run_stream(lambda: RR.ROID(src, K))
assert all(torch.equal(a, b) for a, b in zip(B, B2))
print("ROID = official forward_and_adapt (loss / nominal batch size, prior correction of the logits, returned logits): ok")

# ------------------------------------------------------------------ 2. why it matters
class ActualBS(OfficialROID):    # research-code divisor: the actual batch size
    def forward_and_adapt(self, imgs_test):
        self.batch_size = imgs_test.size(0); return super().forward_and_adapt(imgs_test)


_, C = run_stream(lambda: (lambda o: o.forward_and_adapt)(ActualBS(src, K, BS)))
d_first_short = [(a - c).abs().max().item() for a, c in zip(A, C)]
assert max(d_first_short[:3]) < 1e-5 and max(d_first_short[3:]) > 1e-6, d_first_short   # differs only after the 1st short batch
torch.manual_seed(3); L = torch.randn(4096, K) * 3; sp = L.softmax(1).mean(0); sm = max(1 / L.shape[0], 1 / K) / sp.max()
sp = (sp + sm) / (1 + sm * K)
n_diff = int(((L * sp).argmax(1) != (L.softmax(1) * sp).argmax(1)).sum())
assert n_diff > 0 and torch.equal(RR.prior_correct(L), L * sp)
print(f"nominal vs actual batch size changes the outputs after a short batch (max |diff| {max(d_first_short[3:]):.2e}); "
      f"logit vs probability prior correction: different argmax on {n_diff} of 4096 random rows: ok")

# ------------------------------------------------------------------ 3. RoTTA memory holds copies
torch.manual_seed(0); r1 = RR.RoTTA(src, K, memory_size=16, update_frequency=8); O1 = [r1(x).detach() for x in xs[:4]]
for it in (it for d in r1.mem.data for it in d):
    assert it.data._base is None and all(it.data.untyped_storage().data_ptr() != x.untyped_storage().data_ptr() for x in xs)
_add = RR.CSTU.add


def add_view(self, x, pred, unc):   # earlier behaviour: store the view x[i]
    if self._remove(pred, self.score(0, unc)): self.data[pred].append(RR._MemItem(x, unc))
    for d in self.data:
        for it in d: it.age += 1


RR.CSTU.add = add_view
try:
    torch.manual_seed(0); r2 = RR.RoTTA(src, K, memory_size=16, update_frequency=8); O2 = [r2(x).detach() for x in xs[:4]]
finally:
    RR.CSTU.add = _add
assert any(it.data._base is not None for d in r2.mem.data for it in d)
assert all(torch.equal(a, b) for a, b in zip(O1, O2)) and r1.mem.occupancy() == r2.mem.occupancy() > 0
print(f"RoTTA memory stores copies ({r1.mem.occupancy()} items, none a view of a test batch), outputs unchanged: ok")

# ------------------------------------------------------------------ 4. ReservoirTTA.prepare and the nominal batch size
style = RR.StyleExtractor(weights=None)
train = torch.utils.data.TensorDataset(torch.rand(40, 3, 32, 32, generator=g), torch.arange(40) % K)
n_loaders = [0]


def make_loader(bs):
    n_loaders[0] += 1; return torch.utils.data.DataLoader(train, batch_size=bs, shuffle=True)


xr = [x for x in xs if len(x) == BS][:4] + [xs[2]]


def res_stream(make):
    torch.manual_seed(11); import random; random.seed(11)
    m = make(); return m, [m(x).detach() for x in xr]


m_eager, R1 = res_stream(lambda: RR.ReservoirTTA(src, K, batch_size=BS, make_loader=make_loader, style=style))
assert m_eager.base.batch_size == BS
m_prep, R2 = res_stream(lambda: RR.ReservoirTTA(src, K, make_loader=make_loader, style=style).prepare(BS))
m_lazy, R3 = res_stream(lambda: RR.ReservoirTTA(src, K, make_loader=make_loader, style=style))
assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(R1, R2, R3))
assert m_lazy.bs == m_lazy.base.batch_size == BS
n = n_loaders[0]; cl = m_prep.cl; m_prep.prepare(); m_prep.prepare(BS); assert m_prep.cl is cl and n_loaders[0] == n   # idempotent
for bad in (lambda: m_prep.prepare(BS + 1), lambda: RR.ReservoirTTA(src, K, make_loader=make_loader, style=style).prepare()):
    try: bad(); raise AssertionError("accepted")
    except ValueError: pass
print("ReservoirTTA.prepare: eager initialization, idempotent, batch-size checks; same outputs as constructor / lazy init: ok")

seen = {}
_R, _RT = RR.ROID, RR.ReservoirTTA
RR.ROID = lambda s, k, **kw: seen.setdefault("roid", kw)
RR.ReservoirTTA = lambda s, k, **kw: seen.setdefault("res", kw)
try:
    class _Ctx: train, workers, dev = None, 0, "cpu"
    run.make_method("roid", src, None, _Ctx(), batch_size=64); run.make_method("reservoirtta", src, None, _Ctx(), batch_size=16)
    run.make_method("rotta", src, None, _Ctx(), batch_size=16)
finally:
    RR.ROID, RR.ReservoirTTA = _R, _RT
assert seen["roid"]["batch_size"] == 64 and seen["res"]["batch_size"] == 16, seen
assert run.make_method("roid", src, None, None, batch_size=64).batch_size == 64
print("run.make_method passes the stream's nominal batch size to ROID and ReservoirTTA: ok")
print("test_r2_roid_official: all ok")
