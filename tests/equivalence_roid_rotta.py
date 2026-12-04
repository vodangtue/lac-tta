# ROID, RoTTA and ReservoirTTA (lac/roid_rotta.py) against the research code (rsltta.py ROID / RoTTA,
# rsltta_decisive.py ReservoirROID), CPU, full precision: same network, same inputs, same random state; the outputs of
# every batch must agree. Needs the research code on RESEARCH_DIR.
#   RESEARCH_DIR=/path/to/research_code python tests/equivalence_roid_rotta.py
# Strong augmentation: since 2026-12 the port uses a copy of the official get_tta_transforms (lac.baselines.strong_aug;
# ROID / ReservoirTTA with padding_mode="reflect", cotta_augs=False as the ROID authors' code, RoTTA with the defaults;
# checked in tests/test_baselines_aug.py), while the research code used its own tensor re-implementation
# (rsltta.strong_aug; ROID with cotta_augs=False). The injected functions below also assert that the port asks for the
# ROID variant in ROID / ReservoirTTA and for the default pipeline in RoTTA. To check everything else, the research augmentation
# is injected into the port here (RR.strong_aug is the module-level name the port calls): research strong_aug(x,
# cotta_augs=False) for ROID and ReservoirTTA, strong_aug(x) for RoTTA. The last check shows that the port with its own
# (official) augmentation differs from the research code only through the augmentation.
# The methods consume random numbers while adapting (ROID / RoTTA strong augmentation, ReservoirTTA reservoir sampling
# and its shuffled training loader), so each implementation runs the whole stream after the same seed, one after the
# other (not interleaved batch by batch).
# Round 2: ROID / ReservoirTTA now follow the ROID authors' code where the research code differed (lac/roid_rotta.py,
# deviation 3; checked exactly against the official forward_and_adapt in tests/test_r2_roid_official.py): the prior
# correction multiplies the logits (research: the probabilities, returning their log), and the loss is divided by the
# nominal batch size (research: the actual one). For this comparison the research prior correction is injected
# (RR.prior_correct, module-level name); the divisor needs no injection because the only short batch of the stream is
# the last one, whose update no output depends on (each output is computed before that batch's update). The last check
# shows that the port with its own (official) prior correction differs from the research code.
# Round 3: every port object here is built with research=True (ROID: SGD without Nesterov; ReservoirTTA: full ROID base
# learner with prior-corrected output, parent's class probabilities for a new cluster, 4 features per cluster, whole
# training set for the initialization; StyleExtractor eps=1e-12). The official behaviour is checked in
# tests/test_r3_baselines_official.py.
# VGG19 for ReservoirTTA: the ImageNet weights are not downloaded here; the research code builds a randomly initialized
# VGG19 (CFG["PRETRAINED"] = False) and the port's StyleExtractor(weights=None) receives the same weights
# (load_state_dict), so both use one identical random VGG19. Its initialization (init_style, threshold) runs on a small
# synthetic training set (rsltta.FakeSplit) through the research loader, 1000 batches as in the research code.
import os, sys
import torch
sys.path.insert(0, os.environ["RESEARCH_DIR"]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rsltta as R, rsltta_decisive as RD  # rsltta_decisive registers the optimizer profiles (sgd1e-4, ...) and ReservoirROID
import modal_decisive as MD
from lac import data as Dd, roid_rotta as RR

torch.manual_seed(0)
R.init(dict(MD.build_cfg(), OUT_DIR=os.path.join(os.environ.get("TMP", "/tmp"), "eqout_roid"), USE_AMP=False))
K, BS = 10, 16
src = Dd.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():   # non-trivial running statistics
    if isinstance(m, torch.nn.BatchNorm2d):
        m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)
R.C = K; R.SRC = src; R.CFG["OPT_PROFILE"] = "sgd1e-4"; R.CFG["BATCH_SIZE"] = BS


def make_stream():
    """16 batches from 4 synthetic 'domains' that recur (different pixel statistics), the last one smaller than BS."""
    g = torch.Generator().manual_seed(123)
    dom = {"a": lambda u: u * 0.6, "b": lambda u: u ** 3, "c": lambda u: (0.5 + 2.0 * (u - 0.5)).clamp(0, 1),
           "d": lambda u: 0.3 + 0.4 * u.mean(1, keepdim=True).expand_as(u)}
    plan = ["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["a"] * 2 + ["d"] * 2 + ["b", "c"] + ["a"]
    xs = []
    for t, d in enumerate(plan):
        n = BS if t < len(plan) - 1 else 10
        xs.append(dom[d](torch.rand(n, 3, 64, 64, generator=g)).contiguous())
    return xs


xs = make_stream()


def drift(m):
    """How far adaptation moved the state from the source (shows that adaptation happens in the test)."""
    bn0 = [b for b in src.modules() if isinstance(b, torch.nn.BatchNorm2d)]
    if isinstance(m, RR.RoTTA):
        rb = [b for b in m.ema.modules() if isinstance(b, RR.RobustBN2d)]
        return max((b.source_mean - b0.running_mean).abs().max().item() for b, b0 in zip(rb, bn0))
    ps = m.base.params if isinstance(m, RR.ReservoirTTA) else m.params
    return max((p - q).abs().max().item() for p, q in zip(ps, [t for b in bn0 for t in (b.weight, b.bias)]))


def compare(name, make_old, make_new, seed=0, logp=False):
    R.set_seed(seed); old = make_old(); A = [old(x).detach() for x in xs]
    R.set_seed(seed); new = make_new(); B = [new(x).detach() for x in xs]
    if logp: A, B = [a.log_softmax(1) for a in A], [b.log_softmax(1) for b in B]
    md = max((a - b).abs().max().item() for a, b in zip(A, B))
    print(f"{name}: max |diff| over {len(xs)} batches = {md:.2e}  (state drift from source {drift(new):.2e})")
    assert md < 1e-4, name
    return old, new


OFFICIAL_AUG = RR.strong_aug
OFFICIAL_PRIOR = RR.prior_correct


def research_prior(out):   # rsltta.py ROID: probabilities times the smoothed prior, log returned
    prior = out.softmax(1).mean(0); smooth = max(1 / out.shape[0], 1 / out.shape[1]) / torch.max(prior)
    return (out.softmax(1) * ((prior + smooth) / (1 + smooth * out.shape[1]))).clamp_min(1e-12).log()


RR.prior_correct = research_prior                                  # research prior correction (ROID, ReservoirTTA)


def research_roid_aug(x, padding_mode="edge", cotta_augs=True):
    assert padding_mode == "reflect" and cotta_augs is False, "ROID must use the ROID authors' variant"
    return R.strong_aug(x, cotta_augs=False)


def research_rotta_aug(x, **kw):
    assert not kw, "RoTTA must use the default pipeline"
    return R.strong_aug(x)


RR.strong_aug = research_roid_aug                                    # research augmentation of ROID
compare("ROID (sgd 1e-4)", lambda: R.ROID(src), lambda: RR.ROID(src, K, research=True))
R.CFG["OPT_PROFILE"] = "adam1e-3"
compare("ROID (adam 1e-3, extra check)", lambda: R.ROID(src), lambda: RR.ROID(src, K, "adam", 1e-3, research=True))
R.CFG["OPT_PROFILE"] = "sgd1e-4"
RR.strong_aug = research_rotta_aug                                   # research augmentation of RoTTA
o, n = compare("RoTTA (Adam 1e-3, memory 64, update every 64)", lambda: R.RoTTA(src), lambda: RR.RoTTA(src, K), logp=True)
print(f"  memory occupancy {o.mem.occupancy()} vs {n.mem.occupancy()}, samples {o.count} vs {n.count}")
assert o.count == n.count and o.mem.occupancy() == n.mem.occupancy() > 0
compare("RoTTA (memory 16, update every 8, extra check)", lambda: R.RoTTA(src, 16, 8), lambda: RR.RoTTA(src, K, 16, 8), logp=True)

# ---- ReservoirTTA
R.CFG.update(PRETRAINED=False, NUM_WORKERS=0, IMG_SIZE=32)
R.TRAIN = R.FakeSplit(96, K, 1)
R.set_seed(7); RD._STYLE = None; old_se = RD.style_extractor()      # random VGG19 (no download)
new_se = RR.StyleExtractor(weights=None, eps=1e-12); new_se.load_state_dict(old_se.state_dict())
assert all(torch.equal(a, b) for a, b in zip(old_se.state_dict().values(), new_se.state_dict().values()))
make_loader = lambda bs: R.loader(R.TRAIN, R.tf_eval(), bs, True)


RR.strong_aug = research_roid_aug                                    # ReservoirTTA adapts with ROID


def old_res():
    RD.RES_INIT.clear(); return RD.ReservoirROID(src)


o, n = compare("ReservoirTTA (ROID sgd 1e-4)", old_res, lambda: RR.ReservoirTTA(src, K, batch_size=BS, make_loader=make_loader, style=new_se, research=True), logp=True)
oi, ni = RD.RES_INIT[BS], (n.cl.init_style, n.cl.thr)
print(f"  init: |init_style diff| = {(oi[0] - ni[0]).abs().max().item():.2e}, threshold {oi[1]:.6f} vs {ni[1]:.6f}; "
      f"clusters {o.cl.k} vs {n.cl.k}; switches {o.n_switches} vs {n.n_switches}")
assert torch.equal(oi[0], ni[0]) and oi[1] == ni[1] and o.cl.k == n.cl.k >= 3 and o.n_switches == n.n_switches
o2, n2 = compare("ReservoirTTA (batch size from first batch, lazy init)", old_res,
                 lambda: RR.ReservoirTTA(src, K, make_loader=make_loader, style=new_se, research=True), logp=True)
assert n2.bs == BS and n2.cl.k == o2.cl.k

# ---- the port with its own augmentation (official get_tta_transforms): differs from the research code only through it
RR.strong_aug = OFFICIAL_AUG
R.set_seed(0); old = R.ROID(src); A = [old(x).detach() for x in xs]
R.set_seed(0); new = RR.ROID(src, K, research=True); B = [new(x).detach() for x in xs]
d_off = max((a - b).abs().max().item() for a, b in zip(A, B))
print(f"ROID with its official augmentation (reflect, no blur / noise) vs. research code: max |diff| = {d_off:.2e} (expected > 0: the augmentation differs)")
assert d_off > 0
# ---- the port with its own (official) prior correction: returns logits times the smoothed prior, not log-probabilities
RR.strong_aug = research_roid_aug; RR.prior_correct = OFFICIAL_PRIOR
R.set_seed(0); new = RR.ROID(src, K, research=True); C = [new(x).detach() for x in xs]
R.set_seed(0); old = R.ROID(src); A = [old(x).detach() for x in xs]
d_pr = max((a - c).abs().max().item() for a, c in zip(A, C))
print(f"ROID with the official prior correction (logits) vs. research code (log of corrected probabilities): max |diff| = {d_pr:.2e} (expected > 0)")
assert d_pr > 0
RR.strong_aug = OFFICIAL_AUG
print("ROID / RoTTA / ReservoirTTA: equivalent to the research code (research augmentation injected)")
