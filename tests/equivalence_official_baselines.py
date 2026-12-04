# Equivalence of lac/baselines.py (UniTTA, UniTTA-BDN, TRIBE) and lac/bbn_v5.py (Balanced BN) with the official code in
# the UniTTA repository (github.com/LeapLabTHU/UniTTA, commit c41bce75), CPU, float32, random ResNet-18, synthetic images.
#   UNITTA_DIR=/path/to/UniTTA python tests/equivalence_official_baselines.py
# Needs einops and yacs (imported by the official package); e.g. pip install --target <dir> einops yacs and put <dir> on
# PYTHONPATH. The official code hard-codes device="cuda" in a few places: without CUDA the test runs on a temporary copy
# of core/ in which those literals are replaced by "cpu" (pure Python, any OS; the checkout itself is not modified).
import atexit, copy, math, os, shutil, sys, tempfile, types
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
_U = os.environ.get("UNITTA_DIR", "external/UniTTA")


def unitta_cpu_copy(src):
    """Copy of src/core with the hard-coded CUDA device literals replaced (returns the directory to put on sys.path)."""
    dst = tempfile.mkdtemp(prefix="unitta_cpu_"); atexit.register(shutil.rmtree, dst, True)
    shutil.copytree(os.path.join(src, "core"), os.path.join(dst, "core"), ignore=shutil.ignore_patterns("__pycache__"))
    for root, _, files in os.walk(os.path.join(dst, "core")):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(root, f)
                with open(p, encoding="utf-8") as fh: s = fh.read()
                t = s.replace('device="cuda"', 'device="cpu"').replace("ages).float().cuda()", "ages).float()")
                if t != s:
                    with open(p, "w", encoding="utf-8") as fh: fh.write(t)
    return dst


if not torch.cuda.is_available(): _U = unitta_cpu_copy(_U)
sys.path.insert(0, _U)
from lac import data as D, baselines as BL, bbn_v5 as BV
NS = lambda **k: types.SimpleNamespace(**k)


DOMAINS = {"s": lambda u: u, "a": lambda u: u * 0.5, "b": lambda u: u ** 3, "c": lambda u: (0.5 + 2.0 * (u - 0.5)).clamp(0, 1),
           "d": lambda u: 0.3 + 0.4 * u.mean(1, keepdim=True).expand_as(u)}


def make_src(K, seed=0, fc_scale=1.0, calibrate=False):
    """Random ResNet-18 with non-trivial BN statistics; calibrate=True sets the running statistics to those of the
    synthetic 'source' domain s (uniform pixels), so that a source-like batch is closer to a fresh BDN domain (which
    starts at the source statistics) than to an adapted one; this is what triggers UniTTA's domain expansion."""
    torch.manual_seed(seed)
    m = D.build_model(K, "resnet18", pretrained=False).eval()
    with torch.no_grad():
        for b in m.modules():
            if isinstance(b, nn.BatchNorm2d): b.running_mean.normal_(0, 0.2); b.running_var.uniform_(0.5, 2.0); b.weight.uniform_(0.5, 1.5); b.bias.normal_(0, 0.1)
        m[1].fc.weight.mul_(fc_scale); m[1].fc.bias.mul_(fc_scale)
        if calibrate:
            g = torch.Generator().manual_seed(seed + 100); bns = [b for b in m.modules() if isinstance(b, nn.BatchNorm2d)]
            for b in bns: b.reset_running_stats(); b.momentum = None
            m.train()
            for _ in range(4): m(torch.rand(16, 3, 64, 64, generator=g))
            m.eval()
            for b in bns: b.momentum = 0.1
    return m


def domain_stream(plan, B=8, seed=123):
    """Batches from recurring synthetic 'domains' with different pixel statistics (s = source-like)."""
    g = torch.Generator().manual_seed(seed)
    return [DOMAINS[d](torch.rand(B, 3, 64, 64, generator=g)).contiguous() for d in plan]


K = 6
src = make_src(K, calibrate=True)

# ---------------- UniTTA (BDN + COFA) and UniTTA-BDN, with domain expansion and pruning ----------------
from core.adapter.unitta import UNITTA
from core.adapter.unitta_bdn import UNITTA_BDN
from core.utils.bdn import BalancedDomainNormalization2d
eta = max(0.0005 * K, 0.01)
stream = [torch.rand(8, 3, 64, 64) * (0.6 + 0.05 * t) for t in range(12)] + domain_stream("ssaasbbsccsddsaasbbscc")


def n_domains(model):
    return [int(m.num_domains) for n, m in model.named_modules() if isinstance(m, BalancedDomainNormalization2d) and n == "1.layer3.0.bn1"][0]


for cofa, gamma, max_dom in ((True, 0.1, 32), (True, 0.0, 32), (False, 0.0, 32), (True, 0.1, 4), (False, 0.0, 4)):
    cfg = NS(CORRUPTION=NS(NUM_CLASS=K, TYPE=["a", "b"]), OPTIM=NS(STEPS=1),
             ADAPTER=NS(UNITTA=NS(ETA=eta, GAMMA=gamma, LAYER="1.layer3.0.bn1", CLASSIFIER="1.fc", MODE_DOMAIN_PREDICTION="single",
                                  FILT=True, PRUNE=True, MAX_DOMAINS=max_dom, DIST_METRIC="w2"),
                        UNITTA_BDN=NS(ETA=eta, MODE="dynamic", LAYER="1.layer3.0.bn1", FILT=True, MODE_DOMAIN_PREDICTION="single",
                                      PRUNE=True, MAX_DOMAINS=max_dom, DIST_METRIC="w2")))
    off = (UNITTA if cofa else UNITTA_BDN)(cfg, copy.deepcopy(src), lambda p: None)
    ours = BL.UniTTA(src, K, cofa=cofa, gamma=gamma, max_domains=max_dom); md = 0; D_off, D_ours = [], []
    n_prune = [0]; _pr = ours.pred_layer._prune
    def _count_prune(*a, _pr=_pr, _n=n_prune): _n[0] += 1; return _pr(*a)
    ours.pred_layer._prune = _count_prune
    for x in stream:
        with torch.no_grad():
            o = off.forward_and_adapt(x, off.model, None) if cofa else off.forward_and_adapt((x, None), off.model, None)
        o = o[0] if isinstance(o, tuple) else o
        o = (o / o.sum(1, keepdim=True)).log()
        d = (o - ours(x)).abs().max().item(); md = d if d != d else max(md, d)
        D_off.append(n_domains(off.model)); D_ours.append(ours.pred_layer.D)
    n_exp = sum(b > a for a, b in zip([2] + D_ours, D_ours)) + n_prune[0]; n_prune = n_prune[0]
    print(f"UniTTA cofa={cofa} gamma={gamma} max_domains={max_dom}: {len(stream)} batches, max |log p diff| = {md:.2e}; "
          f"domains (prediction layer) {D_ours}, {n_exp} expansions, {n_prune} prunings")
    assert md < 1e-5, "UniTTA port differs from the official code"
    assert D_off == D_ours, ("number of domains differs", D_off, D_ours)
    assert n_exp >= 3, "the stream should trigger domain expansion"
    if max_dom == 4: assert n_prune >= 1, "the stream should trigger domain pruning"

# ---------------- TRIBE: real H0 = 0.2, the official strong augmentation, batches with an empty entropy mask ----------------
from core.adapter.tribe import TRIBE as OffTRIBE
KT = 6; src_t = make_src(KT, seed=1, fc_scale=12.0)      # larger logits so that some samples pass H0 = 0.2 (0.36 nats)
tstream = domain_stream("aabbccddaabbccssddaabbcc", B=8, seed=7)
H0 = 0.2


def run_official(seed):
    torch.manual_seed(seed)
    cfg = NS(CORRUPTION=NS(NUM_CLASS=KT), OPTIM=NS(STEPS=1), INPUT=NS(SIZE=(64, 64)),
             ADAPTER=NS(TRIBE=NS(ETA=0.0225, GAMMA=0.1, H0=H0, LAMBDA=0.5)))
    off = OffTRIBE(cfg, copy.deepcopy(src_t), lambda ps: torch.optim.Adam(ps, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0))
    n_pass = []; ent = off.self_softmax_entropy
    def rec(z):
        e = ent(z); n_pass.append(int((e < H0 * math.log(KT)).sum())); return e
    off.self_softmax_entropy = rec
    outs, params = [], []
    for x in tstream:
        outs.append(off.forward_and_adapt(x, off.model, off.optimizer).detach().log_softmax(1))
        params.append(torch.cat([p.detach().flatten() for p in off.optimizer.param_groups[0]["params"]]).clone())
    return outs, params, n_pass


def run_ours(seed):
    torch.manual_seed(seed)
    ours = BL.TRIBE(src_t, KT, eta=0.0225, gamma=0.1, h0=H0)
    outs, params = [], []
    for x in tstream:
        outs.append(ours(x).detach()); params.append(torch.cat([p.detach().flatten() for p in ours.params]).clone())
    return outs, params


for seed in (0, 1):
    oo, po, n_pass = run_official(seed)
    no, pn = run_ours(seed)
    md = max((a - b).abs().max().item() for a, b in zip(oo, no))
    mp = max((a - b).abs().max().item() for a, b in zip(po, pn))
    empty = [i for i, n in enumerate(n_pass) if n == 0]
    moved_on_empty = [(pn[i] - pn[i - 1]).abs().max().item() for i in empty if i > 0]
    finite = all(torch.isfinite(p).all() for p in pn + po)
    print(f"TRIBE (H0 = {H0}, official get_tta_transforms, seed {seed}): samples passing the entropy filter per batch {n_pass}; "
          f"max |log p diff| = {md:.2e}, max |parameter diff| = {mp:.2e}; empty-mask batches {empty}, parameter change on "
          f"them (Adam momentum) min {min(moved_on_empty) if moved_on_empty else float('nan'):.2e}; all parameters finite: {finite}")
    assert md < 1e-4 and mp < 1e-5, "TRIBE port differs from the official code"
    assert finite and len(empty) >= 1 and any(n > 0 for n in n_pass), "the stream must contain empty and non-empty masks"
    assert all(v > 0 for v in moved_on_empty), "official behaviour: Adam keeps moving the parameters on an empty-mask batch"
    assert (pn[-1] - torch.cat([p.detach().flatten() for p in BL.TRIBE(src_t, KT).params])).abs().max() > 0

# ---------------- Balanced BN (lac/bbn_v5.py) vs. the official TRIBE_BBN adapter ----------------
from core.adapter.tribe_bbn import TRIBE_BBN
for Kb in (6, 12):     # gamma = 0 for K <= 10, 0.1 otherwise
    src_b = make_src(Kb, seed=2, fc_scale=3.0)
    eta_b, gamma_b = max(0.0005 * Kb, 0.01), (0.0 if Kb <= 10 else 0.1)
    cfg = NS(CORRUPTION=NS(NUM_CLASS=Kb), OPTIM=NS(STEPS=1), INPUT=NS(SIZE=(64, 64)), ADAPTER=NS(TRIBE=NS(ETA=eta_b, GAMMA=gamma_b, H0=0.2, LAMBDA=0.5)))
    off = TRIBE_BBN(cfg, copy.deepcopy(src_b), lambda ps: None)
    ours = BV.BalancedBNV5(src_b, Kb); md = 0; dpost = 0
    for x in stream:
        with torch.no_grad(): o = off.forward_and_adapt(x, off.model, None).log_softmax(1)
        a = ours(x); md = max(md, (o - a).abs().max().item())
        with torch.no_grad(): post = ours.model(x).float().log_softmax(1)    # same batch under the updated statistics
        dpost = max(dpost, (post - a).abs().max().item())
    print(f"Balanced BN (bbn_v5) K={Kb} eta={eta_b} gamma={gamma_b}: max |log p diff| vs. official TRIBE_BBN over {len(stream)} batches = {md:.2e} "
          f"(the post-update output, returned before the fix, differs by up to {dpost:.2e})")
    assert md < 1e-5 and dpost > 1e-3, "Balanced BN differs from the official TRIBE_BBN"
print("UniTTA / UniTTA-BDN / TRIBE / Balanced BN: equivalent to the official code")
