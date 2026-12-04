# Equivalence of lac/extra_baselines.py (TENT, EATA, SAR, UnMix-TNS, Balanced BN) with the research code used for the
# paper's numbers (rsltta.py), on CPU without mixed precision: same network, same inputs, same random state; the
# predictions of every batch must agree. Needs the research code on RESEARCH_DIR.
#   RESEARCH_DIR=/path/to/research_code python tests/equivalence_extra_baselines.py
# Round 3: EATA / SAR follow the official code (lac/extra_baselines.py docstring); the research behaviour is compared
# here with EATA d_margin=0.4 passed explicitly and SAR(research=True). The official behaviour is checked in
# tests/test_r3_baselines_official.py.
import copy, os, sys
import torch
sys.path.insert(0, os.environ["RESEARCH_DIR"]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rsltta as R, rsltta_decisive  # noqa: F401  (rsltta_decisive registers the optimizer profiles, e.g. sgd1e-4)
import modal_decisive as MD
from lac import data as Dd, extra_baselines as XB

torch.manual_seed(0)
R.init(dict(MD.build_cfg(), OUT_DIR=os.path.join(os.environ.get("TMP", "/tmp"), "eqout_extra"), USE_AMP=False))
K = 10
src = Dd.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():   # non-trivial running statistics
    if isinstance(m, torch.nn.BatchNorm2d):
        m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)
R.C = K; R.E_MARGIN = 0.4 * torch.log(torch.tensor(float(K))).item()
R.CFG["OPT_PROFILE"] = "sgd1e-4"; R.CFG["BATCH_SIZE"] = 16
xs = [torch.rand(16, 3, 64, 64) * (0.6 + 0.03 * t) for t in range(12)]


def compare(name, old, new, logp=False):
    md = 0.0
    for x in xs:
        a, b = old(x), new(x)
        if logp: a, b = a.log_softmax(1), b.log_softmax(1)
        md = max(md, (a - b).abs().max().item())
    print(f"{name}: max |diff| over {len(xs)} batches = {md:.2e}"); assert md < 1e-4, name


compare("TENT (sgd 1e-4)", R.Tent(src), XB.Tent(src, "sgd", 1e-4))
fis = [(torch.rand_like(p), p.detach().clone()) for p in XB.norm_params(XB.configure_norm(copy.deepcopy(src)))]
compare("EATA (sgd 1e-4, d_margin 0.4, alpha 2000)", R.EATA(src, R.E_MARGIN, 0.4, fis, 2000.0), XB.EATA(src, K, fis, 0.4, 2000.0))
compare("SAR (sgd 1e-4, rho 0.05, research=True)", R.SAR(src, R.E_MARGIN, 0.05), XB.SAR(src, K, 0.05, research=True))
torch.manual_seed(3); old = R.UnMixTNS(src)
torch.manual_seed(3); new = XB.UnMixTNS(src)
compare("UnMix-TNS (K=16)", old, new, logp=True)
compare("Balanced BN", R.bbn_method(src), XB.BalancedBN(src, K), logp=True)
from lac import lame as LM
compare("LAME (rbf)", R.LAME(src), LM.LAME(src), logp=True)
compare("LAME (knn)", R.LAME(src, affinity="knn"), LM.LAME(src, affinity="knn"), logp=True)
print("extra baselines: equivalent to the research code")
