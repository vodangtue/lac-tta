"""LAME (Boudiaf et al., CVPR 2022): parameter-free online TTA. The model is not changed; the output of each batch is
corrected by Laplacian-regularized maximum likelihood on the batch's penultimate features (concave-convex iterations).
Ported unchanged from the research code (rsltta.py, class LAME), itself a port of the official code
(core/adapter/lame.py of the UniTTA code: rbf_affinity / kNN_affinity, laplacian_optimization, entropy_energy):
L2-normalized penultimate features; bound_lambda = 1, at most 100 iterations, stop when the relative energy change is
<= 1e-8 (from the third iteration on).
  affinity="rbf" (our default, as in the research code): W_ij = exp(-||f_i - f_j||^2 / (2 sigma^2)), with one sigma for
    the batch: sigma = mean over the batch samples of the distance to their k-th nearest neighbour counted INCLUDING the
    sample itself (topk(k) of the distance row, whose smallest entry is the sample's own zero distance), i.e. the
    distance to the (k-1)-th other sample; k = knn = 5 (min(k, B) for small batches). Same definition as the official
    rbf_affinity.
  affinity="knn": W_ij = 1 if j is among the k nearest OTHER samples of i (self excluded), k = 5; not symmetrized
    (LAME_FORCE_SYMMETRY = False, the official default).
Note: the official UniTTA configuration uses LAME_AFFINITY = "kNN" with LAME_KNN = 5 by default
(core/configs/defaults.py; the cifar10/cifar100/imagenet lame.yaml files do not override it); the paper's LAME row uses
the rbf affinity of the research code. No behaviour change.
tests/equivalence_extra_baselines.py checks both affinities against the research code."""
import copy

import torch
import torch.nn.functional as F

from . import precision


def _amp(x): return precision.autocast(x)        # float16 autocast on CUDA unless inside lac.precision.fp32()


def split_features(model):
    """model = Sequential(Normalize, torchvision ResNet) -> (feature function after avgpool, fc layer)."""
    norm, net = model[0], model[1]
    def feat(x):
        x = norm(x); x = net.conv1(x); x = net.bn1(x); x = net.relu(x); x = net.maxpool(x)
        x = net.layer1(x); x = net.layer2(x); x = net.layer3(x); x = net.layer4(x)
        return torch.flatten(net.avgpool(x), 1)
    return feat, net.fc


class LAME:
    def __init__(self, src, knn=5, bound_lambda=1.0, max_steps=100, affinity="rbf"):
        self.model = copy.deepcopy(src).eval(); self.feat, self.fc = split_features(self.model)
        self.knn, self.lam, self.max_steps, self.affinity = int(knn), bound_lambda, int(max_steps), affinity

    @torch.no_grad()
    def __call__(self, x):
        with _amp(x): f = self.feat(x).float()
        out = self.fc(f)
        unary = -torch.log(out.softmax(1) + 1e-10)
        f = F.normalize(f, p=2, dim=-1); N = f.size(0)
        dist = torch.cdist(f, f)
        if self.affinity == "knn":
            idx = dist.topk(k=min(self.knn + 1, N), dim=-1, largest=False).indices[:, 1:]
            kernel = torch.zeros(N, N, device=f.device).scatter_(-1, idx, 1.0)
        else:
            kth = dist.topk(k=min(self.knn, N), dim=-1, largest=False).values[:, -1]
            sigma = kth.mean()
            kernel = torch.exp(-dist ** 2 / (2 * sigma ** 2))
        Y = (-unary).softmax(-1); oldE = float("inf")
        for i in range(self.max_steps):
            pairwise = self.lam * kernel.matmul(Y)
            Y = (-unary + pairwise).softmax(-1)
            E = (unary * Y - self.lam * pairwise * Y + Y * torch.log(Y.clip(1e-20))).sum().item()
            if i > 1 and abs(E - oldE) <= 1e-8 * abs(oldE): break
            oldE = E
        return Y.clamp_min(1e-8).log()
