"""LAC and CASTER as adapters of the official UniTTA benchmark code (CIFAR-100-C), so that they run on exactly the
same sampler, checkpoint, data and evaluation loop as the official UniTTA, TRIBE, NOTE, BN and source baselines.
Copied into core/adapter/ of the UniTTA checkout by install_unitta.py. Needs the lac-tta package on PYTHONPATH."""
import hashlib
import os

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from .base_adapter import BaseAdapter
from lac import baselines as BL
from lac.method import LAC, class_stats


def code_tag(*names):
    """First 12 hex digits of the SHA-1 of the lac/ files that compute a cached quantity (part of the cache file name, so
    a code change never reuses a stale cache)."""
    import lac
    h = hashlib.sha1()
    for n in names: h.update(open(os.path.join(os.path.dirname(lac.__file__), n), "rb").read())
    return h.hexdigest()[:12]


def _train_loader(cfg):
    ds = torchvision.datasets.CIFAR100(root=os.path.join(cfg.DATA_DIR, "cifar100_train"), train=True, download=True,
                                       transform=torchvision.transforms.ToTensor())   # same [0, 1] input as CIFAR-100-C here
    return DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)


def _last_linear(model):
    lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert lin, "no linear classifier found"
    return lin[-1]


def penultimate_hook(model, x):
    """Input of the last linear layer (penultimate features) of any classifier."""
    feats = {}
    h = _last_linear(model).register_forward_hook(lambda m, i, o: feats.__setitem__("h", i[0]))
    try: model(x)
    finally: h.remove()
    return torch.flatten(feats["h"], 1)


class LAC_ADAPTER(BaseAdapter):
    """Frozen LAC configuration of the paper (no retuning). Class moments from the first 100 clean CIFAR-100 training
    images of each class, in dataset order, with the evaluation input pipeline of the benchmark."""
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        dev = next(self.model.parameters()).device if next(self.model.parameters()).is_cuda else torch.device("cuda")
        self.model.to(dev)
        p = os.path.join(cfg.CKPT_DIR, f"lac_cstats_{cfg.MODEL.ARCH}_{cfg.CORRUPTION.DATASET}_pc100_{code_tag('method.py', 'precision.py')}.pt")
        if os.path.exists(p): E1, E2 = torch.load(p, map_location=dev)
        else:
            E1, E2 = class_stats(self.model, _train_loader(cfg), cfg.CORRUPTION.NUM_CLASS, dev, per_class=100)
            os.makedirs(cfg.CKPT_DIR, exist_ok=True); torch.save((E1, E2), p + f".{os.getpid()}.tmp"); os.replace(p + f".{os.getpid()}.tmp", p)
        self.lac = LAC(self.model, [e.to(dev) for e in E1], [e.to(dev) for e in E2])

    def configure_model(self, model):
        model.requires_grad_(False); return model.eval()

    def forward(self, x):
        return self.lac(x)


class CASTER_ADAPTER(BaseAdapter):
    """CASTER (our implementation, as in the remote-sensing experiments) on the penultimate features of the benchmark
    model; certificate gate on, tau = 0.8 unless CASTER_TAU is set."""
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.model.cuda()
        BL.penultimate = penultimate_hook          # the statistics function and the adapter use the generic feature hook
        p = os.path.join(cfg.CKPT_DIR, f"caster_stats_{cfg.MODEL.ARCH}_{cfg.CORRUPTION.DATASET}_{code_tag('baselines.py', 'precision.py')}.pt")
        if os.path.exists(p): st = torch.load(p)
        else:
            st = BL.caster_stats(self.model, _train_loader(cfg), cfg.CORRUPTION.NUM_CLASS, torch.device("cuda"))
            os.makedirs(cfg.CKPT_DIR, exist_ok=True); torch.save(st, p + f".{os.getpid()}.tmp"); os.replace(p + f".{os.getpid()}.tmp", p)
        tau = float(os.environ.get("CASTER_TAU", "0.8")); gate = os.environ.get("CASTER_GATE", "1") != "0"
        head = _last_linear(self.model)

        class _C(BL.CASTER):
            def _features(s, x):
                h = penultimate_hook(s.model, x).float(); return h, head(h).float()
        self.caster = _C(self.model, st, gate=gate, tau=tau)
        self.n_accept = 0

    def configure_model(self, model):
        model.requires_grad_(False); return model.eval()

    def forward(self, x):
        out = self.caster(x); return out
