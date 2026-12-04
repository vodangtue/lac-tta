"""NOTE (Gong et al., NeurIPS 2022) on the remote-sensing streams, run through the official implementation in the UniTTA
benchmark code (instance-aware BN with k = 4 replacing every BN layer of the given checkpoint, prediction-balanced
reservoir memory of 64 samples, one entropy step per batch on the memory; SGD, lr 1e-4, momentum 0.9, Nesterov), i.e.
the same code as in the CIFAR-100-C experiments. The UniTTA checkout (cifar/install_unitta.py, pinned commit) must
exist; nothing of it is copied here.
Memory: the official adapter stores views batch_data[i] in its PBRS memory, which keep whole test batches alive; after
each call they are replaced by copies (same values, so identical outputs; tests/test_r2_note_memory.py)."""
import copy
import os
import sys

import torch

UNITTA_COMMIT = "c41bce75f9e2c91872d19f7db58f66ff992edb95"
UNITTA = os.environ.get("UNITTA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "UniTTA"))


class NOTE:
    def __init__(self, model, num_classes, lr=1e-4, memory=64, compact_memory=True):   # compact_memory=False: tests only
        assert os.path.exists(os.path.join(UNITTA, "core", "adapter", "note.py")), f"UniTTA checkout not found in {UNITTA}: run cifar/install_unitta.py"
        if UNITTA not in sys.path: sys.path.insert(0, UNITTA)
        import timm.models.xcit as _x                          # RobustBench (imported by the UniTTA code) expects timm < 1.0
        if not hasattr(_x, "XCiT") and hasattr(_x, "Xcit"): _x.XCiT = _x.Xcit
        from core.configs import cfg as base_cfg
        from core.adapter.note import NOTE as _NOTE
        from core.optim import build_optimizer
        cfg = base_cfg.clone(); cfg.defrost()
        cfg.OPTIM.METHOD, cfg.OPTIM.LR, cfg.OPTIM.STEPS = "SGD", lr, 1       # configs/adapter/cifar100/note.yaml
        cfg.ADAPTER.NAME, cfg.ADAPTER.RoTTA.MEMORY_SIZE, cfg.CORRUPTION.NUM_CLASS = "note", memory, num_classes
        dev = next(model.parameters()).device
        self.adapter = _NOTE(cfg, copy.deepcopy(model), build_optimizer(cfg)).to(dev); self.compact_memory = compact_memory

    def __call__(self, x):
        out = self.adapter(x).float().log_softmax(1)           # prediction before this batch's update, as in the official loop
        if self.compact_memory:
            for per_cls in self.adapter.mem.data:              # PBRS memory: per class [images, labels, domains]
                per_cls[0][:] = [t.detach().clone() if t._base is not None else t for t in per_cls[0]]
        return out
