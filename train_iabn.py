"""Source model for NOTE as in its paper: the ResNet-50 is fine-tuned on RESISC45 with instance-aware BN (IABN, official
implementation from the UniTTA code, k = 4) in place of every BN layer, with the same recipe as the paper checkpoint
(lac.data.train_source: ImageNet weights, SGD + one-cycle, 6 epochs, label smoothing 0.1, best validation epoch).
The weights are saved in the plain-BN layout (IABN._bn -> BN), so that NOTE's own convert_iabn at test time rebuilds
exactly the trained IABN model.
  python train_iabn.py --out cache/source_resnet50_iabn_224.pt"""
import argparse, copy, os, sys, time
import torch
import torch.nn.functional as F
from lac import data as D

# UniTTA checkout: the UNITTA_DIR environment variable if set (as lac/note_official.py), else external/UniTTA
UNITTA = os.environ.get("UNITTA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "UniTTA"))


@torch.no_grad()
def evaluate32(model, ds, dev, workers):
    model.eval(); c = n = 0
    for x, y in D.loader(ds, D.tf_eval(), 128, False, workers, dev):
        c += (model(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
    return c / n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); dev = torch.device("cuda")
    if not os.path.exists(os.path.join(UNITTA, "core", "utils", "iabn.py")):
        raise SystemExit(f"UniTTA checkout not found in {UNITTA}: run cifar/install_unitta.py or set UNITTA_DIR")
    sys.path.insert(0, UNITTA)
    from core.utils.iabn import convert_iabn, InstanceAwareBatchNorm2d
    torch.manual_seed(0)
    train, val, test, names = D.load_resisc45(); K = len(names)
    model = D.build_model(K, "resnet50"); convert_iabn(model); model = model.to(dev)
    n_iabn = sum(isinstance(m, InstanceAwareBatchNorm2d) for m in model.modules()); print(f"IABN layers: {n_iabn}", flush=True)
    tl = D.loader(train, D.tf_train(), 64, True, a.workers, dev); lr = 0.01
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=a.epochs * len(tl), pct_start=max(0.1, 3 / max(1, a.epochs * len(tl))))
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):      # bf16: IABN variances overflow in fp16
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); run += loss.item()
        acc = evaluate32(model, val, dev, a.workers)
        print(f"epoch {ep + 1}/{a.epochs} loss={run / len(tl):.3f} val_acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best: best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"clean test accuracy (IABN model): {evaluate32(model, test, dev, a.workers):.4f}", flush=True)
    plain = {k.replace("._bn.", "."): v for k, v in best_state.items()}               # IABN._bn.* -> BN.*
    ref = D.build_model(K, "resnet50", pretrained=False); missing = ref.load_state_dict(plain, strict=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); torch.save(plain, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    print(f"saved {a.out} (plain-BN layout, {len(plain)} tensors)", flush=True)


if __name__ == "__main__":
    main()
