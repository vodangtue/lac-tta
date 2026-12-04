# Strong augmentation of TRIBE / ROID / RoTTA (lac.baselines.strong_aug, shared by lac/roid_rotta.py) against the official
# UniTTA core/utils/custom_transforms.get_tta_transforms(cfg) (the function tribe.py, rotta.py and roid.py call), CPU.
#   UNITTA_DIR=/path/to/UniTTA python tests/test_baselines_aug.py
# 1. exact equality: same torch random state -> identical outputs (several image sizes, batch sizes and seeds);
# 2. distribution: the parameters each transform draws (recorded by wrapping torchvision.transforms.functional), over
#    many draws, for the port and for the official code: colour-operation order, factor ranges, padding mode, size of the
#    image that is rotated / translated / blurred, translation range and std, flip rate; plus, for reference, the
#    translation of the earlier tensor re-implementation (half the official range).
# 3. ROID variant (padding_mode="reflect", cotta_augs=False, as mariodoebler/test-time-adaptation methods/roid.py):
#    exact equality with a reference pipeline assembled from the official classes (UniTTA custom_transforms.Clip /
#    ColorJitterPro + torchvision Pad(reflect) / RandomAffine(fill 0) / CenterCrop / RandomHorizontalFlip, in the order
#    of that repository's transforms_cotta.get_tta_transforms with cotta_augs=False), and its drawn parameters: reflect
#    padding, no blur, no noise; and the ROID class of lac/roid_rotta.py really calls it with those arguments.
# Imports only custom_transforms.py from the checkout (torch, torchvision, numpy, PIL); no other dependency.
import importlib.util, math, os, sys, types
from collections import Counter
import torch
import torchvision.transforms.functional as TFm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from lac import baselines as BL, roid_rotta as RR

_U = os.environ.get("UNITTA_DIR", "external/UniTTA")
spec = importlib.util.spec_from_file_location("unitta_custom_transforms", os.path.join(_U, "core", "utils", "custom_transforms.py"))
CT = importlib.util.module_from_spec(spec); spec.loader.exec_module(CT)
official = lambda n: CT.get_tta_transforms(types.SimpleNamespace(INPUT=types.SimpleNamespace(SIZE=(n, n))))
assert RR.strong_aug is BL.strong_aug, "ROID / RoTTA must use the shared implementation"

# ---- 1. exact equality
worst = 0.0
for n, B in ((32, 8), (64, 4), (224, 2)):
    off = official(n)
    for seed in range(6):
        g = torch.Generator().manual_seed(1000 + seed); x = torch.rand(B, 3, n, n, generator=g) * 1.2 - 0.1
        torch.manual_seed(seed); a = off(x.clone()); ra = torch.rand(1)
        torch.manual_seed(seed); b = BL.strong_aug(x.clone()); rb = torch.rand(1)
        assert a.shape == b.shape == x.shape and torch.equal(a, b), (n, B, seed)
        assert torch.equal(ra, rb), "the port must consume the random state exactly as the official code"
        worst = max(worst, (a - b).abs().max().item())
print(f"exact equality with the official get_tta_transforms: n in (32, 64, 224), 6 seeds each, max |diff| = {worst:.1e}")


# ---- 2. drawn parameters
def record(fn, n, draws, seed=0):
    rec = dict(order=[], factors={}, pad=[], affine=[], blur=[], flip=0)
    names = {"adjust_brightness": "b", "adjust_contrast": "c", "adjust_saturation": "s", "adjust_hue": "h", "adjust_gamma": "g"}
    saved = {k: getattr(TFm, k) for k in list(names) + ["pad", "affine", "gaussian_blur", "hflip"]}
    cur = []
    def colour(k):
        def f(img, v, *a, **kw):
            cur.append(names[k]); rec["factors"].setdefault(names[k], []).append(float(v)); return saved[k](img, v, *a, **kw)
        return f
    for k in names: setattr(TFm, k, colour(k))
    TFm.pad = lambda img, padding, fill=0, padding_mode="constant": (rec["pad"].append((padding, padding_mode, tuple(img.shape[-2:]))), saved["pad"](img, padding, fill, padding_mode))[1]
    def affine(img, angle, translate, scale, shear, *a, **kw):
        rec["affine"].append((angle, translate[0], translate[1], scale, tuple(img.shape[-2:]))); return saved["affine"](img, angle, translate, scale, shear, *a, **kw)
    TFm.affine = affine
    def blur(img, kernel_size, sigma=None):
        rec["blur"].append((tuple(kernel_size), sigma[0], tuple(img.shape[-2:]))); return saved["gaussian_blur"](img, kernel_size, sigma)
    TFm.gaussian_blur = blur
    def hflip(img): rec["flip"] += 1; return saved["hflip"](img)
    TFm.hflip = hflip
    try:
        torch.manual_seed(seed); x = torch.rand(1, 3, n, n)
        for _ in range(draws):
            cur.clear(); fn(x); rec["order"].append("".join(cur))
    finally:
        for k, v in saved.items(): setattr(TFm, k, v)
    return rec


def summary(rec, n):
    t = torch.tensor([[a[1], a[2]] for a in rec["affine"]], dtype=torch.float64)
    ang = torch.tensor([a[0] for a in rec["affine"]]); sc = torch.tensor([a[3] for a in rec["affine"]]); sig = torch.tensor([b[1] for b in rec["blur"]])
    rng = {k: (min(v), max(v)) for k, v in rec["factors"].items()}
    return dict(orders=len(Counter(rec["order"])), first_op=dict(Counter(o[0] for o in rec["order"])), factor_ranges=rng,
                pad=sorted(set((p[0], p[1]) for p in rec["pad"])), affine_on=sorted(set(a[4] for a in rec["affine"])),
                blur_on=sorted(set(b[2] for b in rec["blur"])), kernel=sorted(set(b[0] for b in rec["blur"])),
                t_max=float(t.abs().max()), t_std=float(t.std()), t_integer=bool(torch.equal(t, t.round())),
                angle=(float(ang.min()), float(ang.max())), scale=(float(sc.min()), float(sc.max())), sigma=(float(sig.min()), float(sig.max())) if len(sig) else None,
                flip_rate=rec["flip"] / len(rec["order"]))


n, draws = 64, 3000
s_port, s_off = summary(record(BL.strong_aug, n, draws), n), summary(record(official(n), n, draws), n)
for k in s_port: print(f"  {k:13s} port {s_port[k]}\n  {'':13s} offi {s_off[k]}")
assert s_port == s_off, "the port's drawn parameters differ from the official ones"
# expected values from the official definition
assert s_port["orders"] >= 100 and all(c > draws / 5 * 0.8 for c in s_port["first_op"].values())   # random order (120 permutations)
assert s_port["pad"] == [(n // 2, "edge")] and s_port["affine_on"] == [(2 * n, 2 * n)] and s_port["blur_on"] == [(2 * n, 2 * n)]
assert s_port["t_integer"] and s_port["t_max"] == n / 8 and abs(s_port["t_std"] - (n / 8) / math.sqrt(3)) < 0.15
lo_hi = dict(b=(0.6, 1.4), c=(0.7, 1.3), s=(0.5, 1.5), h=(-0.06, 0.06), g=(0.7, 1.3))
for k, (lo, hi) in lo_hi.items():
    a, b = s_port["factor_ranges"][k]; assert lo <= a < lo + 0.01 * (hi - lo) and hi - 0.01 * (hi - lo) < b <= hi, k
assert -15 <= s_port["angle"][0] < -14.9 and 14.9 < s_port["angle"][1] <= 15 and 0.9 <= s_port["scale"][0] < 0.901 and 1.099 < s_port["scale"][1] <= 1.1
assert 0.001 <= s_port["sigma"][0] < 0.01 and 0.49 < s_port["sigma"][1] <= 0.5 and abs(s_port["flip_rate"] - 0.5) < 0.03
# the earlier tensor re-implementation: tx = U(-1/16, 1/16) * 2 in grid coordinates [-1, 1] = U(-n/16, n/16) px, continuous
old_std = (n / 16) / math.sqrt(3)
print(f"translation per axis at n = {n}: official/port max {s_port['t_max']:.1f} px, std {s_port['t_std']:.2f} px "
      f"(theory {(n / 8) / math.sqrt(3):.2f}); earlier re-implementation max {n / 16:.1f} px, std {old_std:.2f} px")

# ---- 3. ROID variant
import torchvision.transforms as T
roid_ref = lambda n: T.Compose([CT.Clip(0.0, 1.0),
                                CT.ColorJitterPro(brightness=[0.6, 1.4], contrast=[0.7, 1.3], saturation=[0.5, 1.5], hue=[-0.06, 0.06], gamma=[0.7, 1.3]),
                                T.Pad(padding=int(n / 2), padding_mode="reflect"),
                                T.RandomAffine(degrees=[-15, 15], translate=(1 / 16, 1 / 16), scale=(0.9, 1.1), shear=None,
                                               interpolation=T.InterpolationMode.BILINEAR, fill=0),
                                T.CenterCrop(size=n), T.RandomHorizontalFlip(p=0.5), CT.Clip(0.0, 1.0)])
roid_port = lambda x: BL.strong_aug(x, padding_mode="reflect", cotta_augs=False)
for n_, B in ((32, 8), (64, 4), (224, 2)):
    ref = roid_ref(n_)
    for seed in range(6):
        g = torch.Generator().manual_seed(2000 + seed); x = torch.rand(B, 3, n_, n_, generator=g) * 1.2 - 0.1
        torch.manual_seed(seed); a = ref(x.clone()); ra = torch.rand(1)
        torch.manual_seed(seed); b = roid_port(x.clone()); rb = torch.rand(1)
        assert torch.equal(a, b) and torch.equal(ra, rb), ("ROID variant", n_, B, seed)
r_roid = record(roid_port, n, draws); s_roid = summary(r_roid, n)
assert summary(record(roid_ref(n), n, draws), n) == s_roid
assert s_roid["pad"] == [(n // 2, "reflect")] and not r_roid["blur"] and s_roid["affine_on"] == [(2 * n, 2 * n)]
assert s_roid["orders"] >= 100 and s_roid["t_max"] == n / 8 and s_roid["t_integer"] and abs(s_roid["flip_rate"] - 0.5) < 0.03
# no noise and no blur: the exact equality above is with a reference that has neither step
# the ROID class asks for this variant, RoTTA for the default one
calls = []
_orig = RR.strong_aug
RR.strong_aug = lambda x, **kw: (calls.append(kw), _orig(x, **kw))[1]
try:
    from lac import data as Dd
    torch.manual_seed(0); src = Dd.build_model(5, "resnet18", pretrained=False).eval()
    RR.ROID(src, 5)(torch.rand(8, 3, 32, 32)); roid_calls = list(calls); calls.clear()
    RR.RoTTA(src, 5, memory_size=4, update_frequency=4)(torch.rand(4, 3, 32, 32)); rotta_calls = list(calls)
finally:
    RR.strong_aug = _orig
assert roid_calls and all(c == dict(padding_mode="reflect", cotta_augs=False) for c in roid_calls), roid_calls
assert rotta_calls and all(c == {} for c in rotta_calls), rotta_calls
print(f"ROID variant: identical to the reference pipeline (reflect padding, no blur, no noise) for n in (32, 64, 224); "
      f"drawn parameters identical; pad {s_roid['pad']}, blur calls {len(r_roid['blur'])}; ROID calls {roid_calls[0]}, RoTTA calls default")
print("strong augmentation: identical to the official get_tta_transforms (default and ROID variants)")
