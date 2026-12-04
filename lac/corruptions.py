"""Remote-sensing corruptions of the RS-LTTA benchmark.

Ten test corruptions and seven disjoint validation corruptions. Inputs are float images in [0, 1], shape (B, 3, H, W).
Random parameters come from a torch.Generator seeded per batch (`corrupt`) or per image (`corrupt_images`), so every
method sees the same pixels.

Random number generation (audit, 2026-12-01). All random numbers are drawn from a CPU torch.Generator and then moved to
the device of the images (`_Rng`), so a given seed gives the same random numbers, and so the same corrupted pixels up to
floating-point arithmetic, on the CPU and on any GPU (before, the generator lived on the image device, and CPU and CUDA
gave different realizations). The global torch RNG is never used or advanced. Caveat: torch's CPU normal sampler
(randn) is vectorized and may differ between CPU instruction sets / torch versions; uniform draws (rand) are portable.

Which random parameters are drawn once per batch and which per image (decided in the audit to keep as is):
* once per call, shared by all images of the batch: motion_blur blur angle; stripe_noise orientation (vertical or
  horizontal stripes); band_misalign shift direction; v_color_cast channel gains;
* per image (each image of the batch gets its own draw): gaussian_noise and v_speckle (per pixel), salt_pepper (per
  pixel mask), haze (fractal transmission map and airlight level), thin_cloud (fractal cloud mask), stripe_noise stripe
  gains and offsets (per column or row), v_cloud_shadow (fractal shadow mask), v_dead_lines (dead rows and columns);
* deterministic (no random parameter): gaussian_blur, low_resolution, seasonal_shift, v_defocus, v_contrast,
  v_overexpose.
Draws are sequential over the batch, so with `corrupt` the realization of an image also depends on its position and on
the batch size; `corrupt_images` (one generator per image, used by the per-image-corruption sweep streams) removes this
dependence, and there the "once per batch" parameters above are drawn per image.
"""
import math

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

TEST_CORRUPTIONS = ["gaussian_noise", "salt_pepper", "gaussian_blur", "motion_blur", "haze",
                    "thin_cloud", "stripe_noise", "band_misalign", "low_resolution", "seasonal_shift"]
VAL_CORRUPTIONS = ["v_speckle", "v_defocus", "v_cloud_shadow", "v_contrast", "v_overexpose", "v_color_cast", "v_dead_lines"]

# Parameters for severities 1..5 of the test corruptions (the paper uses severity 5).
PARAMS = dict(
    gaussian_noise=[0.04, 0.06, 0.08, 0.10, 0.13], salt_pepper=[0.01, 0.02, 0.04, 0.06, 0.09],
    gaussian_blur=[1.0, 1.5, 2.0, 2.5, 3.0], motion_blur=[5, 9, 13, 17, 21],
    haze=[0.70, 0.55, 0.45, 0.35, 0.25],
    thin_cloud=[(0.55, 0.6), (0.40, 0.7), (0.30, 0.8), (0.20, 0.9), (0.10, 0.95)],
    stripe_noise=[0.02, 0.04, 0.06, 0.09, 0.12], band_misalign=[1, 2, 3, 5, 7],
    low_resolution=[2, 3, 4, 6, 8],
    seasonal_shift=[(-0.05, 0.75), (-0.08, 0.60), (-0.12, 0.45), (-0.16, 0.35), (-0.20, 0.25)])


class _Rng:
    """Seeded CPU torch.Generator plus the target device: random numbers are drawn on the CPU and moved to `device`."""
    def __init__(self, seed, device):
        self.gen = torch.Generator(device="cpu"); self.gen.manual_seed(int(seed) % (2 ** 63 - 1)); self.device = torch.device(device)


def _rand(g, *shape): return torch.rand(*shape, generator=g.gen).to(g.device)
def _randn(g, *shape): return torch.randn(*shape, generator=g.gen).to(g.device)


def fractal_noise(g, B, H, W, octaves=5):
    out = torch.zeros(B, 1, H, W, device=g.device); amp, tot = 1.0, 0.0
    for o in range(octaves):
        r = 2 ** (o + 1)
        out += amp * F.interpolate(_rand(g, B, 1, r + 1, r + 1), size=(H, W), mode="bicubic", align_corners=True)
        tot += amp; amp *= 0.5
    out /= tot
    mn, mx = out.amin((2, 3), keepdim=True), out.amax((2, 3), keepdim=True)
    return (out - mn) / (mx - mn + 1e-6)


# ------------------------------- test corruptions -------------------------------
def gaussian_noise(x, s, g):
    return x + _randn(g, *x.shape) * PARAMS["gaussian_noise"][s - 1]


def salt_pepper(x, s, g):
    amt = PARAMS["salt_pepper"][s - 1]; B, _, H, W = x.shape; u = _rand(g, B, 1, H, W)
    x = torch.where(u < amt / 2, torch.zeros_like(x), x)
    return torch.where(u > 1 - amt / 2, torch.ones_like(x), x)


def gaussian_blur(x, s, g):
    sig = PARAMS["gaussian_blur"][s - 1]; k = 2 * math.ceil(3 * sig) + 1
    return TF.gaussian_blur(x, [k, k], [sig, sig])


def motion_blur(x, s, g):
    L = PARAMS["motion_blur"][s - 1]; ang = _rand(g, 1).item() * math.pi
    k = torch.zeros(L, L, device=x.device); c = (L - 1) / 2
    t = torch.linspace(-c, c, 4 * L, device=x.device)
    xs = (c + t * math.cos(ang)).round().long().clamp(0, L - 1); ys = (c + t * math.sin(ang)).round().long().clamp(0, L - 1)
    k[ys, xs] = 1.0; k = (k / k.sum()).expand(3, 1, L, L); p = L // 2
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k, groups=3)


def haze(x, s, g):
    t0 = PARAMS["haze"][s - 1]; B, _, H, W = x.shape
    t = (t0 + 0.15 * (fractal_noise(g, B, H, W) - 0.5)).clamp(0.1, 1.0)
    A = (0.8 + 0.15 * _rand(g, B, 1, 1, 1)) * torch.tensor([0.95, 0.97, 1.0], device=x.device).view(1, 3, 1, 1)
    return x * t + A * (1 - t)


def thin_cloud(x, s, g):
    thr, op = PARAMS["thin_cloud"][s - 1]; B, _, H, W = x.shape
    m = ((fractal_noise(g, B, H, W) - thr) / (1 - thr)).clamp(0, 1) * op
    return x * (1 - m) + 0.97 * m


def stripe_noise(x, s, g):
    sig = PARAMS["stripe_noise"][s - 1]; B, _, H, W = x.shape
    shape = (B, 3, 1, W) if _rand(g, 1).item() < 0.5 else (B, 3, H, 1)   # vertical or horizontal stripes
    return x * (1 + _randn(g, *shape) * sig / 2) + _randn(g, *shape) * sig


def band_misalign(x, s, g):
    d = PARAMS["band_misalign"][s - 1]; a = _rand(g, 1).item() * 2 * math.pi
    dy, dx = int(round(d * math.sin(a))), int(round(d * math.cos(a)))
    r = torch.roll(x[:, 0:1], shifts=(dy, dx), dims=(2, 3)); b = torch.roll(x[:, 2:3], shifts=(-dy, -dx), dims=(2, 3))
    return torch.cat([r, x[:, 1:2], b], 1)


def low_resolution(x, s, g):
    f = PARAMS["low_resolution"][s - 1]; H, W = x.shape[2:]   # coarser ground sampling: area down-sampling, bilinear up
    lo = F.interpolate(x, size=(max(1, round(H / f)), max(1, round(W / f))), mode="area")
    return F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)


def seasonal_shift(x, s, g):
    hue, sat = PARAMS["seasonal_shift"][s - 1]
    return TF.adjust_saturation(TF.adjust_hue(x.clamp(0, 1), hue), sat)


# ------------------------------- validation corruptions -------------------------------
def v_speckle(x, s, g):
    return x + x * _randn(g, *x.shape) * [0.10, 0.15, 0.20, 0.30, 0.40][s - 1]


def v_defocus(x, s, g):
    r = [1, 2, 3, 4, 6][s - 1]; k = 2 * r + 1
    yy, xx = torch.meshgrid(torch.arange(k, device=x.device) - r, torch.arange(k, device=x.device) - r, indexing="ij")
    ker = ((xx ** 2 + yy ** 2) <= r * r).float(); ker = (ker / ker.sum()).expand(3, 1, k, k)
    return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), ker, groups=3)


def v_cloud_shadow(x, s, g):
    op = [0.3, 0.4, 0.5, 0.6, 0.7][s - 1]; B, _, H, W = x.shape
    m = ((fractal_noise(g, B, H, W) - 0.4) / 0.6).clamp(0, 1)
    return x * (1 - op * m)


def v_contrast(x, s, g):
    c = [0.6, 0.5, 0.4, 0.3, 0.2][s - 1]; mu = x.mean((1, 2, 3), keepdim=True)
    return (x - mu) * c + mu


def v_overexpose(x, s, g):
    return (x * [1.3, 1.5, 1.7, 2.0, 2.4][s - 1]).clamp(0, 1) ** 0.9


def v_color_cast(x, s, g):
    a = [0.10, 0.15, 0.20, 0.30, 0.40][s - 1]
    return x * (1 + a * (2 * _rand(g, 1, 3, 1, 1) - 1))


def v_dead_lines(x, s, g):
    p = [0.02, 0.04, 0.06, 0.10, 0.15][s - 1]; B, _, H, W = x.shape
    rows = (_rand(g, B, 1, H, 1) < p).float(); cols = (_rand(g, B, 1, 1, W) < p).float()
    return x * (1 - torch.clamp(rows + cols, 0, 1))


CORRUPTIONS = {n: globals()[n] for n in TEST_CORRUPTIONS + VAL_CORRUPTIONS}


def corrupt(x, domain, severity, seed):
    """Apply the corruption named by `domain` with a per-batch seed.

    `domain` is a corruption name, or "real:<dataset>" (real target images, unchanged) or "real:<dataset>+<corruption>".
    """
    if domain.startswith("real:"):
        parts = domain[5:].split("+")
        if len(parts) == 1: return x
        domain = parts[1]
    g = _Rng(seed, x.device)   # CPU generator: same realization on every device
    return CORRUPTIONS[domain](x, severity, g).clamp(0, 1)


def corrupt_images(x, domain, severity, seeds):
    """Corrupt every image with its own seed (per-image realization, independent of the batch composition)."""
    if domain.startswith("real:") and "+" not in domain: return x
    return torch.cat([corrupt(x[i:i + 1], domain, severity, s) for i, s in enumerate(seeds)])
