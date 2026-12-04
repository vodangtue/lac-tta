"""Process-wide precision switch for test-time adaptation runs.

Every method runs its forward passes under float16 autocast on CUDA ("amp", the default). When a finished run has a
non-finite output, run.run_one reruns the whole run from scratch inside `fp32()`, where autocast and the gradient scaler
are disabled for every method.

Methods ask `amp_enabled()` (helpers: `autocast(x)`, `grad_scaler(x)`), e.g.
    def _amp(x): return torch.autocast(device_type=x.device.type, dtype=torch.float16,
                                       enabled=x.device.type == "cuda" and precision.amp_enabled())
So that code which has not been patched yet is covered too, `fp32()` also replaces `torch.autocast`, `torch.amp.autocast`
and `torch.amp.GradScaler` for its duration by subclasses that force enabled=False (both are looked up at call time by
every method of this repository; nothing imports them by name). The previous objects are restored on exit.
Not thread-safe by design: one run per process at a time (as in run.py / run_all.py).
"""
import contextlib

import torch

_AMP = [True]


def amp_enabled():
    """True unless inside fp32(): methods may use float16 autocast (on CUDA only)."""
    return _AMP[0]


def autocast(x, dtype=torch.float16):
    """Autocast context for the device of tensor x: enabled on CUDA unless inside fp32()."""
    dev = x.device.type if isinstance(x, torch.Tensor) else torch.device(x).type
    return torch.autocast(device_type=dev, dtype=dtype, enabled=dev == "cuda" and amp_enabled())


def grad_scaler(x):
    dev = x.device.type if isinstance(x, torch.Tensor) else torch.device(x).type
    return torch.amp.GradScaler(dev, enabled=dev == "cuda" and amp_enabled())


_AutocastBase = torch.amp.autocast_mode.autocast
_ScalerBase = torch.amp.grad_scaler.GradScaler


class _AutocastOff(_AutocastBase):
    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        super().__init__(device_type, dtype=dtype, enabled=False, cache_enabled=cache_enabled)


class _ScalerOff(_ScalerBase):
    def __init__(self, device="cuda", init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True):
        super().__init__(device, init_scale, growth_factor, backoff_factor, growth_interval, enabled=False)


@contextlib.contextmanager
def fp32():
    """Run the enclosed code without autocast and without gradient scaling (float32 everywhere)."""
    saved = (_AMP[0], torch.autocast, torch.amp.autocast, torch.amp.GradScaler)
    _AMP[0] = False
    torch.autocast = _AutocastOff; torch.amp.autocast = _AutocastOff; torch.amp.GradScaler = _ScalerOff
    try:
        yield
    finally:
        _AMP[0], torch.autocast, torch.amp.autocast, torch.amp.GradScaler = saved
