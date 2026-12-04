"""Set up the official UniTTA benchmark code at a pinned commit and add LAC / CASTER as adapters.

  python cifar/install_unitta.py [--dir external/UniTTA]

The checkout is reset to the pinned commit first (so the patches below are applied to pristine files, every time), then:
  * core/adapter/lac_adapters.py  (copied from cifar/unitta_ext)
  * core/adapter/build.py         registry entries "lac" and "caster"
  * configs/adapter/cifar100/{lac,caster}.yaml
  * TTA.py                        additionally saves per-sample predictions, labels, domains, batch ids, CASTER gate
                                  decisions and the seed to the path in the environment variable LACTTA_NPZ (audit fix: the
                                  official script rewrites cfg.OUTPUT_DIR and cfg.MARK, so a path derived from them is not
                                  the one the runner looks for); the evaluation itself is unchanged.
"""
import argparse, os, shutil, subprocess

REPO, COMMIT = "https://github.com/LeapLabTHU/UniTTA.git", "c41bce75f9e2c91872d19f7db58f66ff992edb95"
HERE = os.path.dirname(os.path.abspath(__file__))


def patch(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) == 1, f"{path}: anchor not found exactly once: {old[:60]!r}"
    open(path, "w").write(s.replace(old, new, count))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(os.path.dirname(HERE), "external", "UniTTA"))
    d = ap.parse_args().dir
    if not os.path.exists(d):
        subprocess.check_call(["git", "clone", "-q", REPO, d])
    subprocess.check_call(["git", "-C", d, "fetch", "-q", "--all"]) if subprocess.call(["git", "-C", d, "cat-file", "-e", COMMIT]) else None
    subprocess.check_call(["git", "-C", d, "checkout", "-q", "-f", COMMIT])
    subprocess.check_call(["git", "-C", d, "reset", "-q", "--hard", COMMIT])                       # pristine tracked files
    for extra in ("core/adapter/lac_adapters.py", "configs/adapter/cifar100/lac.yaml", "configs/adapter/cifar100/caster.yaml"):
        p = os.path.join(d, extra)
        if os.path.exists(p): os.remove(p)
    shutil.copy(os.path.join(HERE, "unitta_ext", "lac_adapters.py"), os.path.join(d, "core", "adapter", "lac_adapters.py"))
    b = os.path.join(d, "core", "adapter", "build.py")
    patch(b, "from .unmixtns import UNMIXTNS", "from .unmixtns import UNMIXTNS\nfrom .lac_adapters import LAC_ADAPTER, CASTER_ADAPTER")
    patch(b, '    elif cfg.ADAPTER.NAME == "unmixtns":\n        return UNMIXTNS',
          '    elif cfg.ADAPTER.NAME == "unmixtns":\n        return UNMIXTNS\n    elif cfg.ADAPTER.NAME == "lac":\n        return LAC_ADAPTER\n'
          '    elif cfg.ADAPTER.NAME == "caster":\n        return CASTER_ADAPTER')
    for name in ("lac", "caster"):
        with open(os.path.join(d, "configs", "adapter", "cifar100", f"{name}.yaml"), "w") as f:
            f.write(f"OPTIM:\n  STEPS: 1\n\nADAPTER:\n  NAME: {name}\n")
    t = os.path.join(d, "TTA.py")
    patch(t, "    preds = []\n    gts = []\n", "    preds = []\n    gts = []\n    _log = []  # lac-tta: per-sample log\n")
    patch(t, "        processor.process(accurate, domain)\n",
          "        _acc = getattr(getattr(tta_model, 'caster', None), 'last_accepted', None)\n"
          "        _log.append((batch_id, predict.cpu(), label.cpu(), domain.cpu(), _acc))\n"
          "        processor.process(accurate, domain)\n")
    patch(t, "    processor.calculate()\n",
          "    processor.calculate()\n"
          "    _out = os.environ['LACTTA_NPZ']  # lac-tta: exact output path chosen by the runner\n"
          "    os.makedirs(os.path.dirname(_out), exist_ok=True)\n"
          "    np.savez(_out + '.tmp.npz', batch=np.concatenate([[b] * len(p) for b, p, *_ in _log]),\n"
          "             pred=torch.cat([p for _, p, *_ in _log]).numpy(), label=torch.cat([l for _, _, l, *_ in _log]).numpy(),\n"
          "             domain=torch.cat([dm for _, _, _, dm, _ in _log]).numpy(),\n"
          "             accepted=np.array([-1 if a is None else int(bool(a)) for *_, a in _log]), time_per_sample=np.array(times),\n"
          "             seed=np.array(cfg.SEED), adapter=np.array(cfg.ADAPTER.NAME))\n"
          "    os.replace(_out + '.tmp.npz', _out)\n")
    patch(t, "import time\n", "import time\nimport os\n")
    # -acfg is declared with nargs="+", so it is a list, but merge_from_file needs one path (fails as published)
    patch(t, "    adapter_config_file = args.adapter_config_file\n",
          "    adapter_config_file = args.adapter_config_file\n"
          "    if isinstance(adapter_config_file, (list, tuple)): adapter_config_file = adapter_config_file[0]  # lac-tta\n")
    # RobustBench at this commit expects timm < 1.0 (timm.models.xcit.XCiT); with a newer timm, alias the renamed class
    patch(t, "import logging\nimport torch\n", "import timm.models.xcit as _xcit  # lac-tta: timm >= 1.0\n"
          "if not hasattr(_xcit, 'XCiT') and hasattr(_xcit, 'Xcit'): _xcit.XCiT = _xcit.Xcit\nimport logging\nimport torch\n")
    # sampler, branch reached only with domain correlation 1.0 (setting n111): a size-1 array is assigned to one element,
    # which NumPy >= 2 rejects; take its only element (the same random draw, so the stream is unchanged)
    patch(os.path.join(d, "core", "data", "unittasampler.py"),
          "            self.presampling_states[state_index][0] = np.random.choice(\n                valid_states, size=1\n            )\n",
          "            self.presampling_states[state_index][0] = np.random.choice(\n                valid_states, size=1\n            )[0]  # lac-tta: NumPy >= 2\n")
    print("UniTTA at", COMMIT, "in", d, "with lac / caster adapters")


if __name__ == "__main__":
    main()
