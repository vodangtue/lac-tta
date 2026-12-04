#!/usr/bin/env bash
# One-time setup on a rented Linux GPU machine (RTX 4090 24 GB for the main run; A100 for the big TRIBE jobs).
# Usage:  bash setup_rent.sh [DATA_DIR] [--no-cifar]        (default DATA_DIR = ~/data; the A100 uses --no-cifar)
# Fails loudly (exit != 0) at the first problem. Steps:
#   0. system packages (python3-venv, git, wget; apt-get if missing), Python 3.10-3.13
#   1. venv, the pinned torch build, requirements with constraints.txt (versions compatible with datasets==3.2.0 and torch 2.8)
#   2. host checks: torch.cuda.is_available(), GPU memory, RAM, disk
#   3. official UniTTA (pinned commit) + RobustBench (no deps)
#   4. prefetch into TORCH_HOME / the Hugging Face cache: VGG19_Weights.DEFAULT (ReservoirTTA), ResNet-50 / ResNet-18 ImageNet
#      weights (IABN training), every dataset repository at its pinned revision (lac.data.HF_REVISIONS); the driver later
#      runs its workers with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1
#   5. CIFAR-100-C (Zenodo record 3555552); RobustBench checkpoint and CIFAR-100 test set via `cifar/run_cifar.py --check`
#      (clean accuracy > 70%)
#   6. unit tests, pip freeze
# Both machines MUST get the identical torch build: run.summarize rejects runs whose (device type, torch version string)
# differ from the rest of the results folder, and run_all.py --machine a100 refuses a kit made with another build or code.
# The build is pinned here (TORCH_VERSION / TORCHVISION_VERSION / TORCH_INDEX); change it only for both machines at once.
# Environment: LACTTA_MIN_RAM_GB (48), LACTTA_MIN_DISK_GB (150), LACTTA_MIN_VRAM_GB (23). A shard machine (RTX 4090, --no-cifar)
# can use LACTTA_MIN_DISK_GB=60. The standard HF_ENDPOINT (e.g. https://hf-mirror.com on a host in mainland China) and
# PIP_INDEX_URL are used by the downloads below if they are set. No upload tool is installed here: the results are uploaded
# by scripts/upload_hf.py (huggingface_hub, from the requirements; see the header of scripts/self_terminate.sh).
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(pwd)
DATA=${1:-$HOME/data}
CIFAR=1
if [ "${2:-}" = "--no-cifar" ]; then CIFAR=0; fi
TORCH_VERSION=${TORCH_VERSION:-2.8.0+cu128}; TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.23.0+cu128}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
MIN_RAM=${LACTTA_MIN_RAM_GB:-48}; MIN_DISK=${LACTTA_MIN_DISK_GB:-150}; MIN_VRAM=${LACTTA_MIN_VRAM_GB:-23}
log() { echo "[setup $(date '+%F %T')] $*"; }
die() { echo "SETUP FAILED: $*" >&2; exit 1; }
log "HF_ENDPOINT=${HF_ENDPOINT:-(not set)}  PIP_INDEX_URL=${PIP_INDEX_URL:-(not set)}  min RAM/disk/VRAM: $MIN_RAM/$MIN_DISK/$MIN_VRAM GB"

# ---------------------------------------------------------------------------------- 0. system packages, Python version
command -v python3 >/dev/null || die "python3 not found"
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$PYV" in
  3.10|3.11|3.12) ;;
  3.13) log "WARNING: Python 3.13: datasets 3.2.0 pins dill<0.3.9 / multiprocess<0.70.17, which predate 3.13; the prep tests and the offline load check of run_all.py catch a broken install (3.10-3.12 recommended)";;
  *) die "Python $PYV: need 3.10-3.13";;
esac
NEED=""
for c in git wget; do command -v "$c" >/dev/null || NEED="$NEED $c"; done
if ! python3 -c "import ensurepip, venv" 2>/dev/null; then NEED="$NEED python3-venv python${PYV}-venv"; fi
if [ -n "$NEED" ]; then
  log "installing system packages:$NEED"
  SUDO=""; if [ "$(id -u)" != 0 ]; then SUDO="sudo"; fi
  command -v apt-get >/dev/null || die "missing$NEED and no apt-get: install them by hand"
  $SUDO apt-get update -q || die "apt-get update failed (missing:$NEED)"
  # shellcheck disable=SC2086
  $SUDO apt-get install -y -q $NEED || $SUDO apt-get install -y -q python3-venv git wget || die "apt-get install$NEED failed"
fi
for c in git wget; do command -v "$c" >/dev/null || die "$c still missing"; done

# ---------------------------------------------------------------------------------- 1. venv, torch, requirements
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || die "python3 -m venv failed (python${PYV}-venv missing?)"; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "$TORCH_INDEX"
pip install -q -r requirements.txt -c constraints.txt
python -c "import torch, sys; v = torch.__version__; print('torch', v, 'cuda', torch.version.cuda, 'hip', getattr(torch.version, 'hip', None), 'cudnn/miopen', torch.backends.cudnn.version()); sys.exit(0 if v == '${TORCH_VERSION}' else 'torch build differs from TORCH_VERSION')"

# ---------------------------------------------------------------------------------- 2. host checks
mkdir -p "$DATA"
python - "$DATA" "$MIN_RAM" "$MIN_DISK" "$MIN_VRAM" <<'EOF'
import shutil, sys, torch
data, min_ram, min_disk, min_vram = sys.argv[1], *map(float, sys.argv[2:])
assert torch.cuda.is_available(), "torch.cuda.is_available() is False (driver / CUDA build)"
free, total = (v / 2 ** 30 for v in torch.cuda.mem_get_info())
print(f"GPU {torch.cuda.get_device_name(0)}: {total:.1f} GB, {free:.1f} GB free; {torch.cuda.device_count()} device(s)")
assert total >= min_vram, f"GPU memory {total:.1f} GB < {min_vram} GB"
assert free >= min_vram - 1, f"only {free:.1f} GB free on the GPU: another process holds GPU memory"
ram = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal:")) / 2 ** 20
print(f"RAM {ram:.0f} GB")
assert ram >= min_ram, f"RAM {ram:.0f} GB < {min_ram} GB"
if ram < 64: print("WARNING: RAM < 64 GB (tight for 3 workers)")
disk = shutil.disk_usage(data).free / 2 ** 30
print(f"free disk at {data}: {disk:.0f} GB")
assert disk >= min_disk, f"free disk {disk:.0f} GB < {min_disk} GB"
EOF

# ---------------------------------------------------------------------------------- 3. official UniTTA, RobustBench
# RobustBench is installed without its pins (pandas~=1.3, timm~=0.6 would downgrade the environment); the timm rename is
# handled in the patched TTA.py / run_cifar.py.
pip install -q "setuptools<81" yacs einops prettytable tqdm setproctitle scikit-learn timm geotorch torchdiffeq requests Jinja2 tabulate matplotlib pytest -c constraints.txt
python cifar/install_unitta.py
pip install -q -e external/UniTTA/robustbench --no-deps

# ---------------------------------------------------------------------------------- 4. prefetch weights and datasets
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}
python - <<'EOF'
from torchvision.models import VGG19_Weights, ResNet50_Weights, ResNet18_Weights
for w in (VGG19_Weights.DEFAULT, ResNet50_Weights.IMAGENET1K_V2, ResNet18_Weights.IMAGENET1K_V1):
    sd = w.get_state_dict(progress=False); print("weights", w, len(sd), "tensors")
EOF
python - <<'EOF'
from lac import data as D
for repo, rev in D.HF_REVISIONS.items():
    ds = D._load_dataset(repo); print("dataset", repo, rev[:12], {k: len(v) for k, v in ds.items()})
EOF
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -c "from lac import data as D; D.load_resisc45(); print('RESISC45 loads offline: ok')" \
  || die "the dataset cache does not load offline (HF_HUB_OFFLINE=1)"

# ---------------------------------------------------------------------------------- 5. CIFAR-100-C, RobustBench checkpoint
if [ $CIFAR = 1 ]; then   # CIFAR-100-C (zenodo record 3555552, ~2.9 GB): 19 corruptions x 50k images as .npy
  if [ ! -f "$DATA/CIFAR-100-C/labels.npy" ]; then
    wget -q --show-progress -O "$DATA/CIFAR-100-C.tar" "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
    tar -xf "$DATA/CIFAR-100-C.tar" -C "$DATA" && rm "$DATA/CIFAR-100-C.tar"
  fi
  # RobustBench checkpoint (Hendrycks2020AugMix_ResNeXt) into DATA/robustbench_ckpt (run_all.py passes the same --ckpt) and
  # the clean CIFAR-100 test set; clean accuracy must be > 70%
  python cifar/run_cifar.py --data "$DATA" --out "$DATA/cifar_setup_check" --ckpt "$DATA/robustbench_ckpt" --check
fi

# ---------------------------------------------------------------------------------- 6. tests, environment record
python tests/test_units.py | tail -3
pip freeze > ENV_FREEZE_setup.txt
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
elif command -v rocm-smi >/dev/null; then rocm-smi --showproductname || true; fi      # AMD GPUs (ROCm build of torch)
echo "setup ok. data: $DATA   torch: $(python -c 'import torch; print(torch.__version__)')   python: $PYV   (pip freeze: $REPO/ENV_FREEZE_setup.txt)"
