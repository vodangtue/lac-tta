"""Round-2 NOTE check (lac/note_official.py), CPU; needs the UniTTA checkout (UNITTA_DIR) and yacs on PYTHONPATH:
  UNITTA_DIR=/path/to/UniTTA python tests/test_r2_note_memory.py
After each call the official PBRS memory holds copies, not views of the test batches; outputs are identical with and
without the copies (same seed)."""
import os, random, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lac import data as D, note_official as NO

U = os.environ.get("UNITTA_DIR", NO.UNITTA)
if not os.path.exists(os.path.join(U, "core", "adapter", "note.py")):
    print(f"test_r2_note_memory: skipped (no UniTTA checkout at {U})"); sys.exit(0)
NO.UNITTA = U
if U not in sys.path: sys.path.insert(0, U)
try: import timm.models.xcit   # NOTE's module patches timm for RobustBench; the NOTE code itself does not need timm
except ImportError:
    import types
    for _n in ("timm", "timm.models", "timm.models.xcit"): sys.modules[_n] = types.ModuleType(_n)
    sys.modules["timm"].models = sys.modules["timm.models"]; sys.modules["timm.models"].xcit = sys.modules["timm.models.xcit"]

torch.manual_seed(0); K = 10
src = D.build_model(K, "resnet18", pretrained=False).eval()
for m in src.modules():
    if isinstance(m, nn.BatchNorm2d): m.running_mean.normal_(0, 0.2); m.running_var.uniform_(0.5, 2.0)
g = torch.Generator().manual_seed(1)
xs = [torch.rand(12, 3, 64, 64, generator=g) * (0.5 + 0.1 * t) for t in range(6)]


def run_note(compact):
    random.seed(3); torch.manual_seed(3); m = NO.NOTE(src, K, memory=16, compact_memory=compact)
    return m, [m(x).detach() for x in xs]


a, A = run_note(True); b, B = run_note(False)
assert all(torch.equal(p, q) for p, q in zip(A, B))
items_a = [t for per in a.adapter.mem.data for t in per[0]]; items_b = [t for per in b.adapter.mem.data for t in per[0]]
assert len(items_a) == len(items_b) == 16 and all(torch.equal(p, q) for p, q in zip(items_a, items_b))
assert all(t._base is None for t in items_a) and any(t._base is not None for t in items_b)
ptrs = {x.untyped_storage().data_ptr() for x in xs}
assert not any(t.untyped_storage().data_ptr() in ptrs for t in items_a)
print(f"NOTE memory holds copies ({len(items_a)} items, no view of a test batch); outputs identical with / without: ok")
print("test_r2_note_memory: all ok")
