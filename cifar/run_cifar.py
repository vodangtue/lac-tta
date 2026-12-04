"""CIFAR-100-C with the official UniTTA benchmark code (sampler, checkpoint, data, evaluation loop, baselines).

Setup (once, on the GPU machine, with internet):
  python cifar/install_unitta.py                       # official UniTTA at a pinned commit + LAC/CASTER adapters
  pip install -e external/UniTTA/robustbench --no-deps
  # CIFAR-100-C (zenodo 3555552) unpacked to <data>/CIFAR-100-C
Run:
  python cifar/run_cifar.py --data D --out O --check        # clean accuracy of the checkpoint (must be > 70%)
  python cifar/run_cifar.py --data D --out O --smoke        # every method, C1 and C4, a short stream; validates outputs
  python cifar/run_cifar.py --data D --out O [--scen C1 C4] [--methods lac bn unitta tribe] [--seeds 0 1 2] [--gpus 0 1]
  python cifar/run_cifar.py --out O --summary

Scenarios: official UniTTA settings (sh/run.sh), balanced classes and domains, 15 corruptions at severity 5, batch 64,
UNITTA_MAX_STATE_SAMPLES = 100 as in the official script for CIFAR-100:
  C1 = i1n1 (class cor 1/K, domain cor 0.85)   C2 = n111 (0.95, 1.0)   C3 = n1i1 (0.95, 0.067)   C4 = n1n1 (0.95, 0.85)

Audit fixes (2026-11-30):
  * seeds: the official set_random_seed() seeds nothing for SEED <= 0, so seed 0 gave an unseeded, different stream per
    method. Seed k now runs with SEED = 425 + k (425 is the official default), so all methods of a scenario and seed see
    the same stream.
  * output: TTA.py writes the per-sample log to the exact path in LACTTA_NPZ (the official script rewrites OUTPUT_DIR / MARK).
  * a job is finished only if its .npz passes validation (consistent array lengths, contiguous batch ids, labels and
    domains in range, the recorded seed and adapter) and a manifest records the npz SHA-1 and the stream fingerprint
    (SHA-1 of the label and domain sequences); all methods of one scenario/seed must have the same fingerprint, otherwise
    the run is rejected.

Audit round 2 (2026-12-01):
  * --out is made absolute (the jobs run with cwd = the UniTTA checkout);
  * done() requires max_state == 100 explicitly (the smoke runs use 5 and live in <out>/smoke);
  * check_npz returns "invalid" (never crashes) on arrays of unequal length; batch ids must be contiguous;
  * the stream fingerprint of a new run is compared only with manifests that pass done();
  * every manifest records the SHA-1 of lac/method.py, lac/precision.py, lac/baselines.py and cifar/unitta_ext/lac_adapters.py
    (CODE_FILES); done() requires the current values, and the installed adapter copy must equal the source; the class-moment
    and CASTER caches of the adapters carry the code hash in their file names;
  * methods: the six of the paper (source, bn, unitta, lame (official lame.yaml: k-NN affinity, k = 5), tribe, lac);
  * the summary prints a standard deviation only for n >= 2.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
UNITTA = os.path.join(ROOT, "external", "UniTTA")
UNITTA_COMMIT = "c41bce75f9e2c91872d19f7db58f66ff992edb95"
K, ND = 100, 15
SEED0 = 425
SCEN = {  # alias: (official test setting, class correlation, domain correlation)
    "C1": ("i1n1", 0.010, 0.85), "C2": ("n111", 0.95, 1.0), "C3": ("n1i1", 0.95, 0.067), "C4": ("n1n1", 0.95, 0.85)}
METHODS = {"source": "test", "bn": "bn", "unitta": "unitta", "lame": "lame", "tribe": "tribe", "lac": "lac"}
SEEDS = (0, 1, 2)
RUNNER = 3
MAX_STATE = 100   # UNITTA_MAX_STATE_SAMPLES of the official CIFAR-100 script
CODE_FILES = {"lac/method.py": os.path.join(ROOT, "lac", "method.py"), "lac/precision.py": os.path.join(ROOT, "lac", "precision.py"),
              "lac/baselines.py": os.path.join(ROOT, "lac", "baselines.py"),
              "cifar/unitta_ext/lac_adapters.py": os.path.join(HERE, "unitta_ext", "lac_adapters.py")}


def mark(sc, m, sd): return f"{sc}__{m}__seed{sd}"


def command(sc, m, sd, a, max_state):
    setting, cc, cd = SCEN[sc]
    return [sys.executable, "TTA.py", "-acfg", f"configs/adapter/cifar100/{METHODS[m]}.yaml", "-dcfg", "configs/dataset/cifar100.yaml",
            "-pcfg", "configs/protocol/unitta.yaml", "WANDB.MODE", "disabled", "MARK", mark(sc, m, sd), "SEED", str(SEED0 + sd),
            "DATA_DIR", os.path.abspath(a.data), "CKPT_DIR", os.path.abspath(a.ckpt),
            "LOADER.SAMPLER.UNITTA_IMB_FACTOR_DOMAIN", "1.0", "LOADER.SAMPLER.UNITTA_IMB_FACTOR_CLASS", "1.0",
            "LOADER.SAMPLER.UNITTA_COR_FACTOR_MAX_DOMAIN", str(cd), "LOADER.SAMPLER.UNITTA_COR_FACTOR_MAX_CLASS", str(cc),
            "LOADER.SAMPLER.UNITTA_NUM_DOMAINS", str(ND), "LOADER.SAMPLER.UNITTA_NUM_CLASSES", str(K),
            "LOADER.SAMPLER.UNITTA_MAX_STATE_SAMPLES", str(max_state)]


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def code_sha1():
    return {k: sha1(p) for k, p in CODE_FILES.items() if os.path.exists(p)}


def check_install():
    """The adapter file inside the UniTTA checkout must be the current source (otherwise rerun install_unitta.py)."""
    inst = os.path.join(UNITTA, "core", "adapter", "lac_adapters.py")
    if not os.path.exists(inst): raise SystemExit("run cifar/install_unitta.py first")
    if sha1(inst) != sha1(CODE_FILES["cifar/unitta_ext/lac_adapters.py"]):
        raise SystemExit("the installed lac_adapters.py differs from cifar/unitta_ext/lac_adapters.py: rerun cifar/install_unitta.py")


def check_npz(path, m, sd):
    """(ok, reasons, info) of a per-sample log; never raises."""
    try: z = np.load(path, allow_pickle=False)
    except Exception as e: return False, [f"unreadable ({type(e).__name__})"], {}
    need = ("batch", "pred", "label", "domain", "accepted", "time_per_sample", "seed", "adapter")
    miss = [k for k in need if k not in z.files]
    if miss: return False, [f"missing arrays {miss}"], {}
    n = len(z["label"]); why = []
    if n == 0: return False, ["empty"], {}
    if not (len(z["pred"]) == len(z["domain"]) == len(z["batch"]) == len(z["time_per_sample"]) == n):
        return False, ["array lengths differ"], {}
    bt = z["batch"]; ub = np.unique(bt)
    if len(bt) and (np.any(np.diff(bt) < 0)): why.append("batch ids not ordered")
    if len(ub) and not np.array_equal(ub, np.arange(ub[0], ub[0] + len(ub))): why.append("batch ids not contiguous")
    if len(z["accepted"]) != len(ub): why.append("one gate entry per batch expected")
    if n and ((z["label"].min() < 0) or (z["label"].max() >= K)): why.append("labels out of range")
    if n and ((z["domain"].min() < 0) or (z["domain"].max() >= ND)): why.append("domains out of range")
    if n and ((z["pred"].min() < 0) or (z["pred"].max() >= K)): why.append("predictions out of range")
    if why: return False, why, {}
    if int(z["seed"]) != SEED0 + sd: why.append(f"seed {int(z['seed'])} != {SEED0 + sd}")
    if str(z["adapter"]) != METHODS[m]: why.append(f"adapter {z['adapter']} != {METHODS[m]}")
    fp = hashlib.sha1(z["label"].astype(np.int64).tobytes() + b"|" + z["domain"].astype(np.int64).tobytes()).hexdigest()
    return not why, why, dict(n=int(n), batches=int(len(ub)), stream_fp=fp, err=float(100 * (1 - (z["pred"] == z["label"]).mean())) if n else float("nan"))


def done(out, j, max_state=MAX_STATE):
    """A job is done if its manifest matches its npz, the runner, the pinned UniTTA commit, the seed, the expected
    max_state (explicitly) and the current code (CODE_FILES)."""
    p = os.path.join(out, mark(*j)); man = p + ".json"
    if not (os.path.exists(p + ".npz") and os.path.exists(man)): return False
    try: M = json.load(open(man))
    except Exception: return False
    return M.get("npz_sha1") == sha1(p + ".npz") and M.get("unitta_commit") == UNITTA_COMMIT and M.get("runner") == RUNNER \
        and M.get("seed_used") == SEED0 + j[2] and M.get("max_state") == max_state and M.get("code_sha1") == code_sha1() \
        and (M.get("scenario"), M.get("method"), M.get("seed")) == tuple(j)


def lac_options():
    """The options of the LAC the adapter builds (LAC(model, E1, E2) with every constructor default: the fixed "lac" spec)."""
    import inspect
    sys.path.insert(0, ROOT)
    from lac.method import LAC
    return {k: v.default for k, v in inspect.signature(LAC.__init__).parameters.items() if v.default is not inspect._empty}


def finalize(out, j, max_state):
    """Validate a finished job's npz, check the stream fingerprint against the other methods of the same scenario/seed,
    then write its manifest (the job counts as done only then). Returns (ok, message)."""
    sc, m, sd = j; p = os.path.join(out, mark(*j))
    if not os.path.exists(p + ".npz"): return False, "no npz written"
    ok, why, info = check_npz(p + ".npz", m, sd)
    if not ok: os.replace(p + ".npz", p + ".invalid.npz"); return False, "invalid npz: " + "; ".join(why)
    for other in glob.glob(os.path.join(out, f"{sc}__*__seed{sd}.json")):
        try: o = json.load(open(other))
        except Exception: continue
        if (o.get("scenario"), o.get("method"), o.get("seed")) == tuple(j): continue
        if not done(out, (o.get("scenario"), o.get("method"), o.get("seed")), max_state): continue   # only valid manifests count
        if o.get("stream_fp") != info["stream_fp"]:
            os.replace(p + ".npz", p + ".invalid.npz")
            return False, f"stream fingerprint differs from {os.path.basename(other)} (methods saw different streams)"
    M = dict(scenario=sc, method=m, seed=sd, seed_used=SEED0 + sd, max_state=max_state, unitta_commit=UNITTA_COMMIT, runner=RUNNER,
             npz_sha1=sha1(p + ".npz"), code_sha1=code_sha1(), **info, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if m == "lac": M.update(lac_spec="lac", lac_options=lac_options())       # the fixed configuration the adapter runs
    json.dump(M, open(p + ".json.tmp", "w"), indent=1); os.replace(p + ".json.tmp", p + ".json")
    return True, f"ok (n={info['n']}, err={info['err']:.2f}%)"


def worker(a, gpu, queue_dir, J, out, max_state, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=os.pathsep.join([ROOT, UNITTA, os.environ.get("PYTHONPATH", "")]))
    for attempt in (1, 2):
        for j in J:
            if done(out, j, max_state): continue
            if attempt == 2 and not os.path.exists(os.path.join(queue_dir, f"failed__{mark(*j)}")): continue
            try: os.close(os.open(os.path.join(queue_dir, f"{attempt}__{mark(*j)}"), os.O_CREAT | os.O_EXCL))
            except FileExistsError: continue
            log = os.path.join(out, "logs", mark(*j) + ".log"); t0 = time.time()
            with open(log, "a") as f:
                r = subprocess.run(command(*j, a, max_state), cwd=UNITTA, env=dict(env, LACTTA_NPZ=os.path.join(out, mark(*j) + ".npz")),
                                   stdout=f, stderr=subprocess.STDOUT)
            if r.returncode == 0:
                with lock: ok, msg = finalize(out, j, max_state)
            else: ok, msg = False, f"exit {r.returncode}"
            print(f"[gpu {gpu}] {mark(*j)}: {'ok' if ok else 'FAILED'} {msg} ({(time.time() - t0) / 60:.1f} min, log {log})", flush=True)
            if not ok:
                open(os.path.join(queue_dir, f"failed__{mark(*j)}"), "w").close()
                with open(os.path.join(out, "FAILED.txt"), "a") as f: f.write(f"{mark(*j)} attempt {attempt}: {msg}\n")


def run_jobs(a, J, out, max_state):
    import threading
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    left = [j for j in J if not done(out, j, max_state)]
    print(f"{len(J)} jobs, {len(left)} to run on GPUs {a.gpus} x {a.per_gpu} (UNITTA_MAX_STATE_SAMPLES={max_state})", flush=True)
    lock = threading.Lock()
    first = [j for j in left if j[1] == "lac"][:1]                     # build the shared class-moment cache alone
    if first: worker(a, a.gpus[0], tempfile.mkdtemp(prefix="cifar_q0_"), first, out, max_state, lock)
    q = tempfile.mkdtemp(prefix="cifar_q_")
    th = [threading.Thread(target=worker, args=(a, g, q, J, out, max_state, lock)) for g in a.gpus for _ in range(a.per_gpu)]
    for t in th: t.start()
    for t in th: t.join()
    return [j for j in J if not done(out, j, max_state)]


def check_clean(a):
    """Clean CIFAR-100 test accuracy of the benchmark checkpoint (RobustBench reports about 78% for this model)."""
    code = f"""
import torch, torchvision, sys
import timm.models.xcit as _x
if not hasattr(_x, 'XCiT') and hasattr(_x, 'Xcit'): _x.XCiT = _x.Xcit   # RobustBench expects timm < 1.0
sys.path.insert(0, {UNITTA!r})
from robustbench.utils import load_model
m = load_model('Hendrycks2020AugMix_ResNeXt', {os.path.abspath(a.ckpt)!r}, 'cifar100', 'corruptions').cuda().eval()
ds = torchvision.datasets.CIFAR100({os.path.join(os.path.abspath(a.data), 'cifar100_train')!r}, train=False, download=True, transform=torchvision.transforms.ToTensor())
c = n = 0
with torch.no_grad():
    for x, y in torch.utils.data.DataLoader(ds, batch_size=500):
        c += (m(x.cuda()).argmax(1).cpu() == y).sum().item(); n += len(y)
print(f'clean CIFAR-100 test accuracy: {{100 * c / n:.2f}}% on {{n}} images')
assert 100 * c / n > 70, 'clean accuracy far below the published ~78%: wrong checkpoint or preprocessing, stop here'
"""
    subprocess.run([sys.executable, "-c", code], cwd=UNITTA, env=dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, UNITTA])), check=True)


def summary(out, J=None, max_state=MAX_STATE):
    rows, bad = [], []
    for p in sorted(glob.glob(os.path.join(out, "*__seed*.json"))):
        try: M = json.load(open(p)); j = (M["scenario"], M["method"], M["seed"])
        except Exception: bad.append((os.path.basename(p), "unreadable manifest")); continue
        if not done(out, j, max_state): bad.append((os.path.basename(p), "manifest does not match its npz / current runner / code")); continue
        z = np.load(p[:-5] + ".npz"); dom = np.unique(z["domain"])
        per_dom = [100 * (1 - (z["pred"][z["domain"] == d] == z["label"][z["domain"] == d]).mean()) for d in dom]
        acc = z["accepted"]
        rows.append(dict(scenario=M["scenario"], method=M["method"], seed=M["seed"], n=M["n"], batches=M["batches"], stream_fp=M["stream_fp"],
                         err=M["err"], err_domain_mean=float(np.mean(per_dom)),
                         accept_rate=100 * float((acc == 1).mean()) if (acc >= 0).any() else np.nan,
                         ms_per_sample=1e3 * float(np.mean(z["time_per_sample"])), npz_sha1=M["npz_sha1"]))
    import pandas as pd
    R = pd.DataFrame(rows)
    if not len(R): print("no valid results"); return R
    fp = R.groupby(["scenario", "seed"]).stream_fp.nunique()[lambda x: x > 1]
    if len(fp): raise RuntimeError(f"methods of one scenario/seed saw different streams: {list(fp.index)}")
    R.to_csv(os.path.join(out, "cifar100c_runs.csv"), index=False)
    g = R.groupby(["method", "scenario"]).err
    mu, sd, n = g.mean(), g.std(), g.count()
    T = pd.Series({k: f"{mu[k]:.2f}" + (f" ± {sd[k]:.2f}" if n[k] >= 2 else "") + f" (n={n[k]})" for k in mu.index}).unstack()
    T = T.reindex([m for m in METHODS if m in T.index])
    md = ["# CIFAR-100-C (official UniTTA sampler, ResNeXt-29 AugMix, batch 64): error %, mean ± sd over seeds", "", T.to_markdown(), "",
          "Scenarios: " + "; ".join(f"{k} = {v[0]} (class cor {v[1]}, domain cor {v[2]})" for k, v in SCEN.items()),
          f"Seeds k = 0, 1, 2 run with SEED = {SEED0} + k; every method of a scenario and seed saw the identical stream (fingerprint checked)."]
    md += ["", "Time per sample (ms; shared GPUs, indicative only): " + json.dumps(R.groupby("method").ms_per_sample.mean().round(3).to_dict())]
    if J:
        miss = [mark(*j) for j in J if not done(out, j, max_state)]
        md += ["", f"Planned jobs not done: {len(miss)} {miss}"]
    if bad: md += ["", f"Rejected: {bad}"]
    open(os.path.join(out, "CIFAR100C.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results_cifar"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--gpus", nargs="+", default=["0"]); ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--scen", nargs="+", default=list(SCEN)); ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args(); a.out = os.path.abspath(a.out); a.ckpt = os.path.abspath(a.ckpt or os.path.join(a.out, "ckpt"))
    bad = [m for m in a.methods if m not in METHODS]
    if bad: raise SystemExit(f"unknown CIFAR methods {bad} (known: {list(METHODS)})")
    J = [(sc, m, sd) for sd in a.seeds for sc in a.scen for m in a.methods]
    if a.summary: return summary(a.out, J)
    check_install()
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    if a.check: return check_clean(a)
    if a.smoke:   # short streams (max 5 samples per state): every method end to end, outputs validated, identical streams
        out = os.path.join(a.out, "smoke"); Js = [(sc, m, 0) for sc in ("C1", "C4") for m in a.methods]
        left = run_jobs(a, Js, out, 5)
        if left: raise SystemExit(f"CIFAR smoke test failed: {[mark(*j) for j in left]} (see {out}/FAILED.txt)")
        summary(out, Js, max_state=5); print("CIFAR smoke test passed", flush=True); return
    left = run_jobs(a, J, a.out, 100)
    summary(a.out, J)
    if left: raise SystemExit(f"CIFAR: {len(left)} planned jobs not done")


if __name__ == "__main__":
    main()
