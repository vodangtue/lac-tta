"""Single-machine driver of the full rerun: one RTX 4090 (24 GB) for everything, plus a short A100 session for the
TRIBE jobs that need more than 24 GB. No local watcher is needed: the driver finishes by itself (summaries, results zip,
checkpoint zip, DONE marker), and scripts/self_terminate.sh uploads both zips and stops the rented machine afterwards.

  setsid python run_all.py --machine 4090 --ckpt CK/source_resnet50_hf_224.pt --ckpt18 CK/source_resnet18_resisc45_224.pt \\
                    --out results --cifar-data ~/data --research-dir ~/research_code     # everything (resumes when started again)
  python run_all.py ... --only prep                                         # attended pre-flight (do this first)
  setsid python run_all.py --machine a100 --ckpt CK/source_resnet50_hf_224.pt --kit a100_kit.zip --out results_a100
  python run_all.py ... --dry-run                                           # plan, status, estimated GPU-hours
  python run_all.py --out results --finish-only [--import results_a100.zip] # summaries, zips, DONE (also used by self_terminate.sh)

Three machines (--shard K/N splits the non-big final-fixed / final-selected jobs, shard_of; same split on every machine):
  A  setsid python run_all.py --machine 4090 --run-big-here --shard 1/3 --shard-weights 1,5,5 --ckpt ... --ckpt18 ... --out results ...
     (main, a >= 40-GB GPU: everything above, all validation and big jobs, only shard 1 of the final jobs; makes a100_kit.zip)
  B  setsid python run_all.py --machine shard --shard 2/3 --shard-weights 1,5,5 --kit a100_kit.zip --ckpt ... --ckpt18 ... --out results_s2
  C  the same with --shard 3/3 --out results_s3   (RTX 4090: prep from the kit, final-fixed, then final-selected once the
     main machine's runs/selection.json is put into <out>/inbox/selection.json or given with --selection; no tables)
  python run_all.py --dry-run --shard 1/3 --shard-weights 1,5,5             # estimated hours per shard (choose the weights)
Results zips: results_<machine>.zip unsharded, results_<machine>_<K>of<N>.zip sharded (results_4090_1of3.zip,
results_shard_2of3.zip, ...; checkpoint zips likewise); merged on the owner's PC with paper_tools/merge_results.py.

Phases on the 4090 (scripts/make_plan.py describes them): prep -> validation -> final-fixed -> cifar -> analysis -> cpu ->
selection -> final-selected -> audit -> bench -> finish. The A100 machine runs prep -> a100 -> finish; its results zip is put
into <out>/inbox/ of the 4090 (by hand, or by LACTTA_FETCH_CMD, a shell command the driver runs in <out>/inbox before each
look), and the driver imports exactly the planned big jobs from it after verifying every run (run.validate_run). Runs of
earlier campaigns are never reused (there is no --prev).

Prep (fails closed; nothing else runs if it fails): host checks (free GPU memory: >= 23 GB on a 4090, 40 / 80 GB A100
detected; RAM >= 48 GB; disk >= 150 GB), the A100 kit check (before anything else on the A100), pip freeze, tests (units,
pipeline, data, runner; on the 4090 also the equivalence tests -> <out>/equivalence.json), checkpoint pins, pools and
statistics, IABN / RECAL checkpoints, reference checks (run.py --refcheck), A100 kit, GPU smoke tests. CIFAR install/check/smoke failures only
mark the cifar phase failed. Every other phase runs in its own try/except: one failing auxiliary phase never skips a later one.

Jobs: --concurrency at a time on the GPU, each worker process claims one job at a time. A claim is a file with pid, host,
boot id, start time and a heartbeat; a claim whose process is gone or whose heartbeat is older than --stale-min minutes is
taken over (crash-safe). Admission is by a GPU memory budget (min(default, free - 2 GB) at prep; suite.MEM_GB, raised by
the measured smoke-test peaks). Attempts: "start" is recorded before a job runs (a job that kills its process is counted);
infrastructure errors (Context creation, dataset hub, checkpoint load) are not counted and are retried with backoff; an
out-of-memory failure (CUDA / cuDNN / cuBLAS allocation) and every last attempt run alone on the GPU. A job is attempted
at most --max-attempts times; given-up jobs get their attempts back when the driver is restarted (--no-retry-failed to
keep them). A worker exits (a fresh one takes over) after a CUDA error that is not out-of-memory or 2 failed jobs in a row;
a job running longer than max(1 h, 6 x its estimate) is killed (progress/watchdog.log). Workers run with HF_HUB_OFFLINE=1.
Selection (suite.select --partial): per family; a missing validation run blocks only its family's selected jobs (LAC is
fixed, suite.FIXED). While the A100's validation runs are missing, the selected jobs of the other families run; after
--wait-import-hours, missing big validation runs are tried here, alone (risk of out-of-memory).
--deadline HH:MM / --budget-hours or a file <out>/STOP stop new jobs; running jobs get --grace-min minutes,
then the finisher runs. A STOP left from an earlier run is moved to STOP.previous when the driver starts.
Exit codes: 0 complete, 3 planned work or a phase not done, 4 selection refused or incomplete (blocked families).
"""
import argparse
import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import suite  # noqa: E402

PY = sys.executable
MACHINE = {"4090": dict(concurrency=3, mem_gb=22.0, speed=1.25), "a100": dict(concurrency=2, mem_gb=70.0, speed=1.0),
           "shard": dict(concurrency=3, mem_gb=22.0, speed=1.25)}   # shard: an RTX 4090 running shard K>=2 of the final jobs
A100_40GB = dict(concurrency=1, mem_gb=36.0)                    # A100 40 GB: one big TRIBE job at a time
MIN_FREE_GB_4090 = 23.0                                          # refuse a 4090 whose GPU is not (nearly) empty
BIG_CARD_GB = 38.0                                               # main machine on a >= 40-GB card: budget free - reserve
GPU_RESERVE_GB = 2.0                                             # budget = min(default, free - reserve)
PHASES = {"4090": ["prep", "validation", "final-fixed", "cifar", "analysis", "cpu", "selection", "final-selected", "audit", "bench"],
          "a100": ["prep", "a100"], "shard": ["prep", "final-fixed", "final-selected"]}
JOB_PHASES = ("validation", "final-fixed", "final-selected", "a100", "validation-big")
SHARDED = ("final-fixed", "final-selected")                     # phases split by --shard K/N (validation: main machine only)
SELECTION_POLL_S = 300                                           # shard: look for <out>/inbox/selection.json every 5 min
# phase-specific worker settings: missing big validation runs tried on the 4090 after the A100 wait: one job, alone, once
PHASE_CONF = {"validation-big": dict(concurrency=1, alone=True, max_attempts=1)}
OOM_PATTERNS = ("out of memory", "cudnn_status_alloc_failed", "cublas_status_alloc_failed", "unable to find a valid cudnn algorithm")
INFRA_PATTERNS = ("huggingface_hub", "hfhubhttperror", "offlinemodeisenabled", "localentrynotfounderror", "connectionerror",
                  "readtimeout", "connecttimeout", "temporary failure in name resolution", "no space left on device")
INFRA_MAX_CONSECUTIVE = 8                                        # a worker exits (code 5) after this many infrastructure errors
INFRA_BACKOFF_S = 60                                             # first backoff; doubles up to 30 min
WORKER_INFRA_EXIT = 5
# CUDA errors other than out-of-memory leave the CUDA context unusable ("sticky"): the worker exits (code 6) after recording
# the attempt and the parent starts a fresh process; also after ERROR_MAX_CONSECUTIVE failed jobs of kind "error" in a row
STICKY_CUDA_PATTERNS = ("cuda error", "device-side assert", "illegal memory access", "cudnn_status_execution_failed",
                        "an illegal instruction", "cublas_status_execution_failed", "unspecified launch failure")
ERROR_MAX_CONSECUTIVE = 2
WORKER_RESPAWN_EXIT = 6
WATCHDOG_MIN_S, WATCHDOG_FACTOR = 3600.0, 20.0                   # a job running > max(1 h, 20 x estimate x speed) is killed
# (6x killed legitimate TRIBE / LAC-log jobs on a shared MI300X, where contention slows them 3-5x; 2026-12-03)
REFCHECK_ROLES = ("R50", "R18", "IABN", "RECAL")
# tests of the prep step (refuse to continue on any failure); equivalence tests: 4090 only, results -> equivalence.json
PREP_TESTS = ["tests/test_units.py", "tests/test_pipeline_*.py", "tests/test_data_streams.py", "tests/test_data_pinning.py",
              "tests/test_runner_*.py", "tests/test_r2_*.py", "tests/test_r2tab_*.py", "tests/test_r2orch_*.py"]
EQUIVALENCE_TESTS = {   # test -> environment it needs ("unitta": the pinned official UniTTA checkout; "research": RESEARCH_DIR)
    "equivalence_official_baselines": "unitta", "test_baselines_aug": "unitta",
    "equivalence_research_code": "research", "equivalence_extra_baselines": "research", "equivalence_roid_rotta": "research"}
CODE_GLOBS = ("lac/*.py", "*.py", "tests/*.py", "cifar/*.py", "cifar/unitta_ext/*.py", "scripts/*.py", "audit/*.py")


# ============================================================================================ small helpers
def now(): return time.strftime("%Y-%m-%d %H:%M:%S")


def wjson(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def rjson(path, default=None):
    try:
        with open(path) as f: return json.load(f)
    except Exception: return default


def sh(cmd, log, env=None, check=True, cwd=HERE, timeout=None):
    """Run a command, append its output to `log`, print the last lines. Returns the exit code (raises on failure if check).
    timeout (s): the command is killed and counts as failed (exit 124), so a hung step cannot block the whole run."""
    print(f"[{now()}] $ {' '.join(map(str, cmd))}  (log: {log})", flush=True)
    os.makedirs(os.path.dirname(log), exist_ok=True); start = os.path.getsize(log) if os.path.exists(log) else 0
    with open(log, "a") as f:
        try: rc = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired: rc = 124; f.write(f"\n[{now()}] TIMEOUT after {timeout} s: killed\n")
    with open(log, errors="replace") as f: f.seek(start); new = f.read()
    print("\n".join([l for l in new.splitlines() if "warn" not in l.lower()][-8:]), flush=True)
    if rc and check: raise SystemExit(f"step failed (exit {rc}): {' '.join(map(str, cmd))}; see {log}")
    return rc


def sh_out(cmd, log, env=None, cwd=HERE, timeout=None):
    """Run a command, append its output to `log`; returns (exit code, output) (exit 124 after a timeout)."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    try:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=timeout)
        rc, out = r.returncode, r.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired as e: rc, out = 124, (e.stdout or b"").decode(errors="replace") + f"\nTIMEOUT after {timeout} s: killed"
    with open(log, "a") as f: f.write(f"[{now()}] $ {' '.join(map(str, cmd))}\n{out}\n[exit {rc}]\n")
    return rc, out


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def code_fingerprint():
    """SHA-1 of every source file of the repository (CRLF normalised): markers of the prep tests / smoke tests carry it, so
    a code change after a restart reruns them."""
    h = hashlib.sha1()
    for g in CODE_GLOBS:
        for p in sorted(glob.glob(os.path.join(HERE, g))):
            h.update(os.path.relpath(p, HERE).replace("\\", "/").encode()); h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def boot_id():
    try: return open("/proc/sys/kernel/random/boot_id").read().strip()
    except Exception: return "na"


def pid_alive(pid):
    if pid <= 0: return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h: return False
        code = ctypes.c_ulong(); ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)); ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259                                         # STILL_ACTIVE
    try: os.kill(pid, 0)
    except ProcessLookupError: return False
    except PermissionError: return True
    return True


@contextlib.contextmanager
def file_lock(path):
    """Inter-process lock (released by the OS if the holder dies)."""
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            while True:
                try: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError: time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        if os.name == "nt":
            import msvcrt
            try: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError: pass
        f.close()


def env_now():
    """(device type, full torch version) of this machine: every run of one results folder must share it (run.summarize)."""
    import torch
    return dict(device_type="cuda" if torch.cuda.is_available() else "cpu", torch=torch.__version__)


def tag(job): return "__".join(map(str, job)).replace(":", "_").replace(",", "_").replace("/", "_").replace("=", "-")


def classify_failure(tb):
    """'oom' (GPU memory: CUDA, cuDNN, cuBLAS allocation), 'infra' (dataset hub, network, disk), else 'error'."""
    t = tb.lower()
    if any(p in t for p in OOM_PATTERNS): return "oom"
    if any(p in t for p in INFRA_PATTERNS): return "infra"
    return "error"


def sticky_cuda(tb):
    """True for a CUDA error that is not out-of-memory (device-side assert, illegal memory access, ...): the CUDA context of
    the process is unusable afterwards, so the worker must exit and be replaced by a fresh process."""
    t = tb.lower(); return classify_failure(tb) != "oom" and any(p in t for p in STICKY_CUDA_PATTERNS)


def family_caps():
    """{family: max jobs of it running at once} from LACTTA_FAMILY_CAP ("tribe=3,rotta=4"; default "tribe=3"; "" = none).
    TRIBE launches ~10^4 tiny GPU kernels per batch; several TRIBE jobs at once slow each other down 3-5x on an MI300X."""
    spec = os.environ.get("LACTTA_FAMILY_CAP", "tribe=3"); out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        f, _, n = part.partition("="); out[f.strip()] = int(n)
    return out


def cap_candidates(pending, live_tags, tag_family, caps):
    """pending minus the jobs of a capped family that already has caps[f] jobs running (live_tags: tags of the running
    jobs; tag_family: tag -> family for every job of the phase), but only while unclaimed jobs of uncapped families are
    waiting, so that the free slots get other work; when only capped jobs are left, nothing is held back."""
    if not caps: return pending
    fam = lambda j: suite.family(j[2])
    if not any(fam(j) not in caps and tag(j) not in live_tags for j in pending): return pending
    running = {f: sum(1 for t in live_tags if tag_family.get(t) == f) for f in caps}
    return [j for j in pending if fam(j) not in caps or running[fam(j)] < caps[fam(j)]]


def watchdog_overdue(claim, job, speed, now_t=None):
    """Seconds a live claim has run beyond its limit max(1 h, 6 x suite.est_hours(job) x speed) (> 0: kill it), else <= 0."""
    now_t = time.time() if now_t is None else now_t
    t0 = claim.get("t0_epoch")
    if t0 is None:
        try: t0 = time.mktime(time.strptime(str(claim.get("t0")), "%Y-%m-%d %H:%M:%S"))
        except ValueError: return 0.0
    return (now_t - float(t0)) - max(WATCHDOG_MIN_S, WATCHDOG_FACTOR * suite.est_hours(job) * speed * 3600)


def shard_of(jobs, k, n, weights=None, group=None):
    """Jobs of shard k (1-based) of n, in the input order; pure and deterministic (the same on every machine, whatever the
    order of `jobs`). Only non-big jobs (suite.is_big False) are split: sorted by (-suite.est_hours, tag), each goes to the
    shard that would finish it first, argmin (load + hours) / weight (equal weights: the smallest load; ties -> the lowest
    index, rotated by a hash of the group name). Big jobs belong to shard 1 only. group(job) -> key: every group is split on its own (fresh
    loads), so the split of one group does not depend on which other groups are present (final-selected: one group per
    family, so a partial and the complete selection give the same split for every selected family)."""
    if n <= 1: return list(jobs)
    w = [float(x) for x in (weights or [1.0] * n)]; own, groups = set(), {}
    live = [i for i in range(n) if w[i] > 0]                         # weight 0: no non-big jobs (e.g. an expensive main GPU)
    for j in sorted({j for j in jobs if not suite.is_big(j)}, key=lambda j: (-suite.est_hours(j), tag(j))):
        groups.setdefault(group(j) if group else "", []).append(j)
    for g in sorted(groups):
        load = [0.0] * n; gi = int(hashlib.sha1(str(g).encode()).hexdigest(), 16) % n   # tie rotation: by name, not position
        for j in groups[g]:
            h = suite.est_hours(j); i = min(live, key=lambda i: ((load[i] + h) / w[i], (i - gi) % n)); load[i] += h
            if i == k - 1: own.add(j)
    return [j for j in jobs if j in own or (k == 1 and suite.is_big(j))]


def shard_group(phase):
    """Group function of shard_of for a phase: final-selected is split per family (its jobs of family f depend only on the
    selection of f), final-fixed as one list."""
    return (lambda j: suite.family(j[2])) if phase == "final-selected" else None


def parse_deadline(s, now_t=None):
    """Epoch seconds of --deadline: local 'HH:MM' (the next such time)."""
    now_t = time.time() if now_t is None else now_t
    hh, mm = map(int, s.strip().split(":")); t = time.localtime(now_t)
    soft = time.mktime(t[:3] + (hh, mm, 0) + t[6:])
    return soft + 86400 if soft < now_t else soft


# ============================================================================================ claims (crash-safe)
class Claims:
    """Job claims of one phase in a folder. Each claim file holds {tag, pid, host, boot, mem, t0}; its mtime is the
    heartbeat. A claim is stale if its process is gone (same host and boot) or its heartbeat is older than stale_s.
    Stale claims are removed only under the lock (try_claim); live(remove=False) only reads. Attempts: one line per event
    ("start", then "oom" / "error" / "infra"; "ctxfail" is logged only);
    attempts counted = starts - infrastructure failures after a start."""
    def __init__(self, d, budget_gb, stale_s=900):
        self.d, self.budget, self.stale_s = d, budget_gb, stale_s; os.makedirs(f"{d}/attempts", exist_ok=True)
        self.host, self.boot = socket.gethostname(), boot_id()

    def _path(self, t): return f"{self.d}/{t}.claim"

    def _stale(self, c, mtime):
        if c is None: return time.time() - mtime > 60          # unreadable / half-written for a minute
        if c.get("host") == self.host and c.get("boot") == self.boot and not pid_alive(int(c.get("pid", -1))): return True
        if c.get("host") == self.host and c.get("boot") != self.boot: return True
        return time.time() - mtime > self.stale_s

    def live(self, remove=True):
        """Live claims. remove=True (call it under the lock, as try_claim does): stale ones are removed and logged."""
        out = []
        for p in glob.glob(f"{self.d}/*.claim"):
            try: mt = os.path.getmtime(p)
            except OSError: continue
            c = rjson(p)
            if self._stale(c, mt):
                if remove:
                    try: os.remove(p)
                    except OSError: pass
                    with open(f"{self.d}/stale.log", "a") as f: f.write(f"{now()} stale claim removed: {os.path.basename(p)} {c}\n")
                continue
            out.append(c)
        return out

    def live_view(self):
        """Live claims without removing anything (outside the lock)."""
        return self.live(remove=False)

    def try_claim(self, t, need_gb, fam=None, cap=None):
        """(True, "") if claimed; else (False, "busy" | "memory" | "cap"). cap: at most `cap` live claims of family `fam`
        (checked under the lock, so workers that pick at the same moment cannot exceed it)."""
        with file_lock(f"{self.d}/LOCK"):
            L = self.live()
            if any(c.get("tag") == t for c in L): return False, "busy"
            if cap is not None and sum(1 for c in L if c.get("fam") == fam) >= cap: return False, "cap"
            used = sum(float(c.get("mem", 0)) for c in L)
            if L and used + need_gb > self.budget: return False, "memory"
            c = dict(tag=t, pid=os.getpid(), host=self.host, boot=self.boot, mem=need_gb, t0=now(), t0_epoch=time.time(), fam=fam)
            fd = os.open(self._path(t), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f: json.dump(c, f)
            return True, ""

    def heartbeat(self, t):
        try: os.utime(self._path(t), None)
        except OSError: pass

    def release(self, t):
        with file_lock(f"{self.d}/LOCK"):
            c = rjson(self._path(t))
            if c and c.get("pid") == os.getpid():
                try: os.remove(self._path(t))
                except OSError: pass

    def attempts(self, t):
        p = f"{self.d}/attempts/{t}.txt"
        if not os.path.exists(p): return []
        return [l.split()[0] for l in open(p).read().splitlines() if l.strip()]

    def add_attempt(self, t, kind):
        with open(f"{self.d}/attempts/{t}.txt", "a") as f: f.write(f"{kind} {now().replace(' ', 'T')} {os.getpid()}\n")

    def n_attempts(self, t):
        a = self.attempts(t); return a.count("start") - a.count("infra")

    def allowed(self, t, max_attempts): return max_attempts

    def given_up(self, t, max_attempts): return self.n_attempts(t) >= self.allowed(t, max_attempts)

    def reset(self, t):
        """Archive the attempts of a job (it gets max_attempts again); returns True if there was something to reset."""
        p = f"{self.d}/attempts/{t}.txt"
        if not os.path.exists(p): return False
        os.replace(p, f"{p}.reset-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"); return True


# ============================================================================================ layout, checkpoints, jobs
class Layout:
    def __init__(self, a):
        self.a = a; self.out = os.path.abspath(a.out)
        for k in ("runs", "runs_iabn", "cache", "ckpt", "logs", "claims", "progress", "inbox", "smoke", "cifar", "analysis", "bench",
                  "figures", "refcheck", "audit"):
            setattr(self, k, f"{self.out}/{k}")
        if a.cache: self.cache = os.path.abspath(a.cache)

    def mk(self):
        for k in ("runs", "runs_iabn", "cache", "ckpt", "logs", "claims", "progress", "inbox"): os.makedirs(getattr(self, k), exist_ok=True)

    def runs_of(self, ck): return f"{self.out}/{suite.CKPTS[ck][2]}"

    # checkpoints ------------------------------------------------------------------------------------------------
    def pins(self): return rjson(f"{self.out}/CKPTS.json", {}) or {}

    def ckpt_path(self, ck):
        P = self.pins()
        if ck in P: return P[ck]["path"]
        if ck == "R50": return os.path.abspath(self.a.ckpt) if self.a.ckpt else None
        if ck == "R18": return os.path.abspath(self.a.ckpt18) if self.a.ckpt18 else f"{self.ckpt}/{suite.CKPT_FILES['R18']}"
        if ck == "IABN": return f"{self.ckpt}/{suite.CKPT_FILES['IABN']}"
        return None

    def hashes(self): return {k: v["sha1_12"] for k, v in self.pins().items()}

    def pin(self, ck, path, **extra):
        import run as RUN
        h = RUN.file_hash(path); want = suite.PINNED.get(ck)
        if want and h != want: raise SystemExit(f"checkpoint {ck} {path}: sha1 {h} != pinned {want} (wrong file)")
        with file_lock(f"{self.out}/CKPTS.lock"):
            P = self.pins(); old = P.get(ck)
            if old and old["sha1_12"] != h:
                raise SystemExit(f"checkpoint {ck}: {path} has sha1 {h}, but this result folder is pinned to {old['sha1_12']} ({old['path']})")
            P[ck] = dict(path=os.path.abspath(path), sha1_12=h, sha1=sha1_file(path), pinned=P.get(ck, {}).get("pinned", now()), **extra)
            wjson(P, f"{self.out}/CKPTS.json")
        return h

    def expected(self, runs_dir):
        """{(arch, source): ckpt hash} for the run.* verification functions of one runs folder."""
        H = self.hashes()
        if os.path.basename(runs_dir) == "runs_iabn": return {("resnet50", "resisc45"): H.get("IABN")} if "IABN" in H else {}
        E = {}
        for ck in ("R50", "R18", "RECAL"):
            if ck in H: E[suite.CKPTS[ck][:2]] = H[ck]
        return E

    def selection_path(self):
        """--selection of this run, or of the driver run recorded in progress/driver.json (finish-only)."""
        p = getattr(self.a, "selection", None) or (rjson(f"{self.progress}/driver.json", {}) or {}).get("selection")
        return os.path.abspath(p) if p else None


def selection_file(L):
    """The selection this machine uses: <out>/runs/selection.json (made and verified here), or on a shard machine the main
    machine's file accepted by Driver.wait_selection, <out>/selection_used.json (its validation runs are not here)."""
    return f"{L.out}/selection_used.json" if L.a.machine == "shard" else f"{L.runs}/selection.json"


def selection(L, required=True, partial=True):
    """Selected spec per family from <out>/runs/selection.json (verified). partial=True: families without a selection are
    absent (their jobs are blocked). Shard machine: <out>/selection_used.json loaded as is (grid, fixed families, R50 pin)."""
    if L.a.machine == "shard": return suite.load_selection_file(selection_file(L), expected_ckpt=L.hashes().get("R50"), partial=partial)["selected"]
    return suite._sel(L.runs, required=required, expected_ckpt=L.hashes().get("R50"), partial=partial)


def selection_or_none(L):
    try: return selection(L)
    except RuntimeError: return None


def phase_jobs(L, phase, S=None, blocked=None, shard=True):
    """Jobs of a phase for this machine (big TRIBE jobs only on the A100, unless --run-big-here; never on a shard machine).
    final-selected: rows of families without a selection in S are skipped (listed in `blocked`). shard=True: final-fixed /
    final-selected restricted to this machine's --shard K/N (shard_of); shard=False: the whole phase (prep pools)."""
    a = L.a
    if phase == "a100":
        J = suite.phase_jobs("validation") + suite.phase_jobs("final-fixed", {})
        if S is None and L.selection_path():                         # the 4090's selection (verified there), loaded as is
            S = suite.load_selection_file(L.selection_path(), partial=True)["selected"]
        if S is None: S = selection_or_none(L)
        if S: J += suite.phase_jobs("final-selected", S, blocked=[])
        J = [j for j in dict.fromkeys(J) if suite.is_big(j)]
    elif phase == "validation-big":                                  # missing big validation runs, here, alone
        J = [j for j in suite.phase_jobs("validation") if suite.is_big(j)]
    else:
        J = suite.phase_jobs(phase, S, blocked=blocked if blocked is not None else []) if phase == "final-selected" else suite.phase_jobs(phase, S)
        if not a.run_big_here or a.machine == "shard": J = [j for j in J if not suite.is_big(j)]
        # suite.phase_jobs keeps final-fixed, final-selected and validation disjoint, so a job is in one phase's split only
        if shard and phase in SHARDED: J = shard_of(J, a.shard[0], a.shard[1], a.shard_weights, shard_group(phase))
    return sorted(J, key=lambda j: -suite.est_hours(j))                # longest first (packing)


def phase_conf(a, phase):
    c = dict(concurrency=a.concurrency, alone=False, max_attempts=a.max_attempts); c.update(PHASE_CONF.get(phase, {}))
    return c


class Done:
    """Cached check of finished runs (run.is_finished: identity, code, checkpoint, log hash, exact batch plan)."""
    def __init__(self, L):
        import run as RUN
        self.RUN, self.L, self.H, self.ok, self.pb = RUN, L, L.hashes(), set(), {}

    def planbook(self, runs):
        if runs not in self.pb: self.pb[runs] = self.RUN.PlanBook([f"{runs}/_poolmeta", self.L.cache])
        return self.pb[runs]

    def base(self, job):
        ck, s, spec, sd = job; arch, src, _ = suite.CKPTS[ck]
        return self.RUN.run_base(self.L.runs_of(ck), s, spec, sd, arch, src)

    def __call__(self, job):
        if job in self.ok: return True
        ck, s, spec, sd = job; arch, src, _ = suite.CKPTS[ck]
        if ck not in self.H: return False
        b = self.base(job)
        if not os.path.exists(b + ".json"): return False
        man = self.RUN.make_manifest(s, spec, sd, arch, src, self.H[ck])
        if self.RUN.is_finished(b, man, self.planbook(self.L.runs_of(ck)), self.RUN.dataset_of(src)): self.ok.add(job); return True
        return False


def mem_need(L, job, claims, phase=None):
    """GPU memory to reserve for a job: alone (the whole budget) for an out-of-memory retry, for every last attempt of a
    retried job and in alone-phases; else the estimate (suite.mem_gb, raised by the measured smoke peaks)."""
    t = tag(job); conf = phase_conf(L.a, phase)
    n = claims.n_attempts(t)
    if conf["alone"] or "oom" in claims.attempts(t) or (n >= 1 and n >= claims.allowed(t, conf["max_attempts"]) - 1):
        return claims.budget
    est = suite.mem_gb(job)
    meas = rjson(f"{L.progress}/mem.json", {}) or {}
    from lac.streams import STREAMS
    m = meas.get(suite.family(job[2]), {}).get("64" if STREAMS[job[1]].batch_size > 16 else "16")
    if m: est = max(est, 1.5 * float(m) + 1.0)
    return min(est, claims.budget)


def stop_requested(L):
    if os.path.exists(f"{L.out}/STOP"): return "STOP file"
    d = rjson(f"{L.progress}/deadline.json", {}) or {}
    if d.get("soft") and time.time() > float(d["soft"]): return "deadline"
    return ""


def pending_jobs(jobs, done, claims, max_attempts):
    return [j for j in jobs if not done(j) and not claims.given_up(tag(j), max_attempts)]


# ============================================================================================ worker process
def worker(L, phase, wid):
    import gc
    import torch
    import run as RUN
    S = selection(L) if phase == "final-selected" else None
    jobs = phase_jobs(L, phase, S); done = Done(L); conf = phase_conf(L.a, phase)
    caps = family_caps(); tag_family = {tag(j): suite.family(j[2]) for j in jobs}
    claims = Claims(f"{L.claims}/{phase}", L.a.mem_gb, 60 * L.a.stale_min); ctxs = {}; cur = [None]; H = L.hashes()
    infra = [0]; errors = 0; respawn = ""

    def beat():
        while True:
            if cur[0]: claims.heartbeat(cur[0])
            time.sleep(30)
    threading.Thread(target=beat, daemon=True).start()

    def ctx(ck):
        if ck not in ctxs:
            arch, src, _ = suite.CKPTS[ck]
            path = L.ckpt_path("R50") if ck == "RECAL" else L.ckpt_path(ck)
            c = RUN.Context(L.cache, path, 2, arch=arch, source=src)
            if c.ckpt_hash != H.get(ck): raise RuntimeError(f"{ck}: context checkpoint {c.ckpt_hash} != pinned {H.get(ck)}")
            ctxs[ck] = c
        return ctxs[ck]

    def infra_failure(what, tb):
        infra[0] += 1; wait = min(1800, INFRA_BACKOFF_S * 2 ** (infra[0] - 1))
        print(f"[worker {wid} {now()}] INFRASTRUCTURE error ({what}, {infra[0]} in a row; not counted as an attempt), "
              f"retry in {wait / 60:.1f} min:\n{tb}", flush=True)
        with open(f"{L.progress}/infra.log", "a") as f: f.write(f"{now()} {phase} worker {wid} {what}: {tb.strip().splitlines()[-1]}\n")
        if infra[0] >= INFRA_MAX_CONSECUTIVE:
            print(f"[worker {wid}] {infra[0]} infrastructure errors in a row: exit {WORKER_INFRA_EXIT}", flush=True); sys.exit(WORKER_INFRA_EXIT)
        return wait

    print(f"[worker {wid} {phase}] {len(jobs)} jobs in the phase", flush=True)
    while True:
        why = stop_requested(L)
        if why: print(f"[worker {wid}] {why}: no new job", flush=True); break
        pending = pending_jobs(jobs, done, claims, conf["max_attempts"])
        if not pending: break
        # a job that must run alone and is not running yet drains the GPU: no other job starts before it
        live = {c.get("tag") for c in claims.live_view()}
        pending = cap_candidates(pending, live, tag_family, caps)       # e.g. at most 3 TRIBE jobs at once (family_caps)
        alone = [j for j in pending if tag(j) not in live and mem_need(L, j, claims, phase) >= claims.budget]
        cands = alone[:1] if alone else pending
        started, busy, backoff = False, 0, 0
        for j in cands:
            f = suite.family(j[2]); capped = caps and f in caps and any(suite.family(k[2]) not in caps and tag(k) not in live for k in pending)
            t = tag(j); ok, reason = claims.try_claim(t, mem_need(L, j, claims, phase), fam=f, cap=caps[f] if capped else None)
            if not ok: busy += reason == "busy"; continue
            try:
                if done(j): continue
                try: c = ctx(j[0])                                     # infrastructure: not counted against the job
                except Exception:
                    claims.add_attempt(t, "ctxfail"); backoff = infra_failure(f"Context {j[0]}", traceback.format_exc()); break
                started = True; cur[0] = t; t0 = time.time()
                claims.add_attempt(t, "start")                         # counted even if the job kills this process
                print(f"[worker {wid} {now()}] start {j} (attempt {claims.n_attempts(t)} of {claims.allowed(t, conf['max_attempts'])})", flush=True)
                try:
                    RUN.run_one(c, j[1], j[2], j[3], L.runs_of(j[0]))
                except Exception:
                    tb = traceback.format_exc(); kind = classify_failure(tb)
                    claims.add_attempt(t, kind)
                    print(f"[worker {wid}] FAILED ({kind}) {j}:\n{tb}", flush=True)
                    RUN.record_failure(L.runs_of(j[0]), done.base(j), f"{phase} attempt {claims.n_attempts(t)} ({kind}): " + tb.strip().splitlines()[-1])
                    if kind == "infra": backoff = infra_failure(f"job {j}", tb)
                    else: infra[0] = 0
                    errors = errors + 1 if kind == "error" else 0
                    if sticky_cuda(tb): respawn = "CUDA error (not out-of-memory): the CUDA context of this process is unusable"
                    elif errors >= ERROR_MAX_CONSECUTIVE: respawn = f"{errors} failed jobs in a row"
                else:
                    infra[0] = 0; errors = 0
                    print(f"[worker {wid} {now()}] done {j} in {(time.time() - t0) / 60:.1f} min", flush=True)
            finally:
                cur[0] = None; claims.release(t); gc.collect()
                if torch.cuda.is_available() and not respawn: torch.cuda.empty_cache()
            if respawn:                                               # the attempt is recorded; the parent starts a fresh process
                print(f"[worker {wid} {now()}] {respawn}: exit {WORKER_RESPAWN_EXIT}", flush=True); sys.exit(WORKER_RESPAWN_EXIT)
            break                                                     # rescan from the top (priority order)
        if backoff: time.sleep(backoff); continue
        if not started:
            if busy == len(cands): break                              # everything left is running in other workers
            time.sleep(15)                                            # waiting for GPU memory
    print(f"[worker {wid} {phase}] exit", flush=True)


AUDITS = [("grad_audit", ["tent", "eata", "sar"], True), ("bbn_audit", [], True), ("caster_controls", ["caster"], False)]


def audit_supported():
    """True if every audit script defines --spec and --out (read from the source: a script without argparse would run on
    --help)."""
    for name, _, _ in AUDITS:
        try: src = open(os.path.join(HERE, "audit", f"{name}.py"), encoding="utf-8").read()
        except OSError: return False
        if '"--spec"' not in src or '"--out"' not in src: return False
    return True


# ============================================================================================ host checks, KIT fingerprints
def gpu_probe(gpu):
    """Free / total memory of the GPU, probed in a child process (the driver never holds a CUDA context)."""
    code = ("import json, torch\nif not torch.cuda.is_available(): print(json.dumps(None))\nelse:\n"
            "    f, t = torch.cuda.mem_get_info(); print(json.dumps(dict(free_gb=f / 2**30, total_gb=t / 2**30, "
            "name=torch.cuda.get_device_name(0), count=torch.cuda.device_count())))")
    try: r = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=HERE, timeout=600)
    except subprocess.TimeoutExpired: raise SystemExit("GPU probe hung for 10 min (driver / GPU problem)")
    try: return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: raise SystemExit(f"GPU probe failed: {r.stdout[-500:]} {r.stderr[-1500:]}")


def gpu_budget(machine, probe, user_concurrency=None, user_mem=None, big_here=False):
    """(concurrency, budget GB, notes) for this GPU: 4090 refused with < 23 GB free; A100 40 vs 80 GB detected. The main
    machine (4090) or a shard on a >= 40-GB card (A100 40/80 GB, L40S 48 GB): budget free - 2 GB, concurrency
    min(5, max(2, CPUs // 3)); with big_here (--run-big-here) the budget must admit a big job (suite.MEM_BIG_GB)."""
    notes = []
    if probe is None: raise SystemExit("torch.cuda.is_available() is False: this driver needs the GPU (check the driver / torch build)")
    free, total = float(probe["free_gb"]), float(probe["total_gb"])
    if machine in ("4090", "shard") and total >= BIG_CARD_GB:
        if free < MIN_FREE_GB_4090: raise SystemExit(f"only {free:.1f} GB free on the GPU (total {total:.1f} GB): another process holds GPU memory")
        conc, mem = min(5, max(2, cpu_count() // 3)), free - GPU_RESERVE_GB
        notes.append(f"GPU {probe.get('name')} with {total:.1f} GB: bigger than a 4090, budget free - {GPU_RESERVE_GB:.0f} GB")
        if big_here and machine == "4090" and min(user_mem or mem, mem) < suite.MEM_BIG_GB:
            raise SystemExit(f"--run-big-here: budget {min(user_mem or mem, mem):.1f} GB < {suite.MEM_BIG_GB} GB needed by a big TRIBE job")
    elif machine in ("4090", "shard"):
        if "4090" not in str(probe.get("name", "")): notes.append(f"GPU is {probe.get('name')} (expected an RTX 4090)")
        if free < MIN_FREE_GB_4090:
            raise SystemExit(f"only {free:.1f} GB free on the GPU (total {total:.1f} GB; need >= {MIN_FREE_GB_4090}): "
                             "another process holds GPU memory, or this is not a 24-GB card; refusing to start")
        conc, mem = MACHINE["4090"]["concurrency"], MACHINE["4090"]["mem_gb"]
    else:
        if total >= 70: conc, mem = MACHINE["a100"]["concurrency"], MACHINE["a100"]["mem_gb"]; notes.append(f"A100 80 GB ({total:.1f} GB)")
        elif total >= 38: conc, mem = A100_40GB["concurrency"], A100_40GB["mem_gb"]; notes.append(f"A100 40 GB ({total:.1f} GB): one job at a time")
        else: raise SystemExit(f"--machine a100 on a GPU with {total:.1f} GB: the big TRIBE jobs need more than 24 GB")
        if free < suite.MEM_BIG_GB: raise SystemExit(f"only {free:.1f} GB free on the A100: another process holds GPU memory")
    conc = user_concurrency or conc
    budget = min(user_mem or mem, free - GPU_RESERVE_GB)
    notes.append(f"GPU {probe.get('name')}: {free:.1f} of {total:.1f} GB free -> budget {budget:.1f} GB, concurrency {conc}")
    return conc, round(budget, 2), notes


def host_ram_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal:"): return int(l.split()[1]) / 2 ** 20
    except Exception: pass
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except Exception: return None


def git_info():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, timeout=120).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, capture_output=True, text=True, timeout=300).stdout.strip()
        return dict(commit=c or None, dirty=bool(d))
    except Exception: return dict(commit=None, dirty=None)


def code_hashes():
    import run as RUN
    fam = {}
    for name in sorted(RUN._FAMILY):
        try: fam[name] = RUN.code_hash(name)
        except Exception as e: fam[name] = f"error: {type(e).__name__}"
    return dict(family=fam, cstats=RUN.cstats_code_hash(), caster=RUN.caster_code_hash(), runner_version=RUN.RUNNER_VERSION)


def compare_kit(K, mine):
    """(errors, warnings) of the A100 machine against the kit of the 4090 (compared before anything runs)."""
    err, warn = [], []
    if K.get("env") != mine["env"]: err.append(f"torch build {mine['env']} != kit {K.get('env')} (install the identical build: setup_rent.sh)")
    kc, mc = K.get("code") or {}, mine["code"]
    if not kc: err.append("the kit has no code hashes (made by an older run_all.py): make a new kit on the 4090")
    else:
        for k in ("cstats", "caster", "runner_version"):
            if kc.get(k) != mc.get(k): err.append(f"{k} code hash {mc.get(k)} != kit {kc.get(k)}")
        dif = sorted(f for f in set(kc.get("family", {})) | set(mc.get("family", {})) if kc.get("family", {}).get(f) != mc.get("family", {}).get(f))
        if dif: err.append(f"family code hashes differ for {dif} (other code on the two machines)")
    kg, mg = K.get("git") or {}, mine["git"]
    if kg.get("commit") != mg.get("commit"):
        (warn if os.environ.get("LACTTA_KIT_ALLOW_COMMIT_MISMATCH") == "1" else err).append(f"git commit {mg.get('commit')} != kit {kg.get('commit')}")
    if kg.get("dirty") or mg.get("dirty"): warn.append(f"uncommitted changes (kit dirty={kg.get('dirty')}, here dirty={mg.get('dirty')})")
    return err, warn


# ============================================================================================ import / zips (module level)
def fetch_inbox(L):
    """Run LACTTA_FETCH_CMD (if set) in <out>/inbox (zips from the A100; on a shard machine the main machine's selection.json)."""
    cmd = os.environ.get("LACTTA_FETCH_CMD"); os.makedirs(L.inbox, exist_ok=True)
    if cmd:
        try: subprocess.run(cmd, shell=True, cwd=L.inbox, timeout=3600)
        except Exception as e: print(f"LACTTA_FETCH_CMD failed: {e}", flush=True)


def import_inbox(L):
    """Run LACTTA_FETCH_CMD in <out>/inbox, then import every new zip in it (verified run by run)."""
    fetch_inbox(L)
    seen = rjson(f"{L.progress}/imported.json", {}) or {}; n = 0
    for z in sorted(glob.glob(f"{L.inbox}/*.zip")):
        h = sha1_file(z)
        if h in seen: continue
        try: k = import_runs(L, z)
        except Exception as e: print(f"import of {z} failed: {e}", flush=True); continue
        seen[h] = dict(file=os.path.basename(z), imported=k, at=now()); wjson(seen, f"{L.progress}/imported.json"); n += k
    return n


def import_runs(L, path):
    """Copy the planned big jobs of an A100 result zip (or folder) into <out>/runs after verifying each run against this
    machine's pinned checkpoint, code and exact batch plan. Returns the number of runs imported."""
    import run as RUN
    src = path
    if zipfile.is_zipfile(path):
        src = tempfile.mkdtemp(prefix="import_"); zipfile.ZipFile(path).extractall(src)
    S = selection_or_none(L)
    allowed = set(phase_jobs(L, "a100", S)) if S else {j for j in suite.phase_jobs("validation") + suite.phase_jobs("final-fixed", {}) if suite.is_big(j)}
    done = Done(L); n = 0; H = L.hashes(); stage = f"{L.runs}/_import_staging"; os.makedirs(stage, exist_ok=True)
    for pm in glob.glob(f"{src}/**/runs/_poolmeta/*.npz", recursive=True):
        os.makedirs(f"{L.runs}/_poolmeta", exist_ok=True); q = f"{L.runs}/_poolmeta/{os.path.basename(pm)}"
        if not os.path.exists(q): shutil.copy(pm, q)
        elif RUN.read_poolmeta(pm)[2] != RUN.read_poolmeta(q)[2]: raise RuntimeError(f"pool metadata {os.path.basename(pm)} differs: other image pools")
    log = open(f"{L.progress}/imports.log", "a")
    for j in glob.glob(f"{src}/**/runs/*.json", recursive=True):
        man = rjson(j)
        if not isinstance(man, dict) or "stream" not in man or man.get("arch", "resnet50") != "resnet50" or man.get("source", "resisc45") != "resisc45": continue
        job = ("R50", man["stream"], man["method"], int(man["seed"]))
        if job not in allowed or done(job): continue
        b = f"{stage}/{os.path.basename(j)[:-5]}"
        shutil.copy(j[:-5] + ".csv", b + ".csv"); shutil.copy(j, b + ".json")
        st, why = RUN.validate_run(b, RUN.make_manifest(job[1], job[2], job[3], "resnet50", "resisc45", H["R50"]), done.planbook(L.runs))
        if st in RUN.FINISHED:
            dst = done.base(job); os.replace(b + ".csv", dst + ".csv"); os.replace(b + ".json", dst + ".json"); n += 1
            log.write(f"{now()} imported {job} from {os.path.basename(path)} ({st})\n")
        else:
            log.write(f"{now()} REJECTED {job} from {os.path.basename(path)}: {st} {why}\n")
            for e in (".csv", ".json"):
                if os.path.exists(b + e): os.remove(b + e)
    log.close(); print(f"imported {n} runs from {path}", flush=True)
    return n


def ckpt_files(L):
    """Checkpoints built on this machine (IABN source, BN-recalibrated checkpoint + provenance) and the pins."""
    F = [f"{L.ckpt}/{suite.CKPT_FILES['IABN']}"] + sorted(glob.glob(f"{L.ckpt}/source_resnet50_recal_from_*.pt"))
    F += [p + ".json" for p in F if os.path.exists(p + ".json")] + [f"{L.out}/CKPTS.json"]
    return [p for p in dict.fromkeys(F) if os.path.isfile(p)]


def pack_ckpts(L, machine):
    """<out>/ckpts_<machine>.zip (stored, relative paths); rebuilt only when a file changed. Returns its path or None."""
    F = ckpt_files(L); z = f"{L.out}/ckpts_{machine}.zip"
    if not F: return None
    sig = [[os.path.relpath(p, L.out), os.path.getsize(p), int(os.path.getmtime(p))] for p in F]
    if os.path.exists(z) and rjson(z + ".json") == sig: return z
    tmp = f"{z}.{os.getpid()}.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as f:
        for p in F: f.write(p, os.path.relpath(p, L.out))
    os.replace(tmp, z); wjson(sig, z + ".json")
    return z


def status_table(L, machine):
    """Status of every planned run of this machine (ok / nonfinite / missing / invalid / failed)."""
    import pandas as pd
    import run as RUN
    S = selection_or_none(L); blocked = []
    if machine == "a100" and L.selection_path():
        S = suite.load_selection_file(L.selection_path(), partial=True)["selected"]
    sel_note = "selection.json" if S else "no selection (final-selected jobs not listed)"
    rows = []
    phases = ["a100"] if machine == "a100" else ["validation", "final-fixed"] + (["final-selected"] if S else []) + ([] if L.a.run_big_here else ["a100"])
    # --run-big-here: the big jobs are listed in their own phases already (an "a100" block would count them twice)
    if machine == "shard": phases = ["final-fixed"] + (["final-selected"] if S else [])     # its shard only (phase_jobs)
    for ph in phases:
        if ph == "a100":
            J = [j for j in dict.fromkeys(suite.phase_jobs("validation") + suite.phase_jobs("final-fixed", {}) +
                                          (suite.phase_jobs("final-selected", S, blocked=blocked) if S else [])) if suite.is_big(j)]
        else: J = phase_jobs(L, ph, S, blocked=blocked)
        for runs in sorted({L.runs_of(j[0]) for j in J}):
            sub = [j for j in J if L.runs_of(j[0]) == runs]
            T = RUN.job_status(runs, [suite.CKPTS[j[0]][:2] + j[1:] for j in sub], RUN.PlanBook([f"{runs}/_poolmeta", L.cache]), L.expected(runs))
            T.insert(0, "ck", [j[0] for j in sub]); T.insert(0, "phase", ph); rows.append(T)
    T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if blocked: sel_note += f"; BLOCKED (no selection): {sorted({f for f, _ in blocked})}"
    return T, sel_note, sorted({f for f, _ in blocked})


def planned_phases(L, machine):
    return (rjson(f"{L.progress}/driver.json", {}) or {}).get("phases") or PHASES[machine]


def finish(L, machine, code=0, notes=()):
    """Import (4090), summaries, status, tables (strict when nothing is pending), results zip and checkpoint zip (relative
    paths), DONE marker. Every step is guarded: DONE is always written. Returns 3 if planned jobs are pending or a planned
    phase is not done, 4 if the selection is incomplete (unless a worse code is given)."""
    import pandas as pd
    notes = list(notes); log = f"{L.logs}/finish.log"; os.makedirs(L.logs, exist_ok=True)
    def guard(name, fn):
        try: return fn()
        except BaseException as e: notes.append(f"{name} failed: {type(e).__name__}: {str(e)[:300]}"); print(f"finish: {name} failed:\n{traceback.format_exc()}", flush=True)
    if machine == "4090": guard("import of the A100 results", lambda: import_inbox(L))
    def summary(runs):
        import run as RUN
        if glob.glob(f"{runs}/*.json"):
            RUN.summarize(runs, RUN.PlanBook([f"{runs}/_poolmeta", L.cache]), L.expected(runs), expected_env=rjson(f"{L.out}/ENV.json") or env_now())
    for runs in (L.runs, L.runs_iabn): guard(f"summary of {os.path.basename(runs)}", lambda r=runs: summary(r))
    guard("mechanism summary", lambda: suite.mech_summary(L.runs))
    if machine == "4090" and os.path.isdir(L.cifar) and glob.glob(f"{L.cifar}/*.json"):
        c = suite.CIFAR
        guard("cifar summary", lambda: sh([PY, "cifar/run_cifar.py", "--out", L.cifar, "--summary", "--scen"] + c["scen"] + ["--methods"] + c["methods"]
                                          + ["--seeds"] + [str(s) for s in c["seeds"]], log, check=False, timeout=3600))
    if machine == "4090" and not os.path.exists(f"{L.out}/sweep_label_stats.json") and glob.glob(f"{L.runs}/_poolmeta/*.npz"):
        guard("sweep label statistics", lambda: sh([PY, "scripts/sweep_label_stats.py", "--runs", L.runs, "--out", f"{L.out}/sweep_label_stats.json"], log, check=False, timeout=7200))
    phases = planned_phases(L, machine); P = rjson(f"{L.out}/PROGRESS.json", {}) or {}
    not_done = [ph for ph in phases if (P.get(ph) or {}).get("state") != "done"]
    st = {}
    def status():
        T, note, blocked = status_table(L, machine); T.to_csv(f"{L.out}/STATUS.csv", index=False); st["blocked"] = blocked
        g = T.groupby(["phase", "status"]).size().unstack(fill_value=0) if len(T) else pd.DataFrame()
        st["pending"] = int((~T.status.isin(["ok", "nonfinite"])).sum()) if len(T) else 0
        txt = [f"# Status ({machine}, {now()})", "", f"Jobs: {note}.", "", g.to_markdown() if len(g) else "(no jobs)", "",
               f"Phases not done: {not_done or 'none'}", ""]
        bad = T[~T.status.isin(["ok", "nonfinite", "missing"])] if len(T) else T
        if len(bad): txt += ["## Failed / invalid", "", bad.head(200).to_markdown(index=False), ""]
        txt += ["## Phases", "", "```", json.dumps(P, indent=1, default=str), "```", "", "## Notes", ""] + [f"* {n}" for n in notes]
        open(f"{L.out}/STATUS.md", "w").write("\n".join(txt) + "\n")
    guard("status", status)
    job_phase_planned = any(ph in JOB_PHASES for ph in phases)
    pending = st.get("pending") if job_phase_planned else 0
    sel_complete = machine != "4090" or "selection" not in phases or (not st.get("blocked") and _selection_complete(L))
    if machine == "4090" and os.path.exists(f"{L.runs}/summary.csv"):
        d = f"{L.out}/paper_{time.strftime('%Y%m%d_%H%M%S')}"
        strict = "pending" in st and pending == 0 and not not_done and sel_complete
        if strict:
            rc = guard("paper tables (strict)", lambda: sh([PY, "paper_tools/make_tables.py", L.out, d], log, check=False, timeout=7200))
            if rc:
                notes.append(f"strict table build failed (exit {rc}): see {log}; tables rebuilt with --allow-incomplete"); code = code or 3
                guard("paper tables", lambda: sh([PY, "paper_tools/make_tables.py", L.out, d + "_incomplete", "--allow-incomplete"], log, check=False, timeout=7200))
        else:
            guard("paper tables", lambda: sh([PY, "paper_tools/make_tables.py", L.out, d, "--allow-incomplete"], log, check=False, timeout=7200))
    k, n = L.a.shard; name = machine + (f"_{k}of{n}" if n > 1 else "")   # results_4090.zip; sharded: results_<machine>_<k>of<n>.zip
    z = f"{L.out}/results_{name}.zip"
    def pack():
        skip_dirs = {"cache", "ckpt", "inbox", "claims", "_import_staging", "smoke_cache"}
        tmp = f"{z}.{os.getpid()}.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as f:
            for root, dirs, files in os.walk(L.out):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                for fn in files:
                    p = os.path.join(root, fn)
                    if fn.endswith((".pt", ".zip", ".tmp")) or ".tmp" in fn or fn in ("HEARTBEAT", "DONE"): continue
                    f.write(p, os.path.relpath(p, L.out))
        os.replace(tmp, z)
    guard("zip", pack)
    cz = guard("checkpoint zip", lambda: pack_ckpts(L, name))
    if not_done: notes.append(f"phases not done: {not_done}")
    if code == 0 and (pending or not_done): code = 3
    if code in (0, 3) and machine == "4090" and "selection" in phases and not sel_complete:
        code = 4; notes.append(f"selection incomplete: blocked families {st.get('blocked') or _selection_pending(L)}")
    S_used = rjson(selection_file(L)) or {}                         # the selection this machine's final-selected jobs used
    if code in (0, 3) and machine == "shard" and "final-selected" in phases and (not S_used or st.get("blocked")):
        code = 4; notes.append(f"final-selected: no selection file or blocked families {st.get('blocked')}")
    D = dict(machine=machine, run_id=(rjson(f"{L.progress}/driver.json", {}) or {}).get("run_id"), finished=now(), finished_epoch=time.time(),
             exit_code=code, zip=z if os.path.exists(z) else None, zip_sha1=sha1_file(z) if os.path.exists(z) else None,
             ckpt_zip=cz if cz and os.path.exists(cz) else None, ckpt_zip_sha1=sha1_file(cz) if cz and os.path.exists(cz) else None,
             pending_jobs=pending, phases_not_done=not_done, notes=notes, shard=f"{k}/{n}", shard_weights=L.a.shard_weights,
             selection_file=os.path.basename(selection_file(L)) if S_used else None,
             selection_digest=suite.selection_digest(S_used["selected"]) if S_used.get("selected") else None)
    wjson(D, f"{L.out}/DONE")
    print(f"[{now()}] DONE (exit code {code}): {z}" + (f" + {cz}" if cz else ""), flush=True)
    return code


def _selection_record(L): return rjson(f"{L.runs}/selection.json")


def _selection_complete(L):
    S = _selection_record(L); return bool(S) and S.get("complete", set(S.get("selected", {})) == set(suite.TUNE))


def _selection_pending(L):
    S = _selection_record(L); return (S or {}).get("pending_families", sorted(suite.TUNE) if not S else [])


# ============================================================================================ equivalence record
_NUM = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"


def parse_max_diffs(text):
    """{method: max_abs_diff} from the output of an equivalence test: every line with 'max |...| = x' (first value under
    the text before the first ':', further values of the same line as '<name> [<quantity>]') or '<name> max diff: x'."""
    out = {}
    for line in text.splitlines():
        s = line.strip()
        ms = re.findall(r"max \|([^|]*)\|[^=|]*?=\s*" + _NUM, s)
        if ms:
            name = re.sub(r"^[A-Z] ", "", s.split(":")[0]).strip()
            for i, (kind, v) in enumerate(ms):
                out[name if i == 0 else f"{name} [{kind.strip()}]"] = float(v)
            continue
        m = re.match(r"^(?:[A-Z] )?(.*?)\s*max diff:\s*" + _NUM, s)
        if m: out[m.group(1).strip()] = float(m.group(2))
    return out


# ============================================================================================ driver
class Driver:
    def __init__(self, a):
        self.a, self.L = a, Layout(a); self.notes = []; self.t0 = time.time()
        self.run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"

    # progress -----------------------------------------------------------------------------------------------------
    def mark(self, phase, state, **kw):
        os.makedirs(self.L.progress, exist_ok=True)
        p = f"{self.L.progress}/{phase}.json"; d = rjson(p, {}) or {}
        d.update(phase=phase, state=state, updated=now(), **kw); d.setdefault("started", now()); wjson(d, p)
        with file_lock(f"{self.L.out}/PROGRESS.lock"):
            P = rjson(f"{self.L.out}/PROGRESS.json", {}) or {}
            P[phase] = dict(state=state, updated=now(), **{k: v for k, v in kw.items() if k not in ("jobs", "not_done")})
            P["_machine"] = self.a.machine; wjson(P, f"{self.L.out}/PROGRESS.json")

    def state(self, phase): return (rjson(f"{self.L.progress}/{phase}.json", {}) or {}).get("state")

    def write_heartbeat(self):
        pg = os.getpgid(0) if hasattr(os, "getpgid") else os.getpid()
        tmp = f"{self.L.out}/HEARTBEAT.{os.getpid()}.tmp"
        open(tmp, "w").write(f"{now()} pid {os.getpid()} pgid {pg} run {self.run_id}\n"); os.replace(tmp, f"{self.L.out}/HEARTBEAT")

    def heartbeat(self):
        self.write_heartbeat()
        def loop():
            while True:
                time.sleep(60)
                try: self.write_heartbeat()
                except OSError: pass
        threading.Thread(target=loop, daemon=True).start()

    def clear_stop(self):
        L = self.L
        if os.path.exists(f"{L.out}/STOP"):
            os.replace(f"{L.out}/STOP", f"{L.out}/STOP.previous")
            msg = f"an existing {L.out}/STOP (from an earlier run) was moved to STOP.previous: this run starts new jobs"
            print("\n" + "!" * 100 + f"\n!!! {msg}\n" + "!" * 100 + "\n", flush=True); self.notes.append(msg)

    def set_deadline(self):
        a, soft, p = self.a, None, f"{self.L.progress}/deadline.json"
        if os.path.exists(p): os.remove(p)                             # never inherit an earlier run's deadline
        if a.deadline: soft = parse_deadline(a.deadline)
        if a.budget_hours: soft = min(soft or 1e18, self.t0 + 3600 * a.budget_hours)
        if soft:
            wjson(dict(soft=soft, hard=soft + 60 * a.grace_min, soft_local=time.ctime(soft), set=now(), run_id=self.run_id), p)
            print(f"[{now()}] deadline: no new job after {time.ctime(soft)}; running jobs stopped {a.grace_min:.0f} min later", flush=True)

    def hard_deadline_passed(self):
        d = rjson(f"{self.L.progress}/deadline.json", {}) or {}
        return bool(d.get("hard")) and time.time() > float(d["hard"])

    def reset_given_up(self):
        """Driver restart: given-up jobs of every job phase get their attempts back (--no-retry-failed keeps them)."""
        if not self.a.retry_failed: return 0
        n = 0
        for d in glob.glob(f"{self.L.claims}/*/"):
            ph = os.path.basename(os.path.dirname(d)); C = Claims(d.rstrip("/\\"), self.a.mem_gb, 60 * self.a.stale_min)
            for p in glob.glob(f"{d}attempts/*.txt"):
                t = os.path.basename(p)[:-4]
                if C.given_up(t, phase_conf(self.a, ph)["max_attempts"]) and C.reset(t): n += 1
        if n: print(f"[{now()}] restart: {n} given-up jobs get their attempts back (--no-retry-failed to keep them given up)", flush=True); self.notes.append(f"{n} given-up jobs reset at restart")
        return n

    def start(self, phases):
        L, a = self.L, self.a
        self.clear_stop(); self.set_deadline()
        if os.path.exists(f"{L.out}/DONE"): os.replace(f"{L.out}/DONE", f"{L.out}/DONE.previous")
        pg = os.getpgid(0) if hasattr(os, "getpgid") else None
        if pg is not None and pg != os.getpid():
            print(f"[{now()}] note: the driver is not a process-group leader (pgid {pg}); start it with setsid so that "
                  "self_terminate.sh can stop it and all its children by process group", flush=True)
        wjson(dict(run_id=self.run_id, pid=os.getpid(), pgid=pg, started=now(), machine=a.machine, phases=phases, argv=sys.argv,
                   selection=os.path.abspath(a.selection) if a.selection else None, host=socket.gethostname(),
                   shard=list(a.shard), shard_weights=a.shard_weights), f"{L.progress}/driver.json")
        self.heartbeat(); self.reset_given_up()
        G = rjson(f"{L.progress}/gpu.json")                               # budget measured at the last prep
        if G and "prep" not in phases: self.apply_gpu(G)

    def apply_gpu(self, G):
        self.a.concurrency, self.a.mem_gb = int(G["concurrency"]), float(G["budget_gb"])

    # job phases ---------------------------------------------------------------------------------------------------
    def run_jobs(self, phase):
        L, a = self.L, self.a; conf = phase_conf(a, phase); blocked = []
        S = selection(L) if phase == "final-selected" else None
        jobs = phase_jobs(L, phase, S, blocked=blocked); done = Done(L)
        cdir = f"{L.claims}/{phase}"; os.makedirs(cdir, exist_ok=True)
        claims = Claims(cdir, a.mem_gb, 60 * a.stale_min); maxa = conf["max_attempts"]
        def counts():
            fin = [j for j in jobs if done(j)]; fs = set(fin)
            failed = [j for j in jobs if j not in fs and claims.given_up(tag(j), maxa)]
            return fin, failed
        def left_h(fin):
            return sum(suite.est_hours(j) for j in jobs if j not in set(fin))
        fin, failed = counts()
        if a.machine == "a100": est = f"{left_h(fin):.1f} A100-h left"
        else: est = f"~{left_h(fin) * MACHINE[a.machine]['speed']:.1f} GPU-h left on this machine (estimate)"
        print(f"[{now()}] phase {phase}: {len(jobs)} jobs, {len(fin)} finished, {len(failed)} given up, {est}"
              + (f"; blocked templates (no selection): {blocked}" if blocked else ""), flush=True)
        extra = dict(blocked=sorted({f for f, _ in blocked})) if blocked else {}
        if len(fin) + len(failed) == len(jobs):
            st = "done" if not failed and not blocked else "incomplete"
            self.mark(phase, st, total=len(jobs), finished=len(fin), failed=len(failed), **extra); return st == "done"
        self.mark(phase, "running", total=len(jobs), finished=len(fin), **extra)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUDA_VISIBLE_DEVICES=a.gpu,
                   HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")       # datasets prefetched (setup_rent.sh); prep keeps the network
        th = str(max(1, cpu_count() // conf["concurrency"])); env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th)
        def spawn(w):
            cmd = [PY, os.path.abspath(__file__), "--_worker", str(w), "--_phase", phase] + self.passthrough()
            p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=open(f"{L.logs}/{phase}_w{w}.log", "a"), stderr=subprocess.STDOUT)
            p.t_spawn = time.time(); return p
        procs, killed, quick, infra_exits, next_w, halt = {}, False, 0, 0, 0, ""
        by_tag, wd_killed, respawns, fin_n = {tag(j): j for j in jobs}, set(), 0, len(fin)
        while True:
            for w, p in list(procs.items()):                          # reap
                if p.poll() is None: continue
                del procs[w]
                if p.returncode == WORKER_INFRA_EXIT: infra_exits += 1
                if p.returncode == WORKER_RESPAWN_EXIT:               # after a recorded attempt (bounded): not a crash at start;
                    n_fin = len(counts()[0])                          # halt only if no job finishes between such exits
                    respawns = 1 if n_fin > fin_n else respawns + 1; fin_n = n_fin
                    print(f"[{now()}] worker {w} of {phase} exited after a CUDA error / failed jobs: a fresh worker takes over", flush=True)
                elif p.returncode != 0:
                    quick = quick + 1 if time.time() - p.t_spawn < 120 else 0
                    print(f"[{now()}] worker {w} of {phase} exited with {p.returncode}", flush=True)
                else: quick = 0
            live = claims.live_view()
            for c in live:                                            # watchdog: a job far beyond its estimate is killed
                j, p = by_tag.get(c.get("tag")), next((p for p in procs.values() if p.pid == c.get("pid")), None)
                if j is None or p is None or c.get("host") != socket.gethostname() or p.pid in wd_killed: continue
                over = watchdog_overdue(c, j, MACHINE[a.machine]["speed"])
                if over > 0:
                    p.kill(); wd_killed.add(p.pid); claims.add_attempt(c["tag"], "watchdog")   # the "start" already counts
                    msg = f"{now()} {phase}: watchdog killed worker pid {p.pid} running {j} since {c.get('t0')} ({over / 60:.0f} min over its limit)"
                    with open(f"{L.progress}/watchdog.log", "a") as f: f.write(msg + "\n")
                    print(f"[{now()}] {msg}", flush=True); self.notes.append(msg)
            if self.hard_deadline_passed() and not killed:
                print(f"[{now()}] hard deadline: stopping the workers of {phase}", flush=True); killed = True
                for p in procs.values(): p.terminate()
            if quick >= 5 and not halt: halt = "workers crash at start (5 in a row)"
            if infra_exits >= 3 and not halt: halt = "workers exited after repeated infrastructure errors (3 times)"
            if respawns >= 10 and not halt: halt = "workers exited after CUDA errors / failed jobs 10 times with no job finished in between (GPU broken?)"
            if halt and not getattr(self, "_halt_noted", None) == (phase, halt):
                print(f"[{now()}] phase {phase}: no new workers: {halt}", flush=True); self.notes.append(f"{phase}: {halt}"); self._halt_noted = (phase, halt)
            if not (killed or halt or stop_requested(L)):              # respawn based on the pending jobs
                pend = pending_jobs(jobs, done, claims, maxa); live_tags = {c.get("tag") for c in live}
                unclaimed = [j for j in pend if tag(j) not in live_tags]
                target = min(conf["concurrency"], len(pend))
                while unclaimed and len(procs) < target:
                    procs[next_w] = spawn(next_w); next_w += 1
            if not procs: break
            fin, failed = counts()
            kw = dict(total=len(jobs), finished=len(fin), failed=len(failed), running=len(claims.live_view()), **extra)
            if a.machine == "a100": kw["a100_h_left"] = round(left_h(fin), 2)
            self.mark(phase, "running", **kw)
            time.sleep(30)
        fin, failed = counts(); left = len(jobs) - len(fin)
        st = "done" if left == 0 and not blocked else "incomplete"
        self.mark(phase, st, total=len(jobs), finished=len(fin), failed=len(failed), not_done=[list(j) for j in jobs if not done(j)][:200],
                  **({"halted": halt} if halt else {}), **extra)
        print(f"[{now()}] phase {phase} {st}: {len(fin)}/{len(jobs)} finished, {len(failed)} given up after {maxa} attempts"
              + (f"; blocked families {extra['blocked']}" if blocked else ""), flush=True)
        return st == "done"

    def passthrough(self):
        a = self.a; P = ["--machine", a.machine, "--out", self.L.out, "--cache", self.L.cache, "--mem-gb", str(a.mem_gb),
                         "--concurrency", str(a.concurrency), "--stale-min", str(a.stale_min), "--max-attempts", str(a.max_attempts), "--gpu", a.gpu]
        if a.ckpt: P += ["--ckpt", os.path.abspath(a.ckpt)]
        if a.ckpt18: P += ["--ckpt18", os.path.abspath(a.ckpt18)]
        if a.run_big_here: P += ["--run-big-here"]
        if a.selection: P += ["--selection", os.path.abspath(a.selection)]
        if a.shard[1] > 1: P += ["--shard", f"{a.shard[0]}/{a.shard[1]}", "--shard-weights", ",".join(map(str, a.shard_weights))]
        return P

    # prep ---------------------------------------------------------------------------------------------------------
    def host_checks(self):
        L, a = self.L, self.a
        ram = host_ram_gb()
        if ram is not None:
            if ram < a.min_ram_gb: raise SystemExit(f"host RAM {ram:.0f} GB < {a.min_ram_gb} GB: the workers keep image pools in RAM")
            if ram < 64: self.notes.append(f"host RAM {ram:.0f} GB (< 64 GB: tight with {a.concurrency} workers)"); print(f"WARNING: host RAM {ram:.0f} GB < 64 GB", flush=True)
        free = shutil.disk_usage(L.out).free / 2 ** 30
        if free < a.min_disk_gb: raise SystemExit(f"free disk at {L.out}: {free:.0f} GB < {a.min_disk_gb} GB")
        G = gpu_probe(a.gpu)
        conc, budget, notes = gpu_budget(a.machine, G, a.concurrency_user, a.mem_gb_user, a.run_big_here)
        for n in notes: print(f"[{now()}] {n}", flush=True)
        self.notes += [n for n in notes if "expected" in n]
        rec = dict(probe=G, concurrency=conc, budget_gb=budget, ram_gb=ram, disk_free_gb=round(free, 1), at=now())
        wjson(rec, f"{L.progress}/gpu.json"); self.apply_gpu(rec)

    def run_tests(self):
        """Prep tests (refuse to continue on any failure); on the 4090 also the equivalence tests -> equivalence.json."""
        L, a = self.L, self.a; fp = code_fingerprint(); marker = f"{L.progress}/prep_tests.json"
        if (rjson(marker) or {}).get("code") == fp: return
        tests = []
        for g in PREP_TESTS: tests += sorted(glob.glob(os.path.join(HERE, g)))
        failed = []; env = dict(os.environ, CUDA_VISIBLE_DEVICES="")    # CPU tests: no GPU (no mixed devices)
        for t in dict.fromkeys(tests):
            if sh([PY, t], f"{L.logs}/tests.log", env=env, check=False, timeout=3600): failed.append(os.path.relpath(t, HERE))
        if failed: raise SystemExit(f"prep tests failed: {failed} (see {L.logs}/tests.log); nothing else runs")
        if a.machine == "4090": self.tests_record()
        wjson(dict(code=fp, at=now(), tests=[os.path.relpath(t, HERE) for t in tests]), marker)

    def tests_record(self):
        """Equivalence tests with their environment; max |differences| -> <out>/equivalence.json, format
        {test_name: {method: max_abs_diff}} (README: REPRODUCE.md). Any failing test stops the prep."""
        L, a = self.L, self.a; unitta = os.path.join(HERE, "external", "UniTTA"); res = {}; failed, skipped = [], []
        rdir = a.research_dir or os.environ.get("RESEARCH_DIR")
        have = dict(unitta=os.path.isdir(os.path.join(unitta, "core")), research=bool(rdir) and os.path.exists(os.path.join(rdir or "", "rsltta.py")))
        env = dict(os.environ, UNITTA_DIR=unitta, PYTHONUNBUFFERED="1", TMP=tempfile.gettempdir(), CUDA_VISIBLE_DEVICES="")  # on the CPU
        if rdir: env["RESEARCH_DIR"] = os.path.abspath(rdir)
        for name, need in EQUIVALENCE_TESTS.items():
            if not have[need]:
                if need == "research" and a.no_research_equivalence: skipped.append(name); continue
                raise SystemExit(f"equivalence test {name} needs {'the UniTTA checkout (cifar/install_unitta.py)' if need == 'unitta' else 'the research code: --research-dir DIR (with rsltta.py) or RESEARCH_DIR'}"
                                 + ("" if need == "unitta" else "; --no-research-equivalence skips these tests (recorded as not run)"))
            rc, out = sh_out([PY, f"tests/{name}.py"], f"{L.logs}/equivalence_{name}.log", env=env, timeout=4 * 3600)
            res[name] = parse_max_diffs(out)
            print(f"[{now()}] equivalence {name}: exit {rc}, {len(res[name])} values, max {max(res[name].values(), default=float('nan')):.2e}", flush=True)
            if rc: failed.append(name)
        wjson(res, f"{L.out}/equivalence.json")
        if skipped: self.notes.append(f"equivalence tests not run (no research code): {skipped}")
        if failed: raise SystemExit(f"equivalence tests failed: {failed} (logs: {L.logs}/equivalence_*.log)")

    def cifar_prep(self):
        """UniTTA install (the 4090 needs it for NOTE / IABN and the equivalence tests too), CIFAR check and smoke. A CIFAR
        failure marks the cifar phase failed; it never stops the RS campaign."""
        L, a = self.L, self.a
        ext = f"{HERE}/external/UniTTA/core/adapter/lac_adapters.py"
        try:
            if not os.path.exists(ext) or sha1_file(ext) != sha1_file(f"{HERE}/cifar/unitta_ext/lac_adapters.py"):
                sh([PY, "cifar/install_unitta.py"], f"{L.logs}/install_unitta.log")
        except BaseException as e:
            self.cifar_failed(f"UniTTA install failed: {e}"); return
        if not a.cifar_data or "cifar" in a.skip: return
        if os.path.exists(f"{L.cifar}/SMOKE.done"): return
        try:
            sh(self.cifar_cmd(["--check"]), f"{L.logs}/cifar.log"); sh(self.cifar_cmd(["--smoke"]), f"{L.logs}/cifar.log")
            os.makedirs(L.cifar, exist_ok=True); open(f"{L.cifar}/SMOKE.done", "w").write(now())
            if os.path.exists(f"{L.progress}/cifar_prep.json"): os.remove(f"{L.progress}/cifar_prep.json")
        except BaseException as e:
            self.cifar_failed(f"CIFAR check / smoke failed: {e}")

    def cifar_failed(self, why):
        msg = f"CIFAR phase disabled: {why}"; print(f"[{now()}] WARNING {msg}", flush=True); self.notes.append(msg)
        wjson(dict(failed=True, why=str(why)[:500], at=now()), f"{self.L.progress}/cifar_prep.json"); self.mark("cifar", "failed", why=str(why)[:300])

    def prep(self):
        L, a = self.L, self.a; log = f"{L.logs}/prep.log"
        assert a.ckpt and os.path.exists(a.ckpt), "--ckpt: the paper ResNet-50 checkpoint (source_resnet50_hf_224.pt)"
        # 1. the kit (A100, shard) is compared before anything runs; then the class moments it carries must match this code
        if a.machine in ("a100", "shard"):
            self.read_kit(); L.pin("R50", a.ckpt)
            import run as RUN
            if not os.path.exists(f"{L.cache}/cstats_{L.hashes()['R50']}_{RUN.cstats_code_hash()}_pc100.pt"):
                raise SystemExit("the class moments of the kit do not match the current code (cstats code hash): make a new kit on the 4090")
        else:
            E = rjson(f"{L.out}/ENV.json")
            if E and E != env_now(): raise SystemExit(f"this results folder was started with {E}, this machine has {env_now()}")
            wjson(env_now(), f"{L.out}/ENV.json")
        # 2. host: GPU memory budget, RAM, disk
        self.host_checks()
        try: subprocess.run(f'"{PY}" -m pip freeze > "{L.out}/ENV_FREEZE.txt"', shell=True, cwd=HERE, timeout=600)
        except subprocess.TimeoutExpired: self.notes.append("pip freeze timed out (ENV_FREEZE.txt incomplete)")
        # 3. UniTTA / CIFAR (failures only disable the cifar phase), tests (refuse on failure)
        if a.machine == "4090": self.cifar_prep()
        if a.machine == "shard" and not os.path.exists(f"{HERE}/external/UniTTA/core/adapter/lac_adapters.py"):   # NOTE needs it
            sh([PY, "cifar/install_unitta.py"], f"{L.logs}/install_unitta.log", timeout=1800)
        self.run_tests()
        # 4. checkpoints, pools / statistics per checkpoint
        L.pin("R50", a.ckpt); cks = ["R50"]
        if a.machine == "4090":
            p18 = L.ckpt_path("R18")
            if not os.path.exists(p18): raise SystemExit(f"ResNet-18 checkpoint not found at {p18} (pass --ckpt18); it must NOT be retrained")
            L.pin("R18", p18); cks += ["R18", "IABN", "RECAL"]
        J = []
        for ph in {"4090": ["validation", "final-fixed", "final-selected"], "a100": ["a100"], "shard": ["final-fixed", "final-selected"]}[a.machine]:
            S = suite.assumed_selection() if ph == "final-selected" else None   # pools do not depend on the selection
            # the main machine prepares the pools / statistics of every machine (the kit carries them); a shard: its final-fixed
            # jobs and every non-big final-selected job (its split depends on the selection, which comes later)
            J += phase_jobs(L, ph, S, shard=a.machine == "shard") if ph != "final-selected" else \
                [j for j in suite.phase_jobs(ph, S) if a.machine != "shard" or not suite.is_big(j)]
        import run as RUN
        if a.machine == "shard":                                      # R18 / IABN / RECAL pinned by read_kit; statistics from the kit
            cks = [ck for ck in suite.CKPTS if any(j[0] == ck for j in J)]; H = L.hashes()
            for ck in cks:
                need = [f"cstats_{H[ck]}_{RUN.cstats_code_hash()}_pc100.pt"]
                if any(j[0] == ck and suite.family(j[2]) == "caster" for j in J): need.append(f"caster_{H[ck]}_{RUN.caster_code_hash()}.pt")
                miss = [p for p in need if not os.path.exists(f"{L.cache}/{p}")]
                if miss: raise SystemExit(f"{ck}: {miss} not in the kit (or made by other code): make a new kit on the main machine")
        for ck in cks:
            if ck == "IABN": self.prep_iabn(log)                     # shard: the kit's file (pinned), never trained here
            if ck == "RECAL": self.prep_recal(log)                   # shard: the kit's file, installed (never built here)
            streams = {}
            for j in J:
                if j[0] == ck: streams.setdefault(RUN.pool_key(RUN.STREAMS[j[1]]), j[1])
            if ck in ("R50", "R18"): streams.setdefault("test", "S1")      # analysis / smoke / bench use the test pool
            marker = f"{L.progress}/prep_{ck}.done"; want = dict(streams=sorted(streams.values()), hash=L.hashes().get(ck))
            if rjson(marker) == want: continue
            arch, src, sub = suite.CKPTS[ck]
            cmd = [PY, "suite.py", "--prep", "--arch", arch, "--source", src, "--cache", L.cache, "--out", L.runs_of(ck), "--workers", "6",
                   "--ckpt", L.ckpt_path("R50") if ck == "RECAL" else L.ckpt_path(ck), "--prep_streams"] + sorted(streams.values())
            if any(j[0] == ck and suite.family(j[2]) == "caster" for j in J): cmd.append("--caster")
            sh(cmd, log, timeout=8 * 3600); wjson(want, marker)
        # 5. reference checks (clean accuracy, BN agreement) of every checkpoint of this machine
        if a.machine == "4090":
            for ck in REFCHECK_ROLES: self.refcheck(ck)
            self.write_kit()
        # 7. GPU smoke tests (every method family; measured peaks feed the memory budget)
        fp = code_fingerprint()
        if (rjson(f"{L.smoke}/SMOKE.done") or {}).get("code") != fp:
            fams = sorted({suite.family(j[2]) for j in J})            # 4090: --all adds every family of smoke.REQUIRED_FAMILIES
            sh([PY, "smoke.py", "--ckpt", L.ckpt_path("R50"), "--cache", L.cache, "--out", L.smoke, "--methods"] + fams
               + {"a100": ["--streams", "S3"], "shard": []}.get(a.machine, ["--all"]), f"{L.logs}/smoke.log",   # shard: its families
               env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu), timeout=4 * 3600)
            wjson(dict(code=fp, at=now(), families=fams), f"{L.smoke}/SMOKE.done")
        meas = {}
        for r in rjson(f"{L.smoke}/SMOKE.json", []) or []:
            if r.get("ok") and r.get("peak_gb") is not None:
                bs = "16" if r["stream"] == "X4" else "64"; f = suite.family(r["method"])
                meas.setdefault(f, {})[bs] = max(meas.get(f, {}).get(bs, 0), float(r["peak_gb"]))
        wjson(meas, f"{L.progress}/mem.json")
        return True

    def refcheck(self, ck):
        """run.py --refcheck --role CK --ckpt <checkpoint> --out <out> (writes <out>/refcheck/*.json)."""
        L = self.L; path = L.ckpt_path(ck) if ck != "RECAL" else (L.pins().get("RECAL") or {}).get("path")
        if not path or not os.path.exists(path): raise SystemExit(f"refcheck {ck}: checkpoint not found ({path})")
        marker = f"{L.progress}/refcheck_{ck}.done"; want = dict(hash=L.hashes().get(ck), code=code_fingerprint())
        if rjson(marker) == want: return
        h = subprocess.run([PY, "run.py", "--help"], cwd=HERE, capture_output=True, text=True, timeout=600).stdout
        if "--refcheck" not in h or "--role" not in h: raise SystemExit("run.py has no --refcheck / --role: the reference checks cannot run")
        sh([PY, "run.py", "--refcheck", "--role", ck, "--ckpt", path, "--out", L.out, "--cache", L.cache, "--workers", "6"],
           f"{L.logs}/refcheck.log", env=dict(os.environ, CUDA_VISIBLE_DEVICES=self.a.gpu, UNITTA_DIR=os.path.join(HERE, "external", "UniTTA")), timeout=4 * 3600)
        wjson(want, marker)

    def write_kit(self):
        """<out>/a100_kit.zip (read by the A100 and the shard machines): what they must not compute themselves (class
        moments and CASTER statistics of every pinned checkpoint, R50 / R18 / IABN / RECAL, computed ONCE here; pool metadata
        of every runs folder; the IABN and RECAL checkpoints + provenance; the pins of CKPTS.json) and what they must match:
        the torch build, the code hash of every method family, the class-moment / CASTER code hashes, the git commit
        (KIT.json; compared by read_kit before anything runs there)."""
        L = self.L; H = L.hashes(); z = f"{L.out}/a100_kit.zip"
        files = [p for h in H.values() for p in glob.glob(f"{L.cache}/cstats_{h}_*.pt") + glob.glob(f"{L.cache}/caster_{h}_*.pt")]
        if not glob.glob(f"{L.cache}/cstats_{H['R50']}_*.pt"): raise SystemExit("no class moments of the R50 checkpoint in the cache after prep")
        K = dict(env=env_now(), ckpts=L.pins(), code=code_hashes(), git=git_info(), made=now())
        tmp = f"{z}.{os.getpid()}.tmp"
        with zipfile.ZipFile(tmp, "w") as f:
            for p in dict.fromkeys(files): f.write(p, "cache/" + os.path.basename(p))
            for sub in sorted({suite.CKPTS[ck][2] for ck in suite.CKPTS}):
                for p in glob.glob(f"{L.out}/{sub}/_poolmeta/*.npz"): f.write(p, f"{sub}/_poolmeta/" + os.path.basename(p))
            for p in ckpt_files(L):                                   # IABN, RECAL (+ .json provenance); CKPTS.json is in KIT.json
                if os.path.basename(p) != "CKPTS.json": f.write(p, "ckpt/" + os.path.basename(p))
            f.writestr("KIT.json", json.dumps(K, indent=1))
        os.replace(tmp, z); print(f"kit: {z} (copy it to the A100 / shard machines: run_all.py --machine a100|shard --kit a100_kit.zip)", flush=True)

    def read_kit(self):
        """Compare this machine with the kit (torch build, family / class-moment / CASTER code hashes, git commit) BEFORE
        anything runs; then unpack the class moments, CASTER statistics and pool metadata (shard: also the IABN / RECAL
        checkpoints, and R18 (--ckpt18), IABN, RECAL are pinned after checking them against the kit's SHA-1)."""
        L, a = self.L, self.a
        if not a.kit: raise SystemExit(f"--machine {a.machine} needs --kit <a100_kit.zip from the main machine's prep> (class moments are computed once, there)")
        dirs = dict(cache=L.cache, runs=L.runs, runs_iabn=L.runs_iabn, ckpt=L.ckpt)
        with zipfile.ZipFile(a.kit) as f:
            K = json.loads(f.read("KIT.json"))
            mine = dict(env=env_now(), code=code_hashes(), git=git_info())
            err, warn = compare_kit(K, mine)
            for w in warn: print(f"[{now()}] KIT WARNING: {w}", flush=True); self.notes.append(f"kit: {w}")
            if err: raise SystemExit("this machine does not match the kit of the main machine (nothing was run):\n  " + "\n  ".join(err))
            for n in f.namelist():
                top, _, rest = n.partition("/")
                if n == "KIT.json" or top not in dirs or not rest or (top == "ckpt" and a.machine != "shard"): continue
                dst = os.path.join(dirs[top], rest)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst): open(dst, "wb").write(f.read(n))
        if L.pin("R50", a.ckpt) != K["ckpts"]["R50"]["sha1_12"]: raise SystemExit("--ckpt differs from the checkpoint of the kit")
        if a.machine == "shard":                                      # the other checkpoints: exactly the main machine's pins
            miss = [ck for ck in ("R18", "IABN", "RECAL") if ck not in K["ckpts"]]
            if miss: raise SystemExit(f"the kit has no pins of {miss} (made by an older run_all.py): make a new kit on the main machine")
            for ck in ("R18", "IABN", "RECAL"):
                k = K["ckpts"][ck]; p = L.ckpt_path("R18") if ck == "R18" else f"{L.ckpt}/{os.path.basename(k['path'])}"
                if not os.path.exists(p): raise SystemExit(f"{ck} checkpoint not found at {p}" + (" (pass --ckpt18)" if ck == "R18" else " (not in the kit)"))
                if sha1_file(p) != k["sha1"]: raise SystemExit(f"{ck} checkpoint {p} differs from the kit's pin {k['sha1_12']}")
                L.pin(ck, p, **{x: v for x, v in k.items() if x not in ("path", "sha1_12", "sha1", "pinned")})
        wjson(K["env"], f"{L.out}/ENV.json")
        return K

    def prep_iabn(self, log):
        L = self.L; p = L.ckpt_path("IABN")
        if not os.path.exists(p):
            sh([PY, "train_iabn.py", "--out", p], f"{L.logs}/train_iabn.log", timeout=12 * 3600)
        L.pin("IABN", p, recipe="train_iabn.py")

    def prep_recal(self, log):
        """The BN-recalibrated checkpoint is built ONCE (scripts/build_recal.py), named by its parent's hash and pinned; the
        copy that run.Context reads (<cache>/source_resnet50_recal_224.pt + provenance record) is restored from it."""
        L = self.L; parent = L.hashes()["R50"]
        p = f"{L.ckpt}/source_resnet50_recal_from_{parent}.pt"
        if not os.path.exists(p):
            sh([PY, "scripts/build_recal.py", "--ckpt", L.ckpt_path("R50"), "--cache", L.cache, "--out", p], log, timeout=4 * 3600)
        L.pin("RECAL", p, parent=parent)
        sh([PY, "scripts/build_recal.py", "--install", p, "--ckpt", L.ckpt_path("R50"), "--cache", L.cache], log, timeout=3600)

    # selection ----------------------------------------------------------------------------------------------------
    def run_select(self):
        """suite.py --select --partial; returns 'complete' | 'partial' | 'none'."""
        L = self.L
        exp = json.dumps({f"{k[0]}|{k[1]}": v for k, v in L.expected(L.runs).items()})
        rc = sh([PY, "suite.py", "--select", "--partial", "--out", L.runs, "--cache", L.cache, "--expected", exp, "--expected-env",
                 json.dumps(env_now())], f"{L.logs}/select.log", check=False, timeout=4 * 3600)
        return {0: "complete", 3: "partial"}.get(rc, "none")

    def select(self):
        """Selection per family (suite.select --partial). While the A100's big validation runs are missing (up to
        --wait-import-hours), the selected jobs of the families that can be selected already run; then the missing big
        validation runs are tried here, alone. Returns True when every family is selected."""
        L, a = self.L, self.a; t_end = time.time() + 3600 * a.wait_import_hours; big_here = False
        while True:
            import_inbox(L)
            state = self.run_select(); S = _selection_record(L) or {}
            if state == "complete": self.mark("selection", "done", selected=S.get("selected")); return True
            done = Done(L)
            big_missing = [j for j in suite.phase_jobs("validation") if suite.is_big(j) and not done(j)] if not a.run_big_here else []
            if state == "partial":
                self.mark("selection", "partial", selected=S.get("selected"), pending_families=S.get("pending_families"))
                if not stop_requested(L): self.guarded("final-selected (selected families, while the selection is incomplete)", lambda: self.run_jobs("final-selected"))
            if big_missing and time.time() < t_end and not stop_requested(L):
                self.mark("selection", "waiting", waiting_for=[list(j) for j in big_missing], pending_families=S.get("pending_families"))
                print(f"[{now()}] selection waits for the A100 validation runs {big_missing} (put results_a100.zip into {L.inbox}); "
                      f"until {time.ctime(t_end)}", flush=True)
                time.sleep(300); continue
            if big_missing and not big_here and not stop_requested(L):
                big_here = True
                msg = (f"the A100 validation runs {big_missing} are still missing after {a.wait_import_hours} h: running them here, "
                       "ALONE on the GPU (risk of out-of-memory on 24 GB; V3 / V5 failed so before)")
                print(f"[{now()}] WARNING {msg}", flush=True); self.notes.append(msg)
                self.guarded("validation-big", lambda: self.run_jobs("validation-big")); continue
            pend = S.get("pending_families") or sorted(suite.TUNE)
            self.mark("selection", "partial" if state == "partial" else "refused", pending_families=pend, missing=(S.get("missing") or [])[:100],
                      missing_big=[list(j) for j in big_missing])
            self.notes.append(f"selection incomplete: families {pend} blocked")
            return False

    def guarded(self, name, fn):
        try: return fn()
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt): raise
            print(f"[{now()}] {name} failed:\n{traceback.format_exc()}", flush=True); self.notes.append(f"{name} failed: {type(e).__name__}: {str(e)[:300]}")
            return False

    # other phases -------------------------------------------------------------------------------------------------
    def cifar_cmd(self, extra, per_gpu=None):
        a, L, c = self.a, self.L, suite.CIFAR; data = os.path.abspath(a.cifar_data or "data")
        return [PY, "cifar/run_cifar.py", "--data", data, "--out", L.cifar, "--ckpt", os.path.join(data, "robustbench_ckpt"), "--gpus", a.gpu,
                "--per-gpu", str(per_gpu or a.concurrency), "--scen"] + c["scen"] + ["--methods"] + c["methods"] + \
               ["--seeds"] + [str(s) for s in c["seeds"]] + extra

    def cifar(self):
        if not self.a.cifar_data: self.notes.append("CIFAR-100-C skipped (no --cifar-data)"); self.mark("cifar", "skipped"); return False
        F = rjson(f"{self.L.progress}/cifar_prep.json")
        if F and F.get("failed"): self.mark("cifar", "failed", why=F.get("why")); return False
        rc = sh(self.cifar_cmd([]), f"{self.L.logs}/cifar.log", check=False, timeout=48 * 3600)
        self.mark("cifar", "done" if rc == 0 else "incomplete", exit=rc); return rc == 0

    def analysis(self):
        L, a = self.L, self.a; todo = []
        for ck in ("R50", "R18"):
            for sd in suite.SEEDS:
                arch = suite.CKPTS[ck][0]; d = f"{L.analysis}/{arch}_seed{sd}"
                if not os.path.exists(f"{d}/DONE"): todo.append((ck, arch, sd, d))
        procs = []
        def reap_hung():                                              # an analysis process running > 6 h is killed (hang)
            for p, _ in procs:
                if p.poll() is None and time.time() - p.t0 > 6 * 3600: p.kill(); self.notes.append(f"analysis pid {p.pid} killed after 6 h")
        for ck, arch, sd, d in todo:
            while len([p for p in procs if p[0].poll() is None]) >= a.concurrency: reap_hung(); time.sleep(20)
            if stop_requested(L): break
            os.makedirs(d, exist_ok=True)
            cmd = [PY, "analysis.py", "--arch", arch, "--ckpt", L.ckpt_path(ck), "--cache", L.cache, "--out", d, "--seed", str(sd)]
            print(f"[{now()}] $ {' '.join(cmd)}", flush=True)
            procs.append((subprocess.Popen(cmd, cwd=HERE, stdout=open(f"{L.logs}/analysis_{arch}_{sd}.log", "a"), stderr=subprocess.STDOUT,
                                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)), d)); procs[-1][0].t0 = time.time()
        while any(p.poll() is None for p, _ in procs): reap_hung(); time.sleep(20)
        for p, d in procs:
            if p.wait() == 0: open(f"{d}/DONE", "w").write(now())
        ok = all(os.path.exists(f"{L.analysis}/{suite.CKPTS[ck][0]}_seed{sd}/DONE") for ck in ("R50", "R18") for sd in suite.SEEDS)
        self.mark("analysis", "done" if ok else "incomplete"); return ok

    def cpu(self):
        L = self.L; ok = True
        if sh([PY, "scripts/sweep_label_stats.py", "--runs", L.runs, "--out", f"{L.out}/sweep_label_stats.json"], f"{L.logs}/cpu.log", check=False, timeout=4 * 3600): ok = False
        os.makedirs(L.figures, exist_ok=True)
        if sh([PY, "scripts/render_corruptions.py", "--cache", L.cache, "--out", f"{L.figures}/fig_corruptions.png"], f"{L.logs}/cpu.log", check=False, timeout=3600): ok = False
        self.mark("cpu", "done" if ok else "incomplete"); return ok

    def audit(self):
        """audit/grad_audit.py (TENT / EATA / SAR), audit/bbn_audit.py (Balanced BN), audit/caster_controls.py (CASTER) with the
        selected specs: --out <out>/audit --spec <canonical spec>... The phase is planned only if every script accepts --spec
        and --out (audit_supported)."""
        L, a = self.L, self.a; os.makedirs(L.audit, exist_ok=True)
        try: S = selection(L)
        except RuntimeError as e: self.mark("audit", "refused", why=str(e)[:300]); return False
        ok = True; env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
        for name, fams, gpu in AUDITS:
            if any(f not in S for f in fams):
                ok = False; self.notes.append(f"audit {name}: blocked (no selection for {[f for f in fams if f not in S]})"); continue
            specs = [S[f] for f in fams] or ["source", "bn", "bbn_v5"]      # bbn_audit: its comparison rows
            marker = f"{L.progress}/audit_{name}.done"; want = dict(specs=specs, code=code_fingerprint())
            if rjson(marker) == want: continue
            cmd = [PY, f"audit/{name}.py", "--out", L.audit, "--spec"] + specs
            if gpu: cmd += ["--cache", L.cache, "--ckpt", L.ckpt_path("R50")]
            if sh(cmd, f"{L.logs}/audit.log", env=env, check=False, timeout=6 * 3600): ok = False; self.notes.append(f"audit {name} failed (see logs/audit.log)")
            else: wjson(want, marker)
        self.mark("audit", "done" if ok else "incomplete"); return ok

    def bench(self):
        L = self.L
        if not _selection_complete(L): self.mark("bench", "refused", why="selection incomplete"); return False
        sel = suite.selection_digest(_selection_record(L)["selected"])   # a new selection invalidates the cost table (not the bytes)
        if (rjson(f"{L.bench}/DONE") or {}).get("selection_digest") == sel: self.mark("bench", "done"); return True
        rc = sh([PY, "bench.py", "--ckpt", L.ckpt_path("R50"), "--cache", L.cache, "--out", L.bench, "--runs", L.runs],
                f"{L.logs}/bench.log", env=dict(os.environ, CUDA_VISIBLE_DEVICES=self.a.gpu), check=False, timeout=8 * 3600)
        if rc == 0: wjson(dict(at=now(), selection_digest=sel), f"{L.bench}/DONE")
        self.mark("bench", "done" if rc == 0 else "incomplete", exit=rc); return rc == 0

    def wait_selection(self):
        """Shard machine: the main machine's selection, from --selection PATH or a file dropped into <out>/inbox/selection.json
        (LACTTA_FETCH_CMD may fetch it there), else the one accepted at an earlier start (<out>/selection_used.json). Loaded
        as is (grid, fixed families, R50 pin; its validation runs are on the main machine), copied to selection_used.json
        (never into runs/: nothing here treats it as verified); the workers read that copy. Polls every SELECTION_POLL_S up
        to --wait-selection-hours (STOP / deadline end the wait). Returns the selection record or None."""
        L, a = self.L, self.a; dst = selection_file(L); t_end = time.time() + 3600 * a.wait_selection_hours; bad = {}
        while True:
            fetch_inbox(L)
            for p in [x for x in (a.selection, f"{L.inbox}/selection.json", dst) if x and os.path.isfile(x)]:
                try: S = suite.load_selection_file(p, expected_ckpt=L.hashes().get("R50"), partial=True)
                except (RuntimeError, ValueError) as e:
                    if bad.get(p) != str(e): bad[p] = str(e); print(f"[{now()}] selection file {p} REJECTED: {e}", flush=True); self.notes.append(f"selection {p} rejected: {str(e)[:200]}")
                    continue
                if os.path.abspath(p) != os.path.abspath(dst):
                    old = rjson(dst)
                    if old and suite.selection_digest(old.get("selected", {})) != suite.selection_digest(S["selected"]):
                        self.notes.append(f"selection replaced by {p} (digest {suite.selection_digest(S['selected'])[:12]})")
                    shutil.copy(p, f"{dst}.{os.getpid()}.tmp"); os.replace(f"{dst}.{os.getpid()}.tmp", dst)
                print(f"[{now()}] selection from {p}: digest {suite.selection_digest(S['selected'])[:12]}"
                      + ("" if S.get("complete", True) else f" (PARTIAL: pending {S.get('pending_families')})"), flush=True)
                return S
            why = stop_requested(L)
            if why or time.time() >= t_end:
                print(f"[{now()}] no selection file ({why or f'waited {a.wait_selection_hours} h'}): final-selected not run", flush=True); return None
            self.mark("final-selected", "waiting", waiting_for=f"{L.inbox}/selection.json", until=time.ctime(t_end))
            print(f"[{now()}] waiting for the main machine's selection.json in {L.inbox} (until {time.ctime(t_end)})", flush=True)
            time.sleep(min(SELECTION_POLL_S, max(1.0, t_end - time.time())))

    def final_selected(self):
        if self.a.machine == "shard":
            if not self.wait_selection(): self.mark("final-selected", "refused", why="no selection file"); return False
            return self.run_jobs("final-selected")
        import_inbox(self.L)
        if not os.path.exists(f"{self.L.runs}/selection.json"):
            print("final-selected REFUSED: no valid selection", flush=True); self.mark("final-selected", "refused"); return False
        return self.run_jobs("final-selected")

    # main sequence ------------------------------------------------------------------------------------------------
    def run(self):
        a, L = self.a, self.L; L.mk()
        self.phases = phases = [p for p in PHASES[a.machine] if (not a.only or p in a.only) and p not in a.skip]
        if a.run_big_here and "selection" in phases and "validation" in phases:   # nothing to wait for (no A100 import):
            phases.remove("selection"); phases.insert(phases.index("validation") + 1, "selection")   # select right after
            # validation, so the shard machines get selection.json as early as possible
        if "audit" in phases and not audit_supported():
            phases.remove("audit"); self.notes.append("audit phase not planned: audit/*.py do not accept --spec / --out yet")
            print(f"[{now()}] audit phase skipped: the audit scripts do not accept --spec / --out yet", flush=True)
        self.start(phases)
        code, sel_ok = 0, None
        for ph in phases:
            why = stop_requested(L)
            if why: self.notes.append(f"stopped before {ph}: {why}"); code = code or 3; break
            print(f"\n[{now()}] ===== {ph} =====", flush=True); self.mark(ph, "running")
            if ph == "prep":                                          # prep failures are fatal (fail closed)
                ok = self.prep(); self.mark("prep", "done"); continue
            try:
                if ph in ("validation", "final-fixed", "a100"): ok = self.run_jobs(ph)
                elif ph == "selection": ok = sel_ok = self.select()
                elif ph == "final-selected":
                    ok = self.final_selected()
                    if not os.path.exists(selection_file(L)): code = 4
                else: ok = getattr(self, ph)()
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt): raise
                ok = False; print(f"[{now()}] phase {ph} FAILED:\n{traceback.format_exc()}", flush=True)
                self.notes.append(f"phase {ph} failed: {type(e).__name__}: {str(e)[:300]}"); self.mark(ph, "failed", error=str(e)[:300])
            if not ok and code == 0: code = 3
        if sel_ok is False: code = 4
        return self.finish(code)

    def finish(self, code=0):
        return finish(self.L, self.a.machine, code, self.notes)


# ============================================================================================ dry run
def dry_run(a):
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import make_plan as MP
    L = Layout(a); assumed = False
    S = selection_or_none(L)
    if S is None or not suite.is_complete(S): S = {**suite.assumed_selection(), **(S or {})}; assumed = True
    rows = MP.build(S, assumed); T, tot = MP.summarize(rows, a.speed)
    print(MP.report(T, tot, MP.reconcile(rows), MP.spec_check([r["spec"] for r in rows]), assumed, S))
    if os.path.exists(f"{L.out}/CKPTS.json"):
        done = Done(L); left = {}
        for r in rows:
            j = (r["ck"], r["stream"], r["spec"], r["seed"])
            if not done(j): left[r["phase"]] = left.get(r["phase"], 0.0) + r["est_a100_h"]
        print("Pending A100-equivalent hours by phase in", L.out, {k: round(v, 1) for k, v in left.items()})
    if a.shard[1] > 1: print(shard_report(S, a, MP.TASKS))


def shard_report(S, a, tasks):
    """Dry run: estimated A100-hours per shard of the non-big final jobs; shard 1 (main machine) also validation, big jobs
    and its other GPU tasks (scripts/make_plan.py TASKS: prep, cifar, analysis, audit, bench); shards 2..N their prep (pools,
    smoke). 4090-hours = A100-hours x --speed. For choosing --shard-weights that give each person a similar cost."""
    n, w = a.shard[1], a.shard_weights; E = lambda J: sum(suite.est_hours(j) for j in J)
    ff, fs = suite.phase_jobs("final-fixed", {}), suite.phase_jobs("final-selected", S)
    val, big = E(suite.phase_jobs("validation")), E([j for j in ff + fs if suite.is_big(j)])
    main_t = sum(h for ph, _, _, h, _ in tasks if ph in ("prep", "cifar", "analysis", "audit", "bench"))
    shard_t = sum(h for ph, t, _, h, _ in tasks if ph == "prep" and t.startswith(("pools", "GPU smoke")))
    out = [f"## Shards (--shard-weights {','.join(f'{x:g}' for x in w)}; A100-hours, 4090-hours = x {a.speed})", "",
           "| shard | machine | final-fixed jobs / A100-h | final-selected jobs / A100-h | validation | big jobs | other tasks | total A100-h | total 4090-h |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in range(1, n + 1):
        f1 = [j for j in shard_of(ff, k, n, w) if not suite.is_big(j)]; f2 = [j for j in shard_of(fs, k, n, w, shard_group("final-selected")) if not suite.is_big(j)]
        v, b, o = (val, big, main_t) if k == 1 else (0.0, 0.0, shard_t)
        tot = E(f1) + E(f2) + v + b + o
        out.append(f"| {k}/{n} | {'main (--machine 4090 --run-big-here)' if k == 1 else 'shard'} | {len(f1)} / {E(f1):.1f} | {len(f2)} / {E(f2):.1f} | "
                   f"{v:.1f} | {b:.1f} | {o:.1f} | {tot:.1f} | {tot * a.speed:.1f} |")
    return "\n".join(out) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", default="4090", choices=list(MACHINE))
    ap.add_argument("--ckpt", help="paper ResNet-50 checkpoint source_resnet50_hf_224.pt (sha1 5cea7ab58893...)")
    ap.add_argument("--ckpt18", help="ResNet-18 checkpoint source_resnet18_resisc45_224.pt (sha1 8142a42d3495...)")
    ap.add_argument("--out", default="results"); ap.add_argument("--cache", default=None, help="default <out>/cache")
    ap.add_argument("--cifar-data", dest="cifar_data", default=None, help="folder with CIFAR-100-C/ (and robustbench_ckpt/, setup_rent.sh)")
    ap.add_argument("--research-dir", dest="research_dir", default=None, help="research code (rsltta.py, ...) for the equivalence tests (default: $RESEARCH_DIR)")
    ap.add_argument("--no-research-equivalence", dest="no_research_equivalence", action="store_true",
                    help="run without the research-code equivalence tests (recorded as not run in the notes)")
    ap.add_argument("--gpu", default="0"); ap.add_argument("--concurrency", type=int, default=None, help="jobs at a time on the GPU (4090: 3; A100: 2 on 80 GB, 1 on 40 GB)")
    ap.add_argument("--mem-gb", type=float, default=None, help="GPU memory budget for admission (default: min(22 / 70 / 36, free - 2 GB))")
    ap.add_argument("--min-ram-gb", type=float, default=48); ap.add_argument("--min-disk-gb", type=float, default=None, help="default 150 (shard: 60)")
    ap.add_argument("--stale-min", type=float, default=15); ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--retry-failed", dest="retry_failed", action="store_true", default=True, help="(default) given-up jobs get their attempts back at a restart")
    ap.add_argument("--no-retry-failed", dest="retry_failed", action="store_false")
    ap.add_argument("--run-big-here", action="store_true", help="run the > 24-GB TRIBE jobs here too (alone on the GPU)")
    ap.add_argument("--wait-import-hours", type=float, default=12, help="how long the selection waits for the A100 results in <out>/inbox")
    ap.add_argument("--deadline", default=None, help="local HH:MM after which no new job starts")
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--grace-min", type=float, default=60, help="minutes running jobs may take after the deadline")
    ap.add_argument("--only", nargs="*", default=[]); ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--selection", default=None, help="A100 / shard machine: a copy of the main machine's runs/selection.json (any file name; "
                    "A100: adds the big jobs of a non-default TRIBE selection; shard: instead of <out>/inbox/selection.json)")
    ap.add_argument("--kit", default=None, help="A100 / shard machine: a100_kit.zip written by the main machine's prep (class moments, pins, checkpoints, code fingerprints)")
    ap.add_argument("--shard", default="1/1", help="K/N: this machine runs shard K of N of the final-fixed / final-selected jobs (main machine: 1/N)")
    ap.add_argument("--shard-weights", dest="shard_weights", default=None, help="w1,...,wN: relative speed / share of each shard (default equal)")
    ap.add_argument("--wait-selection-hours", dest="wait_selection_hours", type=float, default=24,
                    help="shard machine: how long final-selected waits for <out>/inbox/selection.json")
    ap.add_argument("--import", dest="imports", nargs="*", default=[], help="A100 result zips to import now (same as putting them into <out>/inbox)")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--finish-only", action="store_true")
    ap.add_argument("--speed", type=float, default=1.25, help="dry run: 4090 time per image relative to an A100 (assumption)")
    ap.add_argument("--_worker", type=int, default=-1); ap.add_argument("--_phase", default=None)
    a = ap.parse_args(argv)
    a.concurrency_user, a.mem_gb_user = a.concurrency, a.mem_gb
    a.concurrency = a.concurrency or MACHINE[a.machine]["concurrency"]; a.mem_gb = a.mem_gb or MACHINE[a.machine]["mem_gb"]
    if a.deadline: parse_deadline(a.deadline)                       # fail early on a bad format
    a.min_disk_gb = a.min_disk_gb or (60 if a.machine == "shard" else 150)
    a.shard_user = a.shard != "1/1" or a.shard_weights is not None
    try: k, n = map(int, a.shard.split("/")); w = [float(x) for x in a.shard_weights.split(",")] if a.shard_weights else [1.0] * n
    except ValueError: ap.error(f"--shard K/N (e.g. 2/3) and --shard-weights w1,...,wN: got {a.shard} {a.shard_weights}")
    if not 1 <= k <= n or len(w) != n or min(w) < 0 or max(w) <= 0: ap.error(f"--shard {a.shard} --shard-weights {a.shard_weights}: need 1 <= K <= N and N weights >= 0, one > 0")
    if a.machine == "shard" and w[k - 1] <= 0: ap.error(f"--machine shard --shard {a.shard}: its weight must be > 0 (weight 0 is only for the main machine, shard 1)")
    if a.machine == "shard" and k < 2 and not (a.dry_run or a.finish_only): ap.error("--machine shard runs shard K >= 2 (shard 1 is the main machine, --machine 4090)")
    if a.machine == "4090" and k != 1 and not a.dry_run: ap.error("the main machine (--machine 4090) runs shard 1 (--shard 1/N); other shards: --machine shard")
    if a.machine == "a100" and n > 1: ap.error("--shard is for the main (4090) and shard machines; the A100 runs the big jobs unsharded")
    a.shard, a.shard_weights = (k, n), w
    return a


def driver_lock(L):
    """Non-blocking exclusive lock on <out>/DRIVER.lock, held for the life of the driver process (released by the OS when
    it dies). None if another driver holds it."""
    f = open(f"{L.out}/DRIVER.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close(); return None
    return f


def cpu_count():
    """CPUs this process may use: the cgroup CPU quota (containers, e.g. a 16-vCPU RunPod pod on a 128-core host), else
    the affinity mask, else os.cpu_count()."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]                  # cgroup v2
        if q != "max": n = min(n, max(1, int(int(q) / int(per))))
    except Exception:
        try:
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()); per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0: n = min(n, max(1, q // per))                                  # cgroup v1
        except Exception: pass
    return max(1, n)


def main(argv=None):
    a = parse_args(argv)
    if a.dry_run: return dry_run(a)
    L = Layout(a)
    if a._worker >= 0: return worker(L, a._phase, a._worker)
    L.mk()
    for z in a.imports: shutil.copy(z, L.inbox)
    Dj = rjson(f"{L.progress}/driver.json", {}) or {}
    if a.finish_only and not a.shard_user and Dj.get("shard"):      # finisher without --shard: the driver run's shard
        a.shard, a.shard_weights = tuple(Dj["shard"]), Dj.get("shard_weights") or [1.0] * Dj["shard"][1]
    if a.finish_only: sys.exit(finish(L, a.machine, 0, ["finish-only"]))
    lock = driver_lock(L)                                           # one driver per results folder (a second one
    if lock is None:                                                # would move STOP / DONE and fight over the GPU)
        print(f"another run_all.py driver is already running on {L.out} (lock {L.out}/DRIVER.lock): nothing done; "
              f"check `pgrep -af run_all.py` and {L.out}/HEARTBEAT", flush=True); sys.exit(2)
    D = Driver(a); code = 3
    try: code = D.run()
    except BaseException as e:
        traceback.print_exc(); D.notes.append(f"driver error: {type(e).__name__}: {e}")
        code = finish(L, a.machine, 3, D.notes)
    sys.exit(code)


if __name__ == "__main__":
    main()
