"""scripts/self_terminate.sh with a fake driver (needs bash; skipped without it): the upload command is tested at start
(UPLOAD_TEST.txt); a DONE older than the script is ignored; a fresh DONE with exit code 0 uploads the results zip AND the
checkpoint zip, then terminates; exit code != 0 uploads, keeps the machine for LACTTA_KEEP_HOURS (KEPT_RUNNING), then
terminates (at once with LACTTA_TERMINATE_ON_FAILURE=1); a failing terminate command is tried again until it works; a
failing upload blocks the termination until it works, except with LACTTA_TERMINATE_IS_STOP=1; without a terminate command
the script warns and stays in its loop; a terminate command that returns 0 without stopping the machine is run again;
the backstop terminates without any DONE; the results folder is created if missing. The fake terminate command "stops
the machine" by killing the script (a script that outlives its terminate command tries again).
scripts/upload_hf.py with a fake huggingface_hub (no network).
  python tests/test_r2orch_terminate.py   (also runs under pytest)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "self_terminate.sh")


def _bash():
    b = shutil.which("bash")
    if not b: return None
    try: return b if subprocess.run([b, "-c", "stat -c %Y . >/dev/null && date -d @0 >/dev/null"], capture_output=True).returncode == 0 else None
    except OSError: return None


def _posix(p): return p.replace("\\", "/")


STOP = 'echo TERMINATED > "$T/terminated"; kill $PPID'   # fake terminate command: the machine (= the script) is gone


def _scenario(t, exit_code, env_extra=None, stale_done=False, args="4090", kill_after=None, done=True):
    res, up = f"{t}/res", f"{t}/up"; os.makedirs(up, exist_ok=True)
    if stale_done:
        os.makedirs(res, exist_ok=True)
        json.dump(dict(finished="2020-01-01 00:00:00", exit_code=0, zip=f"{res}/old.zip"), open(f"{res}/DONE", "w"))
    script = (f'mkdir -p "{_posix(res)}"; echo "$(date "+%F %T") pid 999999 pgid 999999 run x" > "{_posix(res)}/HEARTBEAT"; '
              f'( sleep 3; echo z > "{_posix(res)}/results_4090.zip"; echo c > "{_posix(res)}/ckpts_4090.zip"; {"" if done else "exit; "}'
              f'"{_posix(sys.executable)}" -c "import json, time; json.dump(dict(finished_epoch=time.time(), exit_code={exit_code}, '
              f"zip='{_posix(res)}/results_4090.zip', ckpt_zip='{_posix(res)}/ckpts_4090.zip'), open('{_posix(res)}/DONE', 'w'))\" ) & "
              f'bash "{_posix(SCRIPT)}" "{_posix(res)}" {args}')
    if kill_after: script += f' & pid=$!; sleep {kill_after}; kill $pid; wait $pid'   # a script that (correctly) never ends
    env = {k: v for k, v in os.environ.items() if not k.startswith("LACTTA_") and k != "RUNPOD_POD_ID"}
    env.update(PYTHON=_posix(sys.executable), LACTTA_POLL_S="1", LACTTA_PAUSE_S="0", LACTTA_RETRY_S="2", T=_posix(t),
               LACTTA_UPLOAD_CMD='cp "$RESULTS_ZIP" "$T/up/"', LACTTA_TERMINATE_CMD=STOP)
    env.update(env_extra or {})
    r = subprocess.run([_bash(), "-c", script], env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
    return r, sorted(os.listdir(up)), os.path.exists(f"{t}/terminated"), os.path.exists(f"{res}/KEPT_RUNNING")


# fake command: its runs are counted in $T/n; it fails while n < $FAIL_UNTIL
COUNT = 'n=$(( $(cat "$T/n" 2>/dev/null || echo 0) + 1 )); echo $n > "$T/n"; [ $n -ge $FAIL_UNTIL ]'
ZIPS = ["ckpts_4090.zip", "results_4090.zip"]
CASES = [   # name, exit code, environment, stale DONE first, arguments -> uploaded files, KEPT_RUNNING, texts in the log, runs of COUNT
    ("exit 0 (stale DONE ignored first)", 0, None, True, "4090", ["UPLOAD_TEST.txt"] + ZIPS, False, ["upload test ok"], None),
    ("exit 3: kept for LACTTA_KEEP_HOURS, then terminated", 3, {"LACTTA_KEEP_HOURS": "0.001"}, False, "4090",
     ["UPLOAD_TEST.txt"] + ZIPS, True, ["KEPT RUNNING until", "keep time after exit code 3 is over"], None),
    ("exit 3, LACTTA_TERMINATE_ON_FAILURE=1 (machine shard)", 3, {"LACTTA_TERMINATE_ON_FAILURE": "1"}, False, 'shard "--shard 1/3"',
     ["UPLOAD_TEST.txt"] + ZIPS, False, ["(shard)"], None),
    ("terminate command fails 4 times", 0, {"LACTTA_TERMINATE_CMD": COUNT + " && { " + STOP + "; }", "FAIL_UNTIL": "5"},
     False, "4090", ["UPLOAD_TEST.txt"] + ZIPS, False, ["terminate command FAILED 3 times"], 5),
    ("upload fails, LACTTA_TERMINATE_IS_STOP=1", 0, {"LACTTA_UPLOAD_CMD": "false", "LACTTA_TERMINATE_IS_STOP": "1", "RUNPOD_POD_ID": "x"},
     False, "4090", [], False, ["upload test FAILED", "results NOT uploaded: stopping anyway", "is not under /workspace"], None),
    ("upload fails 4 times (start test + the results zip of the first round), then works", 0,
     {"LACTTA_UPLOAD_CMD": COUNT + ' && cp "$RESULTS_ZIP" "$T/up/"', "FAIL_UNTIL": "5"}, False, "4090", ZIPS, False,
     ["upload test FAILED", "results not uploaded: NOT terminating"], 7),
    # backstop: no DONE at all. The grace time is 1 min and LACTTA_BACKSTOP_HOURS is negative so that the backstop comes 6 s
    # after the start, BEFORE the finisher of the grace time (which would stop processes by name and run run_all.py)
    ("backstop without DONE: results zip uploaded, then terminated", None,
     {"LACTTA_MAX_HOURS": "0.001", "LACTTA_GRACE_MIN": "1", "LACTTA_BACKSTOP_HOURS": "-0.016"}, False, "4090",
     ["UPLOAD_TEST.txt", "results_4090.zip"], False, ["BACKSTOP: no DONE"], None),
    ("backstop without DONE, upload fails, LACTTA_TERMINATE_IS_STOP=1", None,
     {"LACTTA_MAX_HOURS": "0.001", "LACTTA_GRACE_MIN": "1", "LACTTA_BACKSTOP_HOURS": "-0.016", "LACTTA_UPLOAD_CMD": "false",
      "LACTTA_TERMINATE_IS_STOP": "1"}, False, "4090", [], False, ["BACKSTOP: no DONE", "backstop: upload of"], None),
]


def test_terminate():
    if not _bash(): print("self_terminate: no bash with GNU stat/date: skipped"); return
    for case, ec, extra, stale, args, want_up, want_kept, texts, runs in CASES:
        t = tempfile.mkdtemp(prefix="lac_term_", dir="/tmp" if os.name != "nt" and os.path.isdir("/tmp") else None)
        try:
            t0 = time.time(); r, up, term, kept = _scenario(t, ec or 0, extra, stale, args, done=ec is not None)
            assert "DONE found" in r.stdout or ec is None, (case, r.stdout[-2000:], r.stderr[-2000:])
            assert "finisher" not in r.stdout, (case, r.stdout[-2000:], r.stderr[-2000:])
            assert up == want_up, (case, up, r.stdout[-2000:])
            assert term and kept == want_kept, (case, term, kept, r.stdout[-2000:])   # every case ends with the machine terminated
            for x in texts: assert x in r.stdout, (case, x, r.stdout[-3000:])
            if runs: assert int(open(f"{t}/n").read()) == runs, (case, open(f"{t}/n").read(), r.stdout[-2000:])
            print(f"self_terminate {case}: uploaded {up}, terminated={term}, kept={kept} ({time.time() - t0:.0f} s): ok")
        finally:
            shutil.rmtree(t, ignore_errors=True)


def test_no_terminate_cmd():
    """Without LACTTA_TERMINATE_CMD, and with exit code 0 but no upload: the script warns and stays in its loop (killed here)."""
    if not _bash(): return
    for case, extra, texts, kill_after in [
            ("no LACTTA_TERMINATE_CMD", {"LACTTA_TERMINATE_CMD": ""},
             ["LACTTA_TERMINATE_CMD is not set: the machine will NOT stop by itself", "stop it by hand"], 9),
            ("no LACTTA_UPLOAD_CMD", {"LACTTA_UPLOAD_CMD": ""}, ["LACTTA_UPLOAD_CMD is not set", "results not uploaded: NOT terminating"], 9),
            ("terminate command returns 0, machine still alive", {"LACTTA_TERMINATE_CMD": COUNT, "FAIL_UNTIL": "0"},
             ["terminate command succeeded", "returned 0 but the machine is STILL RUNNING"], 14)]:
        t = tempfile.mkdtemp(prefix="lac_term_", dir="/tmp" if os.name != "nt" and os.path.isdir("/tmp") else None)
        try:
            r, up, term, kept = _scenario(t, 0, extra, kill_after=kill_after)
            assert r.returncode != 0 and not term and not kept, (case, r.returncode, term, kept, r.stdout[-2000:])
            for x in texts: assert x in r.stdout, (case, x, r.stdout[-3000:])
            if "FAIL_UNTIL" in extra: assert int(open(f"{t}/n").read()) >= 2, (case, open(f"{t}/n").read(), r.stdout[-2000:])   # run again
            print(f"self_terminate {case}: warns and stays in its loop: ok")
        finally:
            shutil.rmtree(t, ignore_errors=True)


def test_upload_hf():
    """scripts/upload_hf.py with a fake huggingface_hub: private dataset repository, <hostname>/<file name>, 3 attempts,
    exit code 0 only on success, the token is never printed and never sent to HF_ENDPOINT (a mirror)."""
    import contextlib, importlib.util, io, socket, types
    spec = importlib.util.spec_from_file_location("upload_hf", os.path.join(ROOT, "scripts", "upload_hf.py"))
    U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)
    calls, fail = [], [0]

    class HfApi:
        def __init__(self, endpoint=None, token=None): calls.append(("init", endpoint, token))

        def create_repo(self, repo, repo_type=None, private=None, exist_ok=None): calls.append(("create", repo, repo_type, private, exist_ok))

        def upload_file(self, path_or_fileobj=None, path_in_repo=None, repo_id=None, repo_type=None):
            if fail[0] > 0: fail[0] -= 1; raise RuntimeError("401 for token hf_SECRET")
            calls.append(("upload", os.path.basename(path_or_fileobj), path_in_repo, repo_id, repo_type))

    def run(argv, n_fail=0):
        del calls[:]; fail[0] = n_fail; buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf): rc = U.main(argv)
        return rc, buf.getvalue()

    t = tempfile.mkdtemp(prefix="lac_hf_"); f = os.path.join(t, "results_shard_1of3.zip"); open(f, "w").write("z")
    old = {k: os.environ.get(k) for k in ("HF_TOKEN", "LACTTA_HF_REPO", "HF_ENDPOINT", "LACTTA_HF_UPLOAD_ENDPOINT", "LACTTA_HF_PAUSE_S")}
    old_mod = sys.modules.get("huggingface_hub"); sys.modules["huggingface_hub"] = types.SimpleNamespace(HfApi=HfApi)
    try:
        os.environ.update(HF_TOKEN="hf_SECRET", LACTTA_HF_REPO="u/lac", HF_ENDPOINT="https://hf-mirror.com", LACTTA_HF_PAUSE_S="0")
        os.environ.pop("LACTTA_HF_UPLOAD_ENDPOINT", None)
        rc, out = run([f, "--path-in-repo", "a/b.zip"], n_fail=2)                    # the third attempt works
        assert rc == 0 and "hf://datasets/u/lac/a/b.zip" in out and "hf_SECRET" not in out and "<HF_TOKEN>" in out, (rc, out)
        assert calls[0] == ("init", "https://huggingface.co", "hf_SECRET"), calls    # never the (read-only) download mirror
        assert ("create", "u/lac", "dataset", True, True) in calls, calls
        assert calls[-1] == ("upload", "results_shard_1of3.zip", "a/b.zip", "u/lac", "dataset"), calls
        rc, out = run([f, "--repo", "v/other"])                                      # --repo wins; default path <hostname>/<file name>
        assert rc == 0 and calls[-1][2:4] == (f"{socket.gethostname()}/results_shard_1of3.zip", "v/other"), (rc, calls)
        rc, out = run([f], n_fail=3)
        assert rc == 1 and "hf_SECRET" not in out and not any(c[0] == "upload" for c in calls), (rc, out)
        assert run([f + ".missing"])[0] != 0 and not calls
        del os.environ["HF_TOKEN"]; assert run([f])[0] != 0 and not calls
        os.environ["HF_TOKEN"] = "hf_SECRET"; del os.environ["LACTTA_HF_REPO"]; assert run([f])[0] != 0 and not calls
        print("upload_hf (fake huggingface_hub): private repository, path, retries, exit codes, no token in the output: ok")
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        if old_mod is None: sys.modules.pop("huggingface_hub", None)
        else: sys.modules["huggingface_hub"] = old_mod
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    test_upload_hf()
    test_terminate()
    test_no_terminate_cmd()
