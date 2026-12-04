#!/usr/bin/env bash
# On-machine finisher / terminator for a rented GPU machine (no local watcher needed).
#   Start it AFTER the driver (which must run in its own process group: setsid), once <out>/HEARTBEAT exists:
#   setsid nohup bash scripts/self_terminate.sh RESULTS_DIR [MACHINE] [FINISH_ARGS] > ~/self_terminate.log 2>&1 < /dev/null &
#   MACHINE is the --machine of run_all.py (4090, a100, shard, ...; default 4090); FINISH_ARGS (or LACTTA_FINISH_ARGS) is
#   appended to the finisher command `run_all.py --machine MACHINE --out RESULTS_DIR --finish-only`, e.g. '--shard 2/3'.
# At start it warns loudly if LACTTA_TERMINATE_CMD is unset (repeated every hour) or if a RunPod stop would lose the results
# folder (not under /workspace), and uploads a test file (<out>/UPLOAD_TEST.txt) once with LACTTA_UPLOAD_CMD. Then it waits (up to LACTTA_WAIT_HEARTBEAT_MIN minutes) for a fresh <out>/HEARTBEAT of the running driver.
# Loop (every 60 s):
#   * <out>/DONE written AFTER this script started (run_all.py finished; an older DONE is ignored) -> upload the results zip
#     AND the checkpoint zip (the files named in DONE) with LACTTA_UPLOAD_CMD, then
#       - exit code 0, or the run was stopped by this script's budget (LACTTA_MAX_HOURS is a hard money limit), or
#         LACTTA_TERMINATE_ON_FAILURE=1: terminate the machine (LACTTA_TERMINATE_CMD);
#       - exit code != 0: keep the machine for LACTTA_KEEP_HOURS (default 3) so that a person can look (logged loudly,
#         <out>/KEPT_RUNNING holds the deadline), then terminate. If the driver is started again in that time (it moves
#         DONE away), the script waits for the new DONE and handles it the same way.
#     The script never leaves the loop with the machine running:
#       - not uploaded: no termination; the upload is tried again every 10 min and the machine is terminated when it
#         succeeds. Exceptions: LACTTA_TERMINATE_IS_STOP=1 (the disk survives a stop: terminate anyway, logged loudly) and
#         LACTTA_TERMINATE_WITHOUT_UPLOAD=1;
#       - the terminate command is tried 3 times (60 s apart); if it still fails, again every 10 min (logged loudly);
#         if it succeeds but this script is still alive 10 min later (the machine did not stop), it is run again;
#   * backstop (hard money limit): LACTTA_MAX_HOURS + LACTTA_GRACE_MIN + LACTTA_BACKSTOP_HOURS (default 2) after this script
#     started and still no DONE handled (e.g. the finisher keeps failing): one upload try of the newest <out>/results_*.zip
#     (if any), then terminate if that upload worked or LACTTA_TERMINATE_IS_STOP=1 (or LACTTA_TERMINATE_WITHOUT_UPLOAD=1);
#     otherwise logged loudly and tried again every 10 min;
#   * budget reached (LACTTA_MAX_HOURS after this script started) -> create <out>/STOP (the driver stops starting jobs and
#     finishes); if there is still no DONE after LACTTA_GRACE_MIN minutes, stop the driver and run the finisher here;
#   * driver gone (heartbeat <out>/HEARTBEAT older than LACTTA_STALE_MIN minutes, no DONE) -> run the finisher here.
# Stopping the driver: SIGTERM, then SIGKILL, to its process group (pgid from HEARTBEAT; the driver's workers, CIFAR
# (cifar/run_cifar.py, TTA.py), analysis.py, bench.py, suite.py --prep, smoke.py, train_iabn.py and audits are in it),
# then to any such process left (matched by name; this script is never matched).
# Environment (nothing is hard-coded; no credentials in this file):
#   LACTTA_TERMINATE_CMD  shell command that stops or destroys THIS machine with the provider's CLI/API; unset = the machine
#                         will NOT stop by itself (warning every hour). Recommended (a stop ends the GPU billing and keeps the disk):
#       RunPod:  LACTTA_TERMINATE_CMD='runpodctl stop pod $RUNPOD_POD_ID'  LACTTA_TERMINATE_IS_STOP=1
#                A stopped pod keeps only the /workspace volume, the container disk is lost: the results folder MUST be
#                under /workspace (the volume is still billed, at the storage price, until the pod is removed by hand).
#       Vast.ai: LACTTA_TERMINATE_CMD='vastai stop instance $CONTAINER_ID'  LACTTA_TERMINATE_IS_STOP=1
#                A stopped instance keeps its disk (storage is still billed until it is destroyed by hand). The vastai CLI
#                inside the instance needs an API key, e.g. 'vastai --api-key $CONTAINER_API_KEY stop instance $CONTAINER_ID'
#                if the instance provides that variable: check once by hand, when the machine is started, that the CLI
#                works there (e.g. `vastai --api-key $CONTAINER_API_KEY show instances`).
#   LACTTA_TERMINATE_IS_STOP=1  the terminate command only stops the machine and its disk survives: terminate also
#                         without a successful upload (logged loudly)
#   LACTTA_UPLOAD_CMD     shell command that copies ONE file off the machine; $RESULTS_ZIP is set to the file (it runs once
#                         for the results zip and once for the checkpoint zip), e.g.
#                         LACTTA_UPLOAD_CMD='python scripts/upload_hf.py "$RESULTS_ZIP"' with HF_TOKEN and LACTTA_HF_REPO set
#                         (private Hugging Face dataset repository; see scripts/upload_hf.py). From a machine in mainland
#                         China huggingface.co may be unreachable (hf-mirror.com is read-only): the upload may fail there.
#   LACTTA_TERMINATE_WITHOUT_UPLOAD=1  terminate even if an upload failed or no upload command is set (results are lost!)
#   LACTTA_TERMINATE_ON_FAILURE=1      no keep time after a non-zero exit code
#   LACTTA_KEEP_HOURS (default 3), LACTTA_BACKSTOP_HOURS (default 2), LACTTA_FINISH_ARGS,
#   LACTTA_MAX_HOURS, LACTTA_GRACE_MIN (default 90), LACTTA_STALE_MIN (default 30), LACTTA_WAIT_HEARTBEAT_MIN (default 120),
#   LACTTA_POLL_S (default 60; tests use 1), LACTTA_RETRY_S (default 600: pause between rounds of upload / terminate tries),
#   LACTTA_PAUSE_S (default 60: pause between the 3 tries of one round)
set -euo pipefail
RES_ARG=${1:?usage: self_terminate.sh RESULTS_DIR [MACHINE] [FINISH_ARGS]}
mkdir -p "$RES_ARG"
OUT=$(cd "$RES_ARG" && pwd)
MACHINE=${2:-4090}
FINISH_ARGS=${3:-${LACTTA_FINISH_ARGS:-}}
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
T0=$(date +%s)
GRACE=${LACTTA_GRACE_MIN:-90}; STALE=${LACTTA_STALE_MIN:-30}; WAIT_HB=${LACTTA_WAIT_HEARTBEAT_MIN:-120}; POLL=${LACTTA_POLL_S:-60}
RETRY=${LACTTA_RETRY_S:-600}; PAUSE=${LACTTA_PAUSE_S:-60}; IS_STOP=${LACTTA_TERMINATE_IS_STOP:-0}
KEEP_S=$("$PY" -c "print(int(float('${LACTTA_KEEP_HOURS:-3}') * 3600))")
STOPPED_AT=""; LAST_FINISH=0; LAST_WARN=0
# state of the last handled DONE: PENDING=1 until the machine is gone; SEEN = mtime of that DONE; KEEP_UNTIL = end of the keep time
PENDING=0; SEEN=""; EC=0; ZIP="-"; CKZ="-"; UPLOADED=0; KEEP_UNTIL=0; NEXT_TRY=0; JUST_UPLOADED=0; NEXT_BACKSTOP=0
MY_PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ' || echo "")
log() { echo "[$(date '+%F %T')] $*"; }
loud() { log "!!!!!!!!!!!!!!!!!!!! $* !!!!!!!!!!!!!!!!!!!!"; }

hb_age() {   # seconds since the last driver heartbeat (large if none)
  if [ -f "$OUT/HEARTBEAT" ]; then echo $(( $(date +%s) - $(stat -c %Y "$OUT/HEARTBEAT" 2>/dev/null || echo 0) )); else echo 999999999; fi
}

hb_field() {   # value after a key in HEARTBEAT ("<time> pid N pgid G run R")
  if [ -f "$OUT/HEARTBEAT" ]; then
    awk -v k="$1" '{for (i = 1; i < NF; i++) if ($i == k) print $(i + 1)}' "$OUT/HEARTBEAT" | head -1
  fi
}

done_info() {   # "<fresh 0/1> <exit_code> <results zip or -> <checkpoint zip or ->" of <out>/DONE
  "$PY" - "$OUT/DONE" "$T0" <<'EOF'
import json, sys, time
try: D = json.load(open(sys.argv[1]))
except Exception: print("0 -1 - -"); sys.exit(0)
fin = D.get("finished_epoch")
if fin is None:
    try: fin = time.mktime(time.strptime(D.get("finished", ""), "%Y-%m-%d %H:%M:%S"))
    except Exception: fin = 0
print(int(float(fin) >= float(sys.argv[2])), D.get("exit_code", -1), D.get("zip") or "-", D.get("ckpt_zip") or "-")
EOF
}

kill_driver() {
  local pg pat pids pid
  pg=$(hb_field pgid || true)
  if [ -n "$pg" ] && [ "$pg" != "None" ] && [ "$pg" -gt 1 ] 2>/dev/null && [ "$pg" != "$MY_PGID" ]; then
    log "stopping the driver's process group $pg (SIGTERM)"; kill -TERM -- "-$pg" 2>/dev/null || true
    sleep 20; kill -KILL -- "-$pg" 2>/dev/null || true
  else
    loud "no usable driver process group in HEARTBEAT (pgid '$pg', mine '$MY_PGID'): was the driver started with setsid?"
  fi
  for pat in "run_all.py" "cifar/run_cifar.py" "TTA.py" "analysis.py" "bench.py" "suite.py --prep" "smoke.py" "train_iabn.py" \
             "build_recal.py" "audit/grad_audit.py" "audit/bbn_audit.py" "audit/caster_controls.py" "run.py --refcheck"; do
    # only processes of THIS results folder (their command line names a path under $OUT; the CIFAR worker TTA.py does not,
    # it dies with its run_cifar.py parent's group): never another driver on the same machine (e.g. the prep tests)
    if [ "$pat" = "TTA.py" ]; then pids=$(pgrep -f -- "$pat" || true); else pids=$(pgrep -f -- "$pat.*$OUT" || true); fi
    for pid in $pids; do
      if [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ]; then kill -KILL "$pid" 2>/dev/null || true; fi
    done
  done
}

finish_here() {
  local now; now=$(date +%s)
  if [ $(( now - LAST_FINISH )) -lt 1800 ]; then return 0; fi   # at most one finisher run per 30 min
  LAST_FINISH=$now
  log "stopping the driver and running the finisher here"
  kill_driver
  # shellcheck disable=SC2086
  "$PY" run_all.py --machine "$MACHINE" --out "$OUT" --finish-only $FINISH_ARGS || log "finisher exited with $?"
}

upload_one() {   # upload_one FILE -> 0 on success
  local f=$1 i
  for i in 1 2 3; do
    if RESULTS_ZIP="$f" bash -c "$LACTTA_UPLOAD_CMD"; then log "uploaded $f"; return 0; fi
    log "upload attempt $i of $f failed"; if [ "$i" -lt 3 ]; then sleep "$PAUSE"; fi
  done
  return 1
}

upload_results() {   # upload the zips of the handled DONE; sets UPLOADED
  UPLOADED=0
  if [ -n "${LACTTA_UPLOAD_CMD:-}" ] && [ "$ZIP" != "-" ] && [ -f "$ZIP" ]; then
    UPLOADED=1
    upload_one "$ZIP" || UPLOADED=0
    if [ "$CKZ" != "-" ] && [ -f "$CKZ" ]; then upload_one "$CKZ" || UPLOADED=0; else loud "no checkpoint zip in DONE ($CKZ)"; fi
  fi
  if [ $UPLOADED = 1 ]; then touch "$OUT/UPLOADED"; else loud "results NOT uploaded (LACTTA_UPLOAD_CMD unset or failed; zip '$ZIP')"; fi
}

terminate() {   # returns only if the machine is still running
  local i
  if [ -z "${LACTTA_TERMINATE_CMD:-}" ]; then loud "LACTTA_TERMINATE_CMD not set: the machine will NOT stop by itself, stop it by hand"; return 0; fi
  sync
  for i in 1 2 3; do
    log "terminating (attempt $i): $LACTTA_TERMINATE_CMD"
    if bash -c "$LACTTA_TERMINATE_CMD"; then
      log "terminate command succeeded: the machine should stop now"; sleep "$RETRY"
      loud "the terminate command returned 0 but the machine is STILL RUNNING (and billed) $RETRY s later: trying again"; return 0
    fi
    if [ "$i" -lt 3 ]; then sleep "$PAUSE"; fi
  done
  loud "the terminate command FAILED 3 times: the machine is STILL RUNNING (and billed); next try in $RETRY s"
}

warn_no_terminate() {   # at start, then every hour
  local now; now=$(date +%s)
  if [ -z "${LACTTA_TERMINATE_CMD:-}" ] && [ $(( now - LAST_WARN )) -ge 3600 ]; then
    loud "LACTTA_TERMINATE_CMD is not set: the machine will NOT stop by itself"; LAST_WARN=$now
  fi
}

startup_checks() {
  warn_no_terminate
  if [ -n "${RUNPOD_POD_ID:-}" ] && [ "$IS_STOP" = 1 ]; then
    case "$OUT/" in
      /workspace/*) ;;
      *) loud "RunPod: $OUT is not under /workspace: the results would be LOST when the pod is stopped";;
    esac
  fi
  if [ -n "${LACTTA_UPLOAD_CMD:-}" ]; then
    echo "upload test of self_terminate.sh, $(hostname), $(date '+%F %T')" > "$OUT/UPLOAD_TEST.txt"
    if RESULTS_ZIP="$OUT/UPLOAD_TEST.txt" bash -c "$LACTTA_UPLOAD_CMD"; then log "upload test ok ($OUT/UPLOAD_TEST.txt)"
    else loud "upload test FAILED: LACTTA_UPLOAD_CMD does not work, the results would NOT be uploaded (continuing)"; fi
  else
    loud "LACTTA_UPLOAD_CMD is not set: the results will NOT be uploaded"
  fi
}

handle_done() {   # a new fresh DONE: upload, decide the keep time; settle() does the rest
  local fresh
  read -r fresh EC ZIP CKZ <<< "$(done_info)"
  SEEN=$(stat -c %Y "$OUT/DONE" 2>/dev/null || echo 0); PENDING=1; KEEP_UNTIL=0; NEXT_TRY=0; JUST_UPLOADED=1
  log "DONE found: $(tr -d '\n' < "$OUT/DONE" | cut -c1-400)"
  upload_results
  if [ "$EC" != "0" ] && [ -n "$STOPPED_AT" ]; then
    loud "exit code $EC after the budget STOP of LACTTA_MAX_HOURS=${LACTTA_MAX_HOURS}: the budget is a hard limit, terminating"
  elif [ "$EC" != "0" ] && [ "${LACTTA_TERMINATE_ON_FAILURE:-0}" != 1 ]; then
    KEEP_UNTIL=$(( $(date +%s) + KEEP_S )); NEXT_TRY=$(( $(date +%s) + RETRY )); JUST_UPLOADED=0
    loud "the run ended with exit code $EC (see $OUT/STATUS.md): machine KEPT RUNNING until $(date -d "@$KEEP_UNTIL" '+%F %T'), then terminated (uploaded=$UPLOADED)"
    echo "$(date '+%F %T') exit code $EC, uploaded=$UPLOADED: machine kept until $(date -d "@$KEEP_UNTIL" '+%F %T') (LACTTA_KEEP_HOURS=${LACTTA_KEEP_HOURS:-3}), then terminated" > "$OUT/KEPT_RUNNING"
  fi
}

settle() {   # every poll after a handled DONE, until the machine is gone
  local now; now=$(date +%s)
  if [ ! -f "$OUT/DONE" ]; then
    log "DONE is gone (the driver was started again): waiting for its new DONE"; PENDING=0; return 0
  fi
  # nothing to do before the next try, except at the end of the keep time (also ended by a budget STOP)
  if [ "$now" -lt "$NEXT_TRY" ] && { [ "$KEEP_UNTIL" = 0 ] || { [ "$now" -lt "$KEEP_UNTIL" ] && [ -z "$STOPPED_AT" ]; }; }; then return 0; fi
  NEXT_TRY=$(( now + RETRY ))
  if [ $UPLOADED = 0 ] && [ -n "${LACTTA_UPLOAD_CMD:-}" ] && [ $JUST_UPLOADED = 0 ]; then upload_results; fi
  JUST_UPLOADED=0
  if [ "$(date +%s)" -lt "$KEEP_UNTIL" ] && [ -z "$STOPPED_AT" ]; then return 0; fi   # keep time (not after a budget STOP)
  if [ "$KEEP_UNTIL" != 0 ]; then log "keep time after exit code $EC is over"; KEEP_UNTIL=0; fi
  if [ $UPLOADED = 0 ]; then
    if [ "${LACTTA_TERMINATE_WITHOUT_UPLOAD:-0}" = 1 ]; then
      loud "results NOT uploaded: terminating anyway (LACTTA_TERMINATE_WITHOUT_UPLOAD=1)"
    elif [ "$IS_STOP" = 1 ]; then
      loud "results NOT uploaded: stopping anyway (LACTTA_TERMINATE_IS_STOP=1: the results stay on the disk of the stopped machine, copy them by hand)"
    else
      loud "results not uploaded: NOT terminating, the machine is STILL RUNNING (and billed); next upload try in $RETRY s (fix LACTTA_UPLOAD_CMD, or copy the results by hand and stop the machine)"
      return 0
    fi
  fi
  terminate
}

backstop() {   # hard money limit: the budget, its grace time and LACTTA_BACKSTOP_HOURS are over and no DONE was handled
  local z up=0
  NEXT_BACKSTOP=$(( $(date +%s) + RETRY ))
  loud "BACKSTOP: no DONE $(( ($(date +%s) - T0) / 60 )) min after the start (LACTTA_MAX_HOURS=${LACTTA_MAX_HOURS} + grace $GRACE min + LACTTA_BACKSTOP_HOURS=${LACTTA_BACKSTOP_HOURS:-2}): terminating"
  z=$(ls -t "$OUT"/results_*.zip 2>/dev/null | head -1 || true)
  if [ -n "$z" ] && [ -n "${LACTTA_UPLOAD_CMD:-}" ]; then
    if RESULTS_ZIP="$z" bash -c "$LACTTA_UPLOAD_CMD"; then up=1; log "uploaded $z"; else loud "backstop: upload of $z failed"; fi
  else
    loud "backstop: nothing uploaded (results zip '$z', LACTTA_UPLOAD_CMD ${LACTTA_UPLOAD_CMD:+set})"
  fi
  if [ $up = 0 ] && [ "$IS_STOP" != 1 ] && [ "${LACTTA_TERMINATE_WITHOUT_UPLOAD:-0}" != 1 ]; then
    loud "backstop: nothing uploaded and the terminate command is not a stop: NOT terminating, the machine is STILL RUNNING (and billed); next try in $RETRY s"
    return 0
  fi
  terminate
}

startup_checks
# wait for the heartbeat of the running driver (written when it starts, then every minute)
log "self_terminate for $OUT ($MACHINE), started $(date -d "@$T0" '+%F %T'); waiting for a fresh $OUT/HEARTBEAT"
while [ "$(hb_age)" -gt 180 ]; do
  if [ $(( $(date +%s) - T0 )) -ge $(( WAIT_HB * 60 )) ]; then
    loud "no fresh driver heartbeat after $WAIT_HB min: is the driver running? (continuing; the stale-heartbeat finisher is active)"; break
  fi
  sleep $(( POLL < 20 ? POLL : 20 ))
done
log "driver heartbeat: $(cat "$OUT/HEARTBEAT" 2>/dev/null || echo none)"

MAX_S=""; BACKSTOP_S=""
if [ -n "${LACTTA_MAX_HOURS:-}" ]; then
  MAX_S=$("$PY" -c "print(int(float('${LACTTA_MAX_HOURS}') * 3600))")
  BACKSTOP_S=$("$PY" -c "print($MAX_S + $GRACE * 60 + int(float('${LACTTA_BACKSTOP_HOURS:-2}') * 3600))")
fi
while true; do
  if [ -f "$OUT/DONE" ]; then
    read -r FRESH _ <<< "$(done_info)"
    if [ "$FRESH" = 1 ] && [ "$(stat -c %Y "$OUT/DONE" 2>/dev/null || echo 0)" != "$SEEN" ]; then handle_done; fi
  fi
  if [ $PENDING = 1 ]; then settle; fi
  warn_no_terminate
  NOW=$(date +%s)
  if [ -n "$MAX_S" ] && [ -z "$STOPPED_AT" ] && [ $(( NOW - T0 )) -ge "$MAX_S" ]; then
    log "budget of ${LACTTA_MAX_HOURS} h reached: creating $OUT/STOP"; touch "$OUT/STOP"; STOPPED_AT=$NOW
  fi
  if [ -n "$BACKSTOP_S" ] && [ $PENDING = 0 ] && [ $(( NOW - T0 )) -ge "$BACKSTOP_S" ] && [ "$NOW" -ge "$NEXT_BACKSTOP" ]; then backstop; fi
  if [ -n "$STOPPED_AT" ] && [ $(( NOW - STOPPED_AT )) -ge $(( GRACE * 60 )) ]; then
    read -r FRESH _ <<< "$(done_info)"
    if [ "$FRESH" != 1 ]; then finish_here; fi
  fi
  AGE=$(hb_age)
  if [ "$AGE" -lt 999999999 ] && [ "$AGE" -ge $(( STALE * 60 )) ]; then
    read -r FRESH _ <<< "$(done_info)"
    if [ "$FRESH" != 1 ]; then log "driver heartbeat is ${AGE}s old"; finish_here; fi
  fi
  sleep "$POLL"
done
