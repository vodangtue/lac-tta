# Reproducing every number of the paper

Every number of the paper is computed from per-batch logs (`runs/<stream>__<method>__seed<k>.csv`) whose manifests
(`.json`) record the stream definition, canonical method spec, seed, checkpoint hash, code hash, runner version, status,
precision, environment, exact batch plan (sha1), pool sha1 and log sha1. `run.summarize` accepts a run only if all of
these match the current code and plan (fail-closed; the reason for every rejected run is in `runs/REJECTED.csv`).
Nothing from earlier campaigns is reused: the rerun is a single pass from scratch.

## The run reported in the paper (one AMD MI300X)

The driver was written for an RTX 4090 plus a short A100 session; the paper's numbers come from one machine instead.

**Machine:**
* a virtualized AMD Instinct MI300X (192 GB) with 20 vCPUs and 240 GB RAM;
* Ubuntu 24.04, PyTorch 2.8.0 + ROCm 6.4, Python 3.12;
* run id `20261203T111807-74949`, exit code 0, with all 1,933 runs ok.

The results are in `results/`.

**Settings that differ from the defaults below:**
* `--machine 4090 --run-big-here`: one machine runs everything, including the big TRIBE jobs.
* 12 jobs at a time (`--concurrency 12`). The measured `gpu.json` of the prep phase was set to `concurrency 12`, `budget_gb 400`.
* `LACTTA_FAMILY_CAP=tribe=1`: at most one TRIBE job at a time. TRIBE launches about 10^4 small kernels per batch,
  and several TRIBE jobs slow each other down on this GPU.
* `MIOPEN_FIND_MODE=FAST`.
* `GPU_MAX_HW_QUEUES=1` and `HIP_FORCE_DEV_KERNARG=1` were also set. They made no measurable difference.

**Command sequence:**
```bash
export TORCH_VERSION=2.8.0+rocm6.4 TORCHVISION_VERSION=0.23.0+rocm6.4 TORCH_INDEX=https://download.pytorch.org/whl/rocm6.4
bash setup_rent.sh ~/data && source .venv/bin/activate
export MIOPEN_FIND_MODE=FAST LACTTA_FAMILY_CAP=tribe=1
python run_all.py --machine 4090 --run-big-here --ckpt ~/ck/source_resnet50_hf_224.pt \
      --ckpt18 ~/ck/source_resnet18_resisc45_224.pt --out ~/results --cifar-data ~/data \
      --research-dir ~/research_code --only prep                                       # attended
python run_all.py --machine 4090 --run-big-here --concurrency 12 --ckpt ~/ck/source_resnet50_hf_224.pt \
      --ckpt18 ~/ck/source_resnet18_resisc45_224.pt --out ~/results --cifar-data ~/data \
      --research-dir ~/research_code --skip prep --max-attempts 30 --budget-hours 31
```

**Restarts during the run.** The driver was restarted several times. Each restart changed only `run_all.py`: the job
watchdog limit went from 6x to 20x the estimate, and the TRIBE cap was added. The method code was unchanged, so on
every restart the finished runs were verified against their manifests and kept. Every method family has exactly one
code hash in `runs/summary.csv`. The watchdog killed one job (ReservoirTTA, S4, seed 0); it was run again and finished.

**Duration.** About 28 hours after the preparation phase.

## What runs (generated plan)

`python scripts/make_plan.py` writes `plans/paper_full/` (`jobs.csv`, `tasks.csv`, `plan.json`, `PLAN.md`) from the
definitions in `suite.py` (`TUNE`, `TABLES`) and reconciles it with the paper inventory `plans/paper_full_jobs.csv`
(lac_mem and the RoTTA optimizer grid removed, V-fix seeds 1-2 added for tab_2x2). Seeds 0, 1, 2 everywhere; the
validation protocol is V-iid/V-sort64/V-sort16/V-fix with seed 0 and V-real with seeds 0-2.

LAC's configuration is fixed (the frozen spec `lac`, `suite.FIXED`): its design candidates still run on validation and
are reported, but they never select LAC, and the `@lac...` table rows do not depend on the selection (they run in
final-fixed). Every other family is selected with one rule (`suite.RULE`), per family: a missing or invalid validation
run blocks only its own family's selected jobs.

| Phase | Machine | Content |
|---|---|---|
| prep | 4090 | host checks (>= 23 GB free GPU memory, RAM >= 48 GB, disk >= 150 GB); `pip freeze` -> `ENV_FREEZE.txt`; tests (units, pipeline, data, runner, `test_r2orch_*`) and the equivalence tests (-> `equivalence.json`); checkpoint pins (R50 `5cea7ab58893`, R18 `8142a42d3495`); pools (pinned SHA-1s), class moments, CASTER statistics; IABN source (`train_iabn.py`); BN-recalibrated checkpoint built once (`scripts/build_recal.py`, named by its parent hash, pinned); reference checks (`run.py --refcheck --role R50/R18/IABN/RECAL` -> `refcheck/`); `a100_kit.zip`; GPU smoke tests of every method family (float32 retry as in the runner); CIFAR check / smoke (a CIFAR failure only disables the cifar phase) |
| validation | 4090 | every candidate of `suite.TUNE` |
| final-fixed | 4090 | table runs that do not depend on the selection (incl. every LAC row) |
| cifar, analysis, cpu | 4090 | CIFAR-100-C (6 methods x C1-C4 x 3 seeds), `analysis.py` (R50 + R18, seeds 0-2), sweep label statistics, fig_corruptions |
| selection | 4090 | `suite.select --partial` -> `runs/selection.json` (deleted first; per family; `complete` / `pending_families`); waits for the A100 validation runs, meanwhile runs the selected jobs of the other families |
| final-selected | 4090 | table runs of the selected configurations; blocked families listed (exit 4) |
| audit | 4090 | `audit/grad_audit.py`, `audit/bbn_audit.py`, `audit/caster_controls.py --out <out>/audit --spec <selected specs>`; planned only once the scripts accept `--spec` / `--out` |
| bench | 4090 | `bench.py` alone on the GPU (cost table; needs the complete selection) |
| a100 | A100 | ResNet-50 TRIBE with batch size > 16 on every RESISC45-pool stream (`suite.is_big`: S1, S3, D1, D2, D3, D4-i, D4-s64 with 3 seeds, and the three TRIBE candidates on V1L, V3, V5): 30 jobs. V3 / V5 ran out of memory on a 4090 twice; TRIBE batch 64 on X / H / XC stays on the 4090 (~9.3 GB) |
| finish | both | import of the A100 zips (4090), summaries, STATUS.md/csv, paper tables (strict when nothing is pending, `--allow-incomplete` otherwise), `results_<machine>.zip` and `ckpts_<machine>.zip` (IABN source, recal checkpoint + provenance, `CKPTS.json`), `DONE` |

`python run_all.py --dry-run --out results` prints job counts and estimated GPU-hours per phase (and, for an existing
results folder, what is left).

## Single command sequence

On both machines (identical torch build; the setup pins it, and every summary rejects runs from another build):
```
git clone <repo> lac-tta && cd lac-tta && bash setup_rent.sh ~/data            # A100: bash setup_rent.sh ~/data --no-cifar
source .venv/bin/activate
```
`setup_rent.sh` checks/installs python3-venv, git, wget and Python 3.10-3.13; installs the pinned torch build and the
requirements with `-c constraints.txt` (versions compatible with datasets 3.2.0 and torch 2.8); checks CUDA, GPU memory,
RAM and disk; prefetches VGG19 / ResNet-50 / ResNet-18 ImageNet weights, every dataset at its pinned revision, CIFAR-100-C,
the RobustBench checkpoint (`~/data/robustbench_ckpt`, used by run_all.py) and runs `cifar/run_cifar.py --check`.

Copy the two paper checkpoints to the machine: `source_resnet50_hf_224.pt` (sha1 5cea7ab58893...) and
`source_resnet18_resisc45_224.pt` (sha1 8142a42d3495...). They are verified, never retrained. Copy the research code
(`rsltta*.py`, `modal_decisive.py`) to `~/research_code` for the equivalence tests (or pass `--no-research-equivalence`).

**1. Attended pre-flight on the 4090 (do not skip):** run the prep phase while watching it; fix anything it reports.
```
python run_all.py --machine 4090 --ckpt ~/ck/source_resnet50_hf_224.pt --ckpt18 ~/ck/source_resnet18_resisc45_224.pt \
      --out ~/results --cifar-data ~/data --research-dir ~/research_code --only prep
```
It ends with `a100_kit.zip` in `~/results` (class moments and CASTER statistics of R50, pool metadata, checkpoint pins,
torch build, code hash of every method family, class-moment / CASTER code hashes, git commit).

**2. RTX 4090, unattended.** The driver runs in its own process group (`setsid`); start the terminator after the
driver's `HEARTBEAT` exists (it is written when the driver starts; the terminator also waits for a fresh one):
```
rm -f ~/results/HEARTBEAT
setsid nohup python run_all.py --machine 4090 --ckpt ~/ck/source_resnet50_hf_224.pt --ckpt18 ~/ck/source_resnet18_resisc45_224.pt \
      --out ~/results --cifar-data ~/data --research-dir ~/research_code > ~/results.log 2>&1 < /dev/null &
until [ -f ~/results/HEARTBEAT ]; do sleep 10; done
LACTTA_UPLOAD_CMD='rclone copy "$RESULTS_ZIP" remote:lac/' LACTTA_TERMINATE_CMD='<provider CLI that destroys this machine>' \
LACTTA_MAX_HOURS=130 setsid nohup bash scripts/self_terminate.sh ~/results 4090 > ~/self_terminate.log 2>&1 < /dev/null &
```
`LACTTA_MAX_HOURS` must be >= 130 (about 71 h of planned GPU work plus prep, CIFAR, waiting for the A100 and retries).

**3. A100 (short session, as soon as the kit exists; 80 GB: two jobs at a time, 40 GB: one):**
```
rm -f ~/results_a100/HEARTBEAT
setsid nohup python run_all.py --machine a100 --ckpt ~/ck/source_resnet50_hf_224.pt --kit ~/a100_kit.zip --out ~/results_a100 \
      --min-disk-gb 60 > ~/a100.log 2>&1 < /dev/null &
until [ -f ~/results_a100/HEARTBEAT ]; do sleep 10; done
LACTTA_UPLOAD_CMD='rclone copy "$RESULTS_ZIP" remote:lac/' LACTTA_TERMINATE_CMD='<provider CLI>' LACTTA_MAX_HOURS=12 \
setsid nohup bash scripts/self_terminate.sh ~/results_a100 a100 > ~/self_terminate.log 2>&1 < /dev/null &
```
The A100 compares itself with the kit before anything runs (torch build, every family code hash, class-moment and CASTER
code hashes, git commit; `LACTTA_KIT_ALLOW_COMMIT_MISMATCH=1` accepts another commit with identical code hashes) and
refuses on a mismatch. Put `results_a100.zip` into `~/results/inbox/` of the 4090 (by hand, or set `LACTTA_FETCH_CMD`,
e.g. `rclone copy remote:lac/results_a100.zip .`, which the driver runs in the inbox before each look). The 4090 imports
exactly the planned big jobs after verifying each run, before the selection, before final-selected and in the finisher.
The selection waits for the A100 validation runs (`--wait-import-hours`, default 12) while the selected jobs of the other
families run; after that, the missing big validation runs are tried on the 4090, alone (risk of out-of-memory; TRIBE stays
blocked if they fail). Without an A100, `--run-big-here` runs all big jobs alone on the 4090.

If TRIBE's selection is not the default, its selected big jobs are listed as pending in `STATUS.md`; run a second A100
session with `--selection <copy of the 4090's runs/selection.json>` (any file name) added to the A100 command.

**Terminator** (`scripts/self_terminate.sh`): accepts only a `DONE` written after it started; uploads the results zip AND
`ckpts_<machine>.zip` (one `LACTTA_UPLOAD_CMD` call per file, `$RESULTS_ZIP` = the file); terminates only if the exit
code is 0, or with `LACTTA_TERMINATE_ON_FAILURE=1`, or when its own budget (`LACTTA_MAX_HOURS`) stopped the run;
otherwise it logs loudly, writes `KEPT_RUNNING` and leaves the machine running. If the driver's heartbeat goes stale, or
the budget's grace time (`LACTTA_GRACE_MIN`) passes, it kills the driver's process group (and any leftover CIFAR /
analysis / bench / prep process) and runs the finisher. Never set `LACTTA_TERMINATE_WITHOUT_UPLOAD=1` unless the results
are copied otherwise.

**Stopping and resuming:** `touch ~/results/STOP` (or `--deadline HH:MM`, `--budget-hours H`) stops new jobs. The same
command resumes: finished runs are verified and kept, crashed claims are taken over, a `STOP` left from before is moved to
`STOP.previous` (loud message), the deadline file is rewritten, and given-up jobs get their attempts back
(`--no-retry-failed` keeps them given up). Restart the terminator together with the driver.
Attempts: a job's attempt is recorded before it runs (a job that kills its worker counts); infrastructure errors
(Context creation, dataset hub, disk) are retried with backoff and not counted; out-of-memory failures (CUDA / cuDNN /
cuBLAS allocation) and every last attempt run alone on the GPU. Exit codes: 0 complete, 3 planned work or a phase not
done, 4 selection refused or incomplete. `python run_all.py --out ~/results --finish-only [--import results_a100.zip]`
re-runs the finisher.

## Producer outputs read by the tables

* `refcheck/` — `run.py --refcheck --role {R50,R18,IABN,RECAL} --ckpt <pinned checkpoint> --out <results>` (prep). Files: `refcheck/<arch>-<role>.json` (`resnet50-R50`, `resnet18-R18`, `resnet50-IABN`, `resnet50-RECAL`) plus `_layers.csv`; the strict table build needs all four.
* `equivalence.json` — the maximal absolute differences printed by the equivalence tests (prep, 4090), format
  `{test_name: {method: max_abs_diff}}`, e.g. `{"equivalence_extra_baselines": {"tent": 1.2e-07, ...}}`; test names are
  the file stems (`equivalence_official_baselines`, `test_baselines_aug`, `equivalence_research_code`,
  `equivalence_extra_baselines`, `equivalence_roid_rotta`); a method is the text before the first `:` of the printed
  line; a second value on the same line is `<method> [<quantity>]` (e.g. TRIBE's parameter difference). Logs:
  `logs/equivalence_<test>.log`. A failing equivalence test stops the prep.
* `audit/` — the audit phase (see above).
* `smoke/SMOKE.json` — per family and stream: precision (`amp` or `fp32-fallback`), peak memory, time per image.

## Tables and figures (local, CPU)
```
python paper_tools/merge_results.py merged results_4090.zip            # optional: re-verify and re-summarize from the run files
python paper_tools/make_tables.py merged paper_out                      # every table + fig_time.pdf, fig_sweep.pdf
python scripts/render_corruptions.py --cache <cache> --out paper_out/fig_corruptions.png
```
`make_tables.py` fails if any required cell is missing (n = 3 seeds, status ok/nonfinite, one checkpoint per
architecture); `--allow-incomplete` writes `\pend` and lists the gaps in `MISSING.md`. Non-finite runs (d) and float32
reruns (f) are marked in the cells and explained in the caption. Outputs go to a new folder only.

## Tests (CPU)
```
python tests/test_units.py
python tests/test_pipeline_plan.py       # plan dry run: counts, GPU-hours, big jobs, reconciliation with the inventory
python tests/test_pipeline_driver.py     # selection rule (per family, LAC fixed), attempts / retries, restart, phases, finish, kit
python tests/test_pipeline_tables.py     # all tables from synthetic results; no static number
python tests/test_r2orch_terminate.py    # self_terminate.sh with a fake driver (needs bash)
python tests/test_r2_roid_official.py    # ROID vs. a reference transcribed from the official update function
python tests/test_r3_baselines_official.py   # ReservoirTTA, SAR, EATA vs. the official code vendored in the test
```
`test_r3_baselines_official.py` is not in the driver's prep test list. Its log for the released code is in
`results/checks/`.

## Audits
`audit/baseline_audit.md`, `audit/grad_audit.py`, `audit/bbn_audit.py`, `audit/caster_controls.py`.
