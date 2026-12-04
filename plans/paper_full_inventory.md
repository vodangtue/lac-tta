# Paper-wide experiment inventory for a single-pass full rerun (neuro_lac.tex)

Generated 2026-12-01 from `handover/paper_neuro/neuro_lac.tex` and every `\input` file, `ops/make_tables.py`,
`build_main.py`, `make_cost.py`, `make_figures.py`, `names.py`, `handover/research_code/research_code/make_r3_esi.py`,
`run.py`, `suite.py`, `run_all.py`, `bench.py`, `analysis.py`, `cifar/run_cifar.py`, `train_iabn.py`, `lac/streams.py`,
`audit/*`, and the current database `results_remote/merged5`. Companion file: `plans/paper_full_jobs.csv`, with one row per
run, de-duplicated, and `block` set to the first block below that needs the run.

> **Decisions for the rerun (2026-12-01), implemented in suite.py / scripts/make_plan.py (generated plan: plans/paper_full/):**
> the domain-memory variant `lac_mem` is dropped (all its rows); RoTTA stays official (its optimizer grid is dropped);
> seeds 0-2 for every table cell (V-fix seeds 1-2 added for tab_2x2; validation keeps the seed-0 / V-real seeds 0-2 protocol);
> one selection rule for every family (`suite.RULE`); LAC candidates that the code cannot express are recorded in
> `suite.TUNE_DROPPED`; the IABN source is retrained by train_iabn.py and the BN-recalibrated checkpoint is built once and
> pinned. Spec strings in the generated plan are canonical (`run.canonical_spec`: options sorted).

## 0. Conventions

* **Target.** Seeds 0, 1 and 2 for every method on every stream it appears on. Exceptions:
  * Validation selection follows the paper's rule: V-iid, V-sort64, V-sort16 and V-fix with seed 0, and V-real with seeds 0-2. Seeds 1 and 2 on V1L/V3/V4/V5 are an optional block, `OPT-val-seeds12`.
  * Single-seed diagnostics are flagged in their tables.
* **Checkpoints.** The `ckpt` column uses these labels:

  | Label | Checkpoint |
  |---|---|
  | `R50:5cea7ab58893` | paper ResNet-50, `source_resnet50_hf_224.pt` |
  | `R18:8142a42d3495` | ResNet-18, `source_resnet18_resisc45_224.pt` |
  | `IABN-R50:7fcc567273b0` | ResNet-50 fine-tuned with IABN by `train_iabn.py`; used only for NOTE |
  | `RECAL(...)` | R50 with its BN running statistics re-estimated on the 18,900 clean training images (`run.Context(source="recal")`, `recalibrate_bn`) |
  | CIFAR | RobustBench Hendrycks2020AugMix ResNeXt-29, used inside the official UniTTA code (commit c41bce75) |

* **Tool.** Every RESISC run uses `run.py` (`run.run_one`, also called through `suite.py` and `run_all.py`). CIFAR runs use `cifar/run_cifar.py`.
* **Stream ids.** S-iid=S1, S-sort64=S3, S-sort16=S4, Fix-iid=D1, Fix-sort64=D2, Few-iid=D3, Swap-iid/-sort64/-sort16=D4-i/D4-s64/D4-s16, X-iid/-sort64/-sort16=X1/X3/X4, H-*=H1/H3/H4, V-iid/-sort64/-sort16/-fix/-real=V1L/V3/V4/V5/RV, XC-iid/dir0.3/dir0.1/dir0.01/sorted, C1-C4. TEST12 = S1 S3 S4 D1 D2 D3 D4-i D4-s64 D4-s16 X1 X3 X4.
* **Selected configurations** are those of the current paper. If the rerun selects a different configuration, every non-validation row of that family is replaced (see 5.4):

  | Family | Selected spec |
  |---|---|
  | TRIBE | `tribe` |
  | CASTER | `caster` |
  | UniTTA (UniTTA†) | `unitta:gamma=0` |
  | LAME | `lame:affinity=knn,knn=3` |
  | TENT, EATA, SAR, ROID, ReservoirTTA | default spec (SGD 1e-4) |
  | RoTTA | `rotta` (official Adam 1e-3) |
  | LAC | `lac` (frozen) |
  | LAC memory variant | `lac_mem` (w=0.75) |

* **Spec names.** `lac:alpha=...` is κ. If the parameter is renamed to `kappa`, the spec strings change: `lac:kappa=16`.

---

## 1. Per-table / per-figure inventory

### 1.1 Validation selection: tab_selection, tab_val, app_chrono, LAME paragraph of Sec. 5.2 (block `tab_selection+tab_val (VAL-SEL)`)

Each candidate is run on V1L, V3, V4 and V5 with seed 0, and on RV with seeds 0, 1 and 2. That is 7 runs and 185,200 images per candidate. All runs use R50 and `run.py`. The selection itself is `suite.select` for TUNE. LAME uses the inline rule in `make_tables.py`. The other families need a selection step to be added (see gap G7).

| Family (paper item) | Candidates, default first | Source of the list |
|---|---|---|
| TRIBE (lr) | `tribe`, `tribe:lr=0.0005`, `tribe:lr=0.0001` | suite.TUNE, tab_selection |
| CASTER (τ) | `caster`, `caster:tau=0.5`, `caster:tau=1.5` | suite.TUNE, tab_selection |
| UniTTA (γ) | `unitta`, `unitta:gamma=0.05`, `unitta:gamma=0` | suite.TUNE, tab_selection |
| LAME (affinity/k) | `lame`, `lame:knn=3`, `lame:affinity=knn,knn=5`, `lame:affinity=knn,knn=3`, `lame:affinity=knn,knn=1` | make_tables.py LC, tab_selection. The text quotes RBF errors on V-iid/V-fix of 89.5/97.8 and means of 60.4 → 43.7 |
| TENT, EATA (optimizer) | default (SGD 1e-4), `:opt=sgd,lr=0.00025`, `:opt=sgd,lr=0.001`, `:opt=adam,lr=0.0001`, `:opt=adam,lr=0.001` | research `PROFILES` (modal_decisive.py / rsltta_decisive.py) |
| SAR (lr, SGD only) | `sar`, `sar:lr=0.00025`, `sar:lr=0.001` | SAR keeps SGD as the SAM base optimizer, so the Adam profiles collapse to lr |
| ROID, ReservoirTTA (optimizer) | default (SGD 1e-4) plus the same 4 profiles as TENT | research PROFILES (`roid@…`, `res_roid@…`) |
| RoTTA (optimizer) | `rotta` (Adam 1e-3, official), `:opt=adam,lr=0.0001`, `:opt=sgd,lr=0.0001`, `:opt=sgd,lr=0.00025`, `:opt=sgd,lr=0.001` | **proposed**. The paper rule ("for gradient-based baselines the optimizer is selected") also covers RoTTA, but tab_baselines lists it as "official". Drop these if RoTTA stays official (G9) |
| LAC: running proportions (a_max=2) | `lac` (mean), `lac:state_p=em`, `lac:state_p=uniform` | app_chrono step 1 |
| LAC: running clip a_max | `lac:amax=1.5`, `lac` (2), `lac:amax=3`, `lac:amax=4` | tab_sens, tab_const |
| LAC: EM state with a_max=4 (rejected variant) | `lac:state_p=em,amax=4` | app_chrono: V-fix 88.4 audited. tab_2x2 V-fix column |
| LAC: output code | `lac:out_p=state` (no output code), `lac:out_p=mean`, `lac:out_p=uniform`, `lac` (EM, κ=4) | app_chrono step 2 (25.6 vs 28.8 in the development run with memory) |
| LAC: κ | `lac` (κ=4), `lac:alpha=16` | research LAC6_GRID (a4 vs a16). **Other values unknown** (G4) |
| LAC: output a_max | `lac` (4), `lac:amax_out=2` | **placeholder**. The paper says it was "selected on validation with κ", but only 4 ever appears in the research code (G4) |
| LAC: w | `lac:w=0.75`, `lac` (1), `lac:w=0.5` | app_chrono step 3 (w=1 better by 0.31), tab_val, tab_sens |
| LAC: prior correction | `lac`, `lac:prior=0` | tab_const, tab_abl |
| LAC memory (tab_val row 3, app_memory) | `lac_mem` (w=0.75), `lac_mem:w=1` | tab_val and the app_memory claim "at equal w the memory variant is still not better" |

Run counts: 59 candidates × 7 = 413 runs (10.9 M images, 10.6 A100-h).

Not selected (official or fixed configurations): Source, BN-Adapt, α-BN (α=0.1), UnMix-TNS (K=16), Balanced BN (`bbn_v5`), MemBN, UniTTA-BDN, NOTE.

### 1.2 Main results: tab_lac_main (tab:mainfull), tab_main_short (tab:main), tab_seeds, abstract, Sec. 5.2 text, Limitations, tab_cost "Error" columns (block `tab_lac_main (MAIN)`)

| Item | Runs |
|---|---|
| 19 rows × TEST12 × seeds 0-2, R50, run.py | `source`, `bn`, `alpha_bn`, `tent`, `eata`, `sar`, `roid`, `reservoirtta`, `rotta`, `unmix`, `lame:affinity=knn,knn=3`, `bbn_v5` (row "Balanced BN"), `membn`, `unitta_bdn`, `unitta` (row "UniTTA (BDN+COFA)*"), `unitta:gamma=0` (UniTTA†), `tribe`, `caster`, `lac` |
| tab_main_short | subset of the rows above (Source, BN-Adapt, α-BN, ROID, Balanced BN, MemBN, UniTTA-BDN, UniTTA†, TRIBE, CASTER, LAC). No extra runs |
| tab_seeds (S3, S4, D4-s64, D4-s16) | lac, unitta:gamma=0, unitta_bdn, tribe, caster, membn. No extra runs |
| Text: 83.5 vs 56.8, "9.6–17.0 points", 51.9 vs 4.2, "BN-Adapt 7–11 points better", LAME 46.9, abstract 30.9 → 23.2 | derived from these runs |
| tab_cost error columns (X3, X4) | means of these runs. NOTE's error comes from the IABN runs (1.6) |

684 runs (35.2 M images, 37.4 A100-h). The caption sentence "Seeds: … otherwise seed 0" must be changed to "three seeds everywhere".

The generator is `build_main.py`. Today it patches a static table. After the rerun the whole table should be generated from summary.csv (G12).

### 1.3 Ablation: tab_abl and Sec. 5.7 text (block `tab_abl`)

| Column | Spec | Streams | Seeds |
|---|---|---|---|
| LAC (final) | `lac` | TEST12 | 0-2 (MAIN) |
| − prior correction | `lac:prior=0` | TEST12 | 0-2 (paper: seed 0 synthetic, 3 seeds X) |
| − output code from EM | `lac:out_p=state` | TEST12 | 0-2 |
| uniform p | `lac:state_p=uniform,out_p=state` | TEST12 | 0-2 |
| + domain memory and router (w=0.75) | `lac_mem` | TEST12 | 0-2 |

Numbers matched against merged5: `-prior` = `lac:prior=0`, `-output code` = `lac:out_p=state`, `uniform p` = `lac:state_p=uniform,out_p=state`.

144 new runs. The table is static and was built from research-code runs (G11).

### 1.4 tab_2x2 and fig_time (block `tab_2x2`)

| Item | Specs | Streams / seeds |
|---|---|---|
| tab_2x2 rows | `lac`, `lac:state_p=em`, `lac:amax=4`, `lac:state_p=em,amax=4` | D1, S3, S4, D4-s16, X1, X3, X4 × seeds 0-2 (paper: seed 0 except X). V5 seed 0 is in VAL-SEL; V5 seeds 1-2 are in OPT-val-seeds12 |
| fig_time (seed 0, rolling window of 1,280 images) | D1: `lac`, `lac:state_p=em`. S4: `lac`, `lac:amax=4`, `bn`, `unitta:gamma=0`. D2: `lac`, `ema_bn`, `unitta:gamma=0`, `tribe` | seed 0 by design (single trajectory). The runs exist in MAIN, 2x2 and controls |

The generator of tab_2x2 is `research_code/make_r3_esi.py`, which is not in the release repo and has hard-coded paths of the development machine (G12). The figure generator is `make_figures.py`.

### 1.5 tab_sens (block `tab_sens`)

`lac:w=0.75`, `lac:w=0.5`, `lac:amax=1.5`, `lac:amax=3`, `lac:amax=4` on S3, S4, D4-s64, X1, X3, X4 × seeds 0-2. The paper used seed 0 development runs. Reference row: `lac`.

75 new runs. The table is static (development research-code runs); a rerun replaces its values (G11).

### 1.6 Label-correlation sweep: tab_sweep, fig_sweep, tab_sweepstats, Sec. 5.3 text (block `tab_sweep+fig_sweep`)

* Runs: `lac`, `bn`, `unitta:gamma=0`, `lame:affinity=knn,knn=3` and `tribe` on XC-iid, XC-dir0.3, XC-dir0.1, XC-dir0.01 and XC-sorted × seeds 0-2. R50, run.py. 75 runs.
* tab_sweepstats is not a run. It calls `lac.streams.label_stats` on the XC pool labels for seeds 0-2 and writes `sweep_label_stats.json`. **No script in the repo writes this file** (G6).
* Text numbers (16.6 → 2.5 effective classes, 24 → 73 %, 19-21 %, LAME 9.3-12.5 points) are derived from these runs.

### 1.7 Held-out datasets: tab_heldout and Sec. 5.4 text (block `tab_heldout`)

| Backbone | Specs | Streams / seeds |
|---|---|---|
| R50 | `source`, `source_ref`, `bn`, `unitta_bdn`, `unitta`, `unitta:gamma=0`, `tribe`, `caster`, `lame:affinity=knn,knn=3`, `caster:gate=0`, `lac` | H1, H3, H4 × 0-2 |
| R18 | the same 11 specs | H1, H3, H4 × 0-2. **Extension**: UniTTA† and LAME were "run with ResNet-50 only" (shown as "--"). They are added for fairness (18 runs) |

198 runs. The table is static (hand-made). The values match the merged5 lac-tta runs.

### 1.8 Second backbone: tab_r18 and Sec. 5.4 text (block `tab_r18`)

`source`, `bn`, `unitta_bdn`, `unitta`, `tribe`, `caster` and `lac` on X1, X3, X4, S1, S3, S4, D3 and D4-s16 × seeds 0-2 (paper: X 3 seeds, synthetic seed 0). R18 checkpoint, run.py. 168 runs. The table is static.

### 1.9 NOTE: tab_note, Sec. 5.2 NOTE paragraph, tab_cost NOTE error (block `tab_note`)

* `note` with the IABN-R50 source on D2, S4, X3 and X4 × 0-2. X4 is added for the tab_cost X-sort16 cell, which is "--" today.
* `note` with the R50 source (IABN inserted at test time) on D2, S4 and X3 × 0-2. The S4 cell is "∘ not run" today.
* The LAC, UniTTA† and TRIBE rows come from MAIN.
* Prerequisite: the IABN checkpoint, from `train_iabn.py` (6 epochs; clean accuracy 91.3 %). Reuse 7fcc567273b0. Retraining changes the hash and all NOTE-IABN numbers.
* Optional block `OPT-note-iabn-all12` runs NOTE-IABN on all of TEST12 (24 more runs, 4.2 h). It would make NOTE a full row of the main table.

### 1.10 tab_controls and Sec. 5.6 Controls text (block `tab_controls`)

`lac_oracle:oracle=both`, `ema_bn` and `ema_bn:prior=1` on D2, S4 and X3 × seeds 0-2 (paper: seed 0; the table shows seed 0). LAC seed 0 comes from MAIN. Text: 17.9 → 2.2, EMA-BN 54.7.

### 1.11 tab_mechlog (block `tab_mechlog`)

`lac_log` on D2, S4 and X3. The table is **seed 0 by design**: `make_tables.py` reads only `*__lac_log__seed0.csv`. Proposed: seeds 0-2 (cheap, 1.4 h). Report seed 0 or the mean over seeds.

### 1.12 tab_mech and Sec. 5.6 text: no stream runs

* `analysis.py --arch resnet50 --ckpt R50` and `analysis.py --arch resnet18 --ckpt R18` produce `affine_residual.csv` (clean plus 10 test corruptions, RESISC45 test pool) and `code_spread.csv` (4 domains, bs 64/16, 60 batches, `seed=0` hard-coded).
* The table is built by `research_code/make_r3_esi.py` (not in the repo), including the "removed" column.
* **Single seed by design.** Proposed: seeds 0-2. This needs a `--seed` argument in `analysis.py` (G8). Cost about 0.2 A100-h per arch per seed.

### 1.13 BN recalibration: tab_recal, app_recal, Limitations text (block `tab_recal`)

* `source`, `source_ref`, `bn`, `lac`, `unitta:gamma=0` and `membn` on V3 and RV, with both the R50 and the RECAL checkpoints. The paper uses V3 seed 0 and RV seeds 0-2; the target is V3 seeds 0-2 too. 64 new runs; the R50 V3 seed 0 / RV runs of lac and unitta:gamma=0 are shared with VAL-SEL.
* `suite.jobs_recal` also schedules `unitta_bdn` and `tribe`, which the paper does not show. They are not included.
* Prerequisite, not a run: build the RECAL checkpoint once (`recalibrate_bn`) and freeze its hash. merged5 holds **two different recal hashes**, a0f0e6e7514d and 2fed43bebfe3 (G10).
* Not runs: `run.reference_check` for R50 and RECAL. It gives the clean accuracy 94.5/94.3, source_ref 13.9 → 91.7 % and the median variance ratio of about 1.6. reference_check uses only the first 2,000 clean test images (G13).

### 1.14 Domain memory: app_memory, Sec. 5.8 text (block `app_memory`; the `lac_mem` runs are in tab_abl and VAL-SEL)

| Item | Specs | Streams / seeds |
|---|---|---|
| test mean 23.8 vs 23.2, "worse by 3.5 on Swap-sort16", err_return "10 of 12 streams" | `lac_mem` (w=0.75) | TEST12 × 0-2 (block tab_abl) |
| "at equal w still not better" | `lac_mem:w=1` | TEST12 × 0-2 (here) and validation (VAL-SEL) |
| oracle routing 14.5 / 14.0 / 13.9 on S3 / D4-s64 / X3; "small gain on batch-16" | `lac_mem:oracle=1` | S3, S4, D4-s64, D4-s16, X1, X3, X4 × 0-2 (the tab_router streams plus D4-s16) |
| router analysis on S4: 54 slots, 53 % off-slot, 2-batch delay | from the `lac_mem` S4 logs | needs slot logging in the port (G2) |

`tab_router.tex` (C0R0/C1R0/C0R1/C1R1) is **not** `\input` in the paper. Its C1R0 and C0R1 diagnostics are therefore not planned.

### 1.15 Cost: tab_cost and Sec. 5.9 text (not a stream run)

* Command: `bench.py --ckpt R50 --methods source bn alpha_bn membn caster unitta_bdn unitta:gamma=0 note tribe lame:affinity=knn,knn=3 lac`.
* Run it alone on one dedicated A100 80 GB, on X3 and X4, with 10 warm-up batches, 5 repeats and 30 batches.
* `bench.default_methods` lacks LAME, so `--methods` must be passed explicitly (G14).
* About 0.3 GPU-h.
* `make_cost.py` takes the errors from MAIN and NOTE-IABN.

### 1.16 CIFAR-100-C: tab_cifar and Sec. 5.5 text (block `tab_cifar`)

`cifar/run_cifar.py --scen C1 C2 C3 C4 --methods lac bn unitta lame tribe source --seeds 0 1 2` gives 72 runs, about 4 GPU-h in total. Seeds map to SEED = 425 + k. `CIFAR_PROFILE["full"]` also has `note` and `caster`, which the paper does not show; they are not included.

### 1.17 Other figures and static items

| Item | Provenance | Action |
|---|---|---|
| fig_theory.png | analytical (Eqs. 2-3) | no runs; keep |
| fig_corruptions.png | rendering of `lac/corruptions.py` at severity 5 | no runs. The script is not in the repo (G15) |
| fig_concept, fig_method (TikZ), Algorithm 1, tab_const, tab_corr | text / constants in `lac/method.py` and `lac/corruptions.py` | verify against the code |
| tab_streams | static; must agree with `lac/streams.py` (sizes, batch, visits × rounds) | verify; no runs |
| tab_baselines check column (3e-8, "0 (12 batches)") | `tests/equivalence_official_baselines.py`, `tests/equivalence_extra_baselines.py`, `tests/equivalence_research_code.py` (CPU) | rerun the tests. ROID, RoTTA and ReservoirTTA have "--" (no check) |
| app_audit | `audit/grad_audit.py --streams S4 X3 --batches 60` (TENT/EATA/SAR updates, acceptance 0 % / 1.9 %, 99.8-100 % agreement), `audit/bbn_audit.py` (S1, 150 batches), `audit/caster_controls.py` (CPU, synthetic) | about 0.2 GPU-h; rerun after the main runs with the selected optimizer profile |
| Clean accuracies 94.5 % (R50), 93.6 % (R18), 91.3 % (IABN) | training logs / `D.evaluate` on the RESISC45 test split | not runs if the checkpoints are reused |

---

## 2. Master job list (de-duplicated; `plans/paper_full_jobs.csv`)

### 2.1 Totals

* **Required:**
  * 1,998 `run.py` runs; 79,478,600 images; **80.9 A100 GPU-h**.
  * Plus 72 CIFAR runs, about 4 GPU-h.
  * Plus non-run tools, about 1.5 GPU-h (bench, analysis × 2 archs × 3 seeds, audits, recal checkpoint, reference_check, sweep label stats).
  * **Total ≈ 86 A100 GPU-h.**
* **Optional:** 492 runs, 18.0 M images, 20.4 GPU-h.
  * `OPT-val-seeds12`: 468 runs, 16.2 h.
  * `OPT-note-iabn-all12`: 24 runs, 4.2 h.
  * With the optional blocks the total is **≈ 107 GPU-h**.
* Reuse: 854 of the 1,998 required rows already exist in merged5 with identical identity (stream, spec, seed, arch, checkpoint). A "single-pass full rerun" ignores them. They can serve as a cross-check, because runs are deterministic up to cuDNN and AMP noise.

### 2.2 By block (required runs, "first block wins")

| Block | Runs | Images | A100-h |
|---|---:|---:|---:|
| tab_selection+tab_val (VAL-SEL) | 413 | 10,926,800 | 10.64 |
| tab_lac_main (MAIN) | 684 | 35,191,800 | 37.35 |
| tab_abl | 144 | 7,408,800 | 7.51 |
| tab_2x2 | 63 | 2,998,800 | 2.67 |
| tab_sens | 75 | 3,818,400 | 3.39 |
| tab_sweep+fig_sweep | 75 | 1,080,000 | 1.60 |
| tab_heldout | 198 | 2,138,400 | 1.73 |
| tab_r18 | 168 | 9,185,400 | 6.16 |
| tab_note | 21 | 909,600 | 2.78 |
| tab_controls | 27 | 1,299,600 | 0.75 |
| tab_mechlog | 9 | 433,200 | 1.44 |
| tab_recal | 64 | 1,146,000 | 0.83 |
| app_memory | 57 | 2,941,800 | 4.09 |
| **Sum** | **1,998** | **79,478,600** | **80.93** |

### 2.3 By method family (required; the R18 rate is assumed to be 0.5 × the R50 rate, as in run_all.py)

| Family | Runs | Images | A100-h |
|---|---:|---:|---:|
| lac (all `lac:*` variants) | 446 | 18,768,600 | 16.06 |
| tribe | 114 | 4,130,400 | 14.27 |
| unitta (incl. `:gamma=*`) | 170 | 6,219,000 | 10.93 |
| lac_mem (incl. `:w=1`, `:oracle=1`) | 107 | 5,164,400 | 7.17 |
| unitta_bdn | 78 | 3,358,800 | 5.16 |
| sar | 57 | 2,407,800 | 3.61 |
| rotta | 71 | 2,778,200 | 3.09 |
| membn | 42 | 1,958,400 | 2.99 |
| bbn_v5 | 36 | 1,852,200 | 2.57 |
| reservoirtta | 71 | 2,778,200 | 2.32 |
| tent | 71 | 2,778,200 | 1.70 |
| roid | 71 | 2,778,200 | 1.54 |
| note (IABN source) | 12 | 476,400 | 1.46 |
| lac_log | 9 | 433,200 | 1.44 |
| note (R50, IABN at test time) | 9 | 433,200 | 1.32 |
| unmix | 36 | 1,852,200 | 1.08 |
| eata | 71 | 2,778,200 | 0.77 |
| lame | 104 | 3,188,600 | 0.61 |
| caster (incl. gate=0, tau) | 117 | 4,108,800 | 0.47 |
| bn | 99 | 3,681,000 | 0.41 |
| lac_oracle | 9 | 433,200 | 0.39 |
| alpha_bn | 36 | 1,852,200 | 0.36 |
| ema_bn | 18 | 866,400 | 0.36 |
| source | 84 | 3,465,000 | 0.31 |
| source_ref | 24 | 300,600 | 0.03 |
| RECAL checkpoint (source, source_ref, bn, lac, unitta:gamma=0, membn × 6 each) | 36 | 637,200 | 0.49 |

### 2.4 By stream (required)

| Stream | Runs | Images | A100-h |
|---|---:|---:|---:|
| S1 | 93 | 9,300,000 | 9.09 |
| S3 | 117 | 11,700,000 | 11.37 |
| S4 | 135 | 13,500,000 | 14.72 |
| D1 | 81 | 2,430,000 | 2.55 |
| D2 | 90 | 2,700,000 | 3.31 |
| D3 | 93 | 3,180,600 | 3.11 |
| D4-i | 72 | 4,320,000 | 4.61 |
| D4-s64 | 90 | 5,400,000 | 5.66 |
| D4-s16 | 105 | 6,300,000 | 6.18 |
| X1 | 117 | 1,684,800 | 1.64 |
| X3 | 135 | 1,944,000 | 2.12 |
| X4 | 120 | 1,728,000 | 1.77 |
| XC-* (5 streams, 15 runs each) | 75 | 1,080,000 | 1.60 |
| H1 / H3 / H4 (66 each) | 198 | 2,138,400 | 1.74 |
| V1L | 59 | 4,130,000 | 4.02 |
| V3 | 93 | 1,953,000 | 1.75 |
| V4 | 59 | 1,239,000 | 1.21 |
| V5 | 59 | 1,770,000 | 1.72 |
| RV | 207 | 2,980,800 | 2.77 |

By architecture: R50 (including the IABN and RECAL checkpoints) 1,731 runs, 74.2 h; R18 267 runs, 6.7 h.

Rates in ms/image on an A100:

| Method | ms | Method | ms | Method | ms |
|---|---:|---|---:|---|---:|
| source | 0.4 | bn | 0.5 | alpha_bn | 0.7 |
| tent | 2.2 | eata | 1.0 | sar | 5.4 |
| unmix | 2.1 | roid | 2 | reservoirtta | 3 |
| rotta | 4 | lame | 0.7 | bbn_v5 | 5 |
| membn | 5.5 | unitta_bdn | 7 | unitta | 7.2 |
| tribe | 15 | caster | 0.5 | lac and variants | 3.2 |
| lac_mem | 5 | note | 11 | lac_log | 12 |
| lac_oracle | 3.2 | ema_bn | 1.5 | source_ref | 0.4 |

---

## 3. GPU-time estimate (A100)

| Part | GPU-h |
|---|---:|
| Required `run.py` runs | 80.9 |
| CIFAR-100-C (72 runs) | ≈ 4 |
| bench.py (dedicated GPU, alone) | ≈ 0.3 |
| analysis.py (R50 + R18, 3 seeds) | ≈ 0.6 |
| audits (grad / bbn; CASTER controls on CPU) | ≈ 0.2 |
| RECAL checkpoint + reference_check + sweep label stats | ≈ 0.2 |
| (train_iabn.py, only if the IABN checkpoint is retrained) | (≈ 0.5) |
| **Required total** | **≈ 86** |
| Optional: validation seeds 1-2 | 16.2 |
| Optional: NOTE-IABN on all TEST12 | 4.2 |
| **With options** | **≈ 107** |

Notes:
* Wall time depends on packing. TRIBE (and NOTE) are "HEAVY" in run_all.py: at most `LACTTA_HEAVY_PER_GPU` per GPU. On 2 × A100 80 GB, 3 TRIBE jobs plus other jobs exceeded 80 GB (ops/a100_run2.sh), so use 2 per 80 GB GPU.
* The critical path is TRIBE (14.3 h) plus the S/D streams of UniTTA.
* Contingency if the selection changes a configuration (5.4): TRIBE lr would add about 13.5 h (all non-validation TRIBE R50/R18 rows). A change for an optimizer-profile family would add about 1-3 h. If UniTTA keeps γ=0 but CASTER or LAME change, under 1 h.

---

## 4. Jobs that need a large GPU (> 24 GB; run on an A100 40/80 GB)

Evidence:
* `suite.MISSING_TRIBE = ["S1","S3","D3","D4-i","D4-s64"]` failed with out-of-memory errors on 16-GB T4 (audit/PROVENANCE.md §3).
* ops/chain.sh: "TRIBE needs ~21 GB on 224-px ResNet-50".
* ops/a100_run2.sh: 3 TRIBE jobs plus others exceeded 80 GB.
* `run_all.HEAVY`: TRIBE and NOTE are "> 12 GB each".
* TRIBE R50 on D1/D2 (30k images) and V3/V5 did fit on T4/24 GB. The long batch-64 RESISC streams did not.
* The validation counterpart is V1L (70k images, batch 64, i.i.d.), which was run on the A100 in the earlier campaign. V3 (21k) and V5 (30k) behave like D1/D2 and are not flagged.

Required (18 jobs, 5.3 A100-h), with `needs_big_gpu=yes` in the CSV:

| Spec | Streams | Seeds | Block |
|---|---|---|---|
| `tribe` | S1, S3, D3, D4-i, D4-s64 | 0, 1, 2 | MAIN |
| `tribe`, `tribe:lr=0.0005`, `tribe:lr=0.0001` | V1L | 0 | VAL-SEL |

Optional (6 jobs): the same three TRIBE specs on V1L with seeds 1 and 2 (`OPT-val-seeds12`).

Recommendations:
* Run *every* R50 TRIBE job, including X/XC/H/S4/D4-s16, on ≥ 24 GB cards with one TRIBE job per card.
* NOTE (11 GB peak in bench) can share a 24 GB card with one light job.
* R18 TRIBE (S1, S3, D3 in tab_r18) ran on T4 before and is not flagged.
* Memory of the ported `rotta`, `reservoirtta` and `lac_mem` is unmeasured. Smoke-test their peak on S1 before scheduling them on small cards.

---

## 5. Gaps

### 5.1 Specs the current run.py cannot produce

* **G1. Not in `make_method`:** `roid`, `rotta`, `reservoirtta`, `lac_mem`, `lac_mem:w=1`, `lac_mem:oracle=1` (being ported). The port must accept `w` and `oracle`. `oracle` is a STR key, so `oracle=1` arrives as the string "1".
* **G2. lac_mem logging.** The router analysis (54 slots / 10 domains, 53 % off-slot batches, decisions two batches late) needs per-batch slot ids and detection times in the `lac_mem` log; `run_one` stores `method.diag` if set. The router's logistic detector was fitted on validation signatures: the `ROUTER` coefficients are in `research_code/rsltta_lac4.py`, and the signatures are in `sigs_outputs.zip`. The port must ship these coefficients or a refit step.
* **G3. Optimizer profiles cannot be parsed.** `parse_spec` has no `opt` in `STR_KEYS`, so `tent:opt=adam,lr=0.001` fails (`float('adam')`). Add `opt` to STR_KEYS. `SAR` has no `opt` argument (SGD only). Whether ROID/ReservoirTTA/RoTTA ports take `opt`/`lr` is unknown.
* **G4. LAC design grid only partly determinable.**
  * κ: only {4, 16} are known (LAC6_GRID).
  * The output-code mixing weight (`tr30` vs `tr100`, i.e. output step 0.3 vs 1) is not expressible: the output pass uses η=1, hard-coded.
  * A separate κ for EM in the *state* pass (LAC5 grid: 16, 64) is not expressible, because one `alpha` serves both passes.
  * Output a_max: no candidate other than 4 exists anywhere. `lac:amax_out=2` is a placeholder, and the claim "selected on validation with κ" has no record.
  * The chronological numbers (25.6 vs 28.8; V-fix 85.9 in development) come from memory-era `lac4-*` runs with the router. A single-code rerun reproduces the decisions but not these numbers. The 88.4 (`lac:state_p=em,amax=4`, V5 seed 0) is reproducible.
  * The selection order is sequential in the paper. If the rerun runs one joint grid, the app_chrono text must say so.

### 5.2 Static tables / numbers with unclear or non-repo provenance

* **G5.** tab_heldout, tab_r18, tab_abl, tab_2x2, tab_sens, tab_val, tab_mech, tab_streams and tab_baselines are static. tab_lac_main is partly static: the rows for Source, BN-Adapt, α-BN, TENT, EATA, SAR, ROID, ReservoirTTA, RoTTA, UnMix-TNS and some MemBN/UniTTA-BDN cells are research-code per-seed aggregates with mixed seeds and no per-batch logs (PROVENANCE §5).
* **G6.** No script writes `sweep_label_stats.json` (tab_sweepstats, fig_sweep x-axis). Add a small script: `lac.streams.label_stats(STREAMS[s], labels, seed, dom)` for XC-*, seeds 0-2, mean.
* **G7.** Selection for LAME, the optimizer profiles, RoTTA and the LAC grid is not in `suite.TUNE`/`suite.select`. LAME is selected ad hoc in make_tables.py; the others were selected in research code with a different rule (V1/V3/V4 seed 0, no margin). Extend TUNE so one fail-closed selection covers every family.
* **G8.** `analysis.py` has a fixed `seed=0` and no CLI flag (needed for 3 seeds). The tab_mech "removed" column is computed only in `research_code/make_r3_esi.py`.
* **G9.** Paper inconsistencies to resolve before the rerun:
  * tab_baselines gives UnMix-TNS an optimizer "SGD 1e-4 (validation)", but UnMix-TNS has no optimizer.
  * RoTTA is listed as "official", contrary to the selection rule.
  * The tab_lac_main caption and tab_abl caption describe the old seed counts.
* **G10.** The RECAL checkpoint is not bit-reproducible: merged5 has two recal hashes, a0f0e6e7514d and 2fed43bebfe3. Build it once, then pin and record the hash for all 36 RECAL runs.
* **G11.** tab_abl (memory column: which research variant, LAC-Mem v5/v6/autovnc, is unclear), tab_sens and tab_val are development or research-code values. The rerun replaces them, and the app_chrono / tab_sens captions about "development runs" must be updated.
* **G12.** No generator in `paper_tools` for tab_heldout, tab_r18, tab_abl, tab_2x2, tab_sens, tab_val, tab_mech, or tab_lac_main from scratch. `build_main.py` only patches the static table. `make_r3_esi.py` lives outside the repo, with hard-coded paths.
* **G13.** Clean accuracies: 94.5/93.6/91.3 % come from training logs (full test split). `run.reference_check` measures only the first 2,000 clean test images (source_ref 13.9 % → 91.7 %; recal 94.3 %). Use one tool on the full test split for every quoted clean accuracy.
* **G14.** `bench.default_methods` omits LAME. tab_cost needs explicit `--methods` (eleven methods, including `lame:affinity=knn,knn=3`).
* **G15.** No repo script renders fig_corruptions.png.
* **G16.** `tab_router.tex` exists but is not `\input`. Only its C1R1 oracle numbers (14.5/14.0/13.9) are quoted (covered by `lac_mem:oracle=1`). C1R0/C0R1 are not planned.

### 5.3 Design choices made in this inventory (check before launching)

* Fairness extensions beyond the paper:
  * 3 seeds on the synthetic streams of tab_abl, tab_2x2, tab_sens, tab_r18, tab_controls and tab_mechlog, and on V3 in tab_recal.
  * UniTTA† and LAME added for ResNet-18 on H (tab_heldout).
  * NOTE-IABN on X4 (tab_cost).
  * `lac_mem:w=1` on TEST12 and validation.
  * `lac_mem:oracle=1` on 7 streams.
  * A RoTTA optimizer grid.
* Single-seed by design: fig_time (seed-0 trajectories), tab_mechlog (seed 0 shown; seeds 1-2 added), tab_mech (analysis seed 0; 3 seeds proposed), bench (5 repeats, not seeds).

### 5.4 Selection contingency

Every non-validation row uses the *currently selected* spec. If the rerun selects another configuration, replace the spec in all its rows and keep the default rows that the paper also shows (UniTTA default, TRIBE*, CASTER* rows). The extra cost is listed in Section 3.
