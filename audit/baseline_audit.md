# Baseline audit (final submission phase, 2026-11-30)

Scope: checklist item 1 (Balanced BN, TENT, EATA, SAR, CASTER), plus the provenance of every baseline in the paper.
All numbers below come from the files named in each section; nothing is estimated.

## Provenance and equivalence

| Method | Source of the implementation | Check | Tolerance / result |
|---|---|---|---|
| UniTTA, UniTTA-BDN | official code, github.com/LeapLabTHU/UniTTA (commit c41bce75), ported in `lac/baselines.py` | `tests/equivalence_official_baselines.py` (2026-12-01): random ResNet-18, CPU, float32, 34 batches incl. recurring synthetic domains; gamma 0.1 / 0; MAX_DOMAINS 32 and 4 | max abs. diff in log-probability 0 in all five configurations; identical number of domains after every batch (4-5 expansions with MAX_DOMAINS 32; 7 expansions and 5 prunings with MAX_DOMAINS 4) |
| TRIBE | official code (TRIBE as shipped in the UniTTA repository, `core/adapter/tribe.py`), ported in `lac/baselines.py` (V5 balanced BN, teacher/student/anchor) | `tests/equivalence_official_baselines.py`: real H0 = 0.2, the official `get_tta_transforms` in both, 24 batches, 2 seeds, 3 batches with an empty entropy mask per seed | max abs. diff 0 in log-probability and 0 in the BN affine parameters after every batch |
| Balanced BN (corrected row, `bbn_v5`) | official TRIBE_BBN adapter (`core/adapter/tribe_bbn.py`), ported in `lac/bbn_v5.py` | `tests/equivalence_official_baselines.py`: K = 6 (gamma 0) and K = 12 (gamma 0.1), 34 batches | max abs. diff 0 |
| strong augmentation (TRIBE, RoTTA: default; ROID, ReservoirTTA: reflect, no blur/noise) | official `get_tta_transforms` (UniTTA `core/utils/custom_transforms.py`; test-time-adaptation `augmentations/transforms_cotta.py` for the ROID variant), copied as `lac.baselines.strong_aug` | `tests/test_baselines_aug.py`: same torch random state; n = 32, 64, 224; parameters drawn over 3000 draws; ROID variant vs. a reference built from the official classes; which variant each class calls | outputs identical (diff 0), random state consumed identically, drawn parameters identical; ROID variant: reflect padding, 0 blur calls, no noise; ROID calls (reflect, cotta_augs=False), RoTTA the default |
| NOTE | official UniTTA code (`lac/note_official.py`) | earlier release | - |
| TENT, EATA, SAR, UnMix-TNS, Balanced BN (research version `bbn`), LAME | research code `rsltta.py` (used for the paper's numbers) ported unchanged to `lac/extra_baselines.py`, `lac/lame.py` | `tests/equivalence_extra_baselines.py`: same network, inputs and random state, 12 batches, CPU, float32 | max abs. diff 0 for all (rerun 2026-12-01) |
| ROID, RoTTA, ReservoirTTA | research code (`rsltta.py`, `rsltta_decisive.py`) in `lac/roid_rotta.py`; strong augmentation replaced by the official one (2026-12-01) | `tests/equivalence_roid_rotta.py`: research augmentation injected into the port, 16 batches | max abs. diff 0; with the official augmentation the port differs from the research code (by design) |
| CASTER | our implementation of Eqs. 3-9 (the public repository github.com/salimkhazem/caster-adapt does not contain the method's source) | `audit/caster_controls.py` (below) | - |
| MemBN | our implementation (no public code), from the research code | earlier release (identical outputs and resets) | - |

## Changes to the baselines on 2026-12-01 (before the full rerun)

1. **Balanced BN (`lac/bbn_v5.py`)**: now returns the prediction made *before* the batch updates the statistics
   (teacher in eval mode, no label), then updates the statistics with the batch's pseudo-labels in a second, discarded
   pass, exactly as the official `TRIBE_BBN.forward_and_adapt` (returns `ema_out`). The earlier version returned the
   output of the update pass (statistics already updated with the batch); on the test network the two differ by up to
   0.67 in log-probability. The `bbn_v5` numbers in the Balanced BN table below (`audit/bbn_audit.json`) were computed
   with the earlier version and must be recomputed (`python audit/bbn_audit.py ...`).
2. **TRIBE**: when no sample passes the entropy filter, the official code still calls `loss.backward()` and
   `optimizer.step()`: the masked means are NaN but their gradients are exactly zero, so Adam moves the parameters by its
   momentum term (and advances its step count); nothing NaN reaches the parameters. The port used to skip the update in
   that case and its docstring wrongly said the official code would write NaN; it now does what the official code does
   (on the empty-mask batches of the test both move the parameters by >= 7e-4, identically).
3. **Strong augmentation (TRIBE, ROID, RoTTA)**: the tensor re-implementations (TRIBE: `baselines.strong_aug`;
   ROID/RoTTA: research `strong_aug`) differed from the official `get_tta_transforms` in distribution: colour operations
   in a fixed order (official: `torch.randperm(5)`), a continuous translation of at most n/16 px (official: whole pixels
   up to n/8 = 1/16 of the 2n edge-padded image; at n = 64 the per-axis std is 4.65 px vs. 2.31 px), blur on the
   border/reflect-padded cropped image (official: on the edge-padded 2n image before the centre crop). All three now use
   one copy of the official function (`lac.baselines.strong_aug`), identical to it for the same random state. TRIBE and
   RoTTA use its defaults (= UniTTA `custom_transforms.get_tta_transforms` = `get_tta_transforms(img_size)` of
   mariodoebler/test-time-adaptation). ROID and ReservoirTTA use the ROID authors' variant
   `get_tta_transforms(img_size, padding_mode="reflect", cotta_augs=False)` (classification/methods/roid.py, branch main,
   checked in the repository by the coordinator): reflect padding, no Gaussian blur, no Gaussian noise (the UniTTA copy of
   ROID uses the default pipeline instead; the paper describes ROID as a port of the authors' code).
4. **Precision**: every autocast / gradient scaler of these baselines goes through `lac.precision` (disabled inside
   `precision.fp32()`, used by `run.py` to rerun a run with non-finite outputs in float32).
5. Documentation only (no behaviour change): UniTTA's double softmax disables the forward-2/3 filter of full UniTTA;
   CASTER's diagonal-map fallback and the k = min(44, B - 1) truncation; LAME's sigma and the official kNN default;
   MemBN thresholds are not validated; SAR/EATA deviations from the original repositories (below).

Optimizer of TENT, EATA, SAR: selected on the validation streams among SGD {1e-4, 2.5e-4, 1e-3} and Adam {1e-4, 1e-3};
SGD (momentum 0.9) lr 1e-4 was selected for all three (`decisive_selected.json` of the earlier runs). EATA: e_margin =
0.4 ln K, d_margin 0.4, Fisher alpha 2000 on 2000 clean RESISC45 *training* images with predicted labels (no target data,
no labels). SAR: rho 0.05, e_margin 0.4 ln K, model recovery at an entropy EMA below 0.2.

Deviations from the original repositories, kept on purpose (behaviour of the research code that produced the paper's
numbers; the original repositories are not available locally, so these are **not verified against the original
repository**): SAR adapts the affine parameters of every BN layer (the original SAR skips layer4 of a ResNet); after a
model recovery our SAR restarts its loss EMA (the original keeps the pre-reset EMA, so it can reset again on the next
batches); EATA uses d_margin = 0.4 (the original default is 0.05). See the header of `lac/extra_baselines.py`.

MemBN: shift threshold k = 6.5 (batch 64) / 10 (other batch sizes) and a minimum of 8 stored batches are hard-coded in
the research code (`rsltta_decisive.py`); they were not selected on the validation streams (the research selection files
have no MemBN entry) and their origin is not recorded. LAME: rbf affinity, sigma = mean distance to the 5th nearest
neighbour counting the sample itself; the official UniTTA configuration defaults to the kNN affinity with k = 5.

## TENT, EATA, SAR: why they match BN-Adapt

`audit/grad_audit.py` -> `audit/grad_audit.json` (ResNet-50, first 60 batches of S4 and X3, seed 0, A100):

| Stream | Method | batches with a parameter update | relative change of the BN affine parameters | samples accepted by the entropy filter | prediction agreement with BN-Adapt | error (%) |
|---|---|---|---|---|---|---|
| S4 | TENT | 60 / 60 | 2.0e-5 | (no filter) | 99.9% | 82.8 |
| S4 | EATA | 0 / 60 | 0 | 0.0% | 100% | 82.8 |
| S4 | SAR | 0 / 60 | 0 | - | 100% | 82.8 |
| X3 | TENT | 60 / 60 | 2.1e-5 | (no filter) | 99.8% | 71.8 |
| X3 | EATA | 29 / 60 | 4.3e-5 | 1.9% | 99.8% | 71.8 |
| X3 | SAR | 32 / 60 | 2.5e-5 | - | 99.9% | 71.8 |
| both | BN-Adapt | - | - | - | - | 82.8 / 71.8 |

Gradients reach the BN affine parameters and the optimizer changes them (TENT on every batch). Two genuine effects make
the three methods follow BN-Adapt: (1) the validation-selected learning rate (1e-4, SGD) moves the parameters by about
2e-5 of their norm over 60 batches; (2) EATA's and SAR's entropy filter (0.4 ln 45 = 1.52 nats) rejects almost every sample
on these corrupted, class-sorted batches (0% on S4), so they take few or no steps. Their outputs are therefore
batch-statistics normalization, as in BN-Adapt. No implementation error was found.

## Balanced BN (~97% error on some streams)

(The `bbn_v5` rows below were computed with the version of `lac/bbn_v5.py` before 2026-12-01, which returned the
post-update output of each batch; the current version returns the pre-update prediction as the official TRIBE_BBN does,
see "Changes ... 2026-12-01". To be recomputed.)

Diagnostic runs (`lac/bbn_v5.py`, A100): the research-code Balanced BN (`bbn`) vs. a variant with the official TRIBE V5
update rule and order (`bbn_v5`: `_v5_update` = `balanced_bn_pyv.update_statistics_2d_v5`; the batch's pseudo-labels from a
first pass, then the statistics are updated and the same batch normalized), on S1 and D2, seed 0.

Short diagnostic `audit/bbn_audit.py` -> `audit/bbn_audit.json` (first 150 batches of S1, seed 0, windows of 25 batches;
"top" = mean share of the most frequent predicted class in a batch):

| Method | gaussian noise | salt & pepper | motion blur | haze | stripe noise | band misalign. |
|---|---|---|---|---|---|---|
| Source | 73.2 (0.28) | 57.6 (0.21) | 50.8 (0.18) | 39.6 (0.19) | 75.2 (0.34) | 56.2 (0.16) |
| BN-Adapt | 26.1 (0.07) | 22.4 (0.06) | 13.6 (0.07) | 12.0 (0.07) | 16.1 (0.07) | 30.3 (0.07) |
| Balanced BN, research code (paper table) | 44.8 (0.12) | 84.7 (0.72) | 97.8 (1.00) | 97.2 (1.00) | 98.0 (1.00) | 97.7 (1.00) |
| Balanced BN, official V5 rule and order | 38.7 (0.09) | 44.6 (0.12) | 43.7 (0.14) | 28.0 (0.10) | 39.3 (0.10) | 51.2 (0.14) |

Error % (top-class share). The research-code Balanced BN collapses within the second domain to a single predicted class
(top-class share 1.00); with the official update rule and order the same statistics model does not collapse. **The ~97%
errors of the "Balanced BN" row are therefore an implementation error of the research-code port, not a property of the
method.** Correction: the row is recomputed with `bbn_v5` (official rule, `lac/bbn_v5.py`) on all twelve test streams,
seed 0 (`logs/bbn_v5.log`), and the paper reports the corrected numbers and states the correction. The research version is
kept only as `bbn` for reproducibility of the earlier table.

Analysis of the two rules: per-class rate min(eta * n_c, 1) and the variance update r (v - lv) + r (1 - r) dmu^2 are the
same in both; they differ in the gamma (cross-class) term of the variance (official: subtracts mean(r) * lv for all
classes; research: averages the present classes' increments), in the variance of the class means (unbiased in the official
code), and in the order (official: update, then normalize the same batch).

## CASTER

`audit/caster_controls.py` -> `audit/caster_controls.json` (synthetic Gaussian features, 40 batches per control,
deterministic, CPU; tau = 0.8 as in the paper's runs). Two settings: the original small one (K = 6, d = 16, k = 5,
batch 64; numbers identical to the earlier control) and the paper's setting (K = 45, d = 128, k_max = 64, so k0 = 44
LDA directions; batch 16 -> k = 15, batch 64 -> k = 44; B < 2k in both, so the diagonal-map fallback is used, as on the
paper's streams). Class means are spread so that the expected distance between two class means is the same in both
settings. Errors in %; "ratio" is the mean certificate ratio r / gamma_s (the gate accepts when it is <= tau = 0.8).

| Setting | Control | gate acceptance | ratio | frozen head | transport without gate | CASTER with gate |
|---|---|---|---|---|---|---|
| K 6, d 16, B 64 (full map) | positive: class-shared positive affine shift, i.i.d. batches | 100% | 0.23 | 50.2 | 0.6 | 0.6 |
| | negative: class-specific shifts | 100% | 0.41 | 21.4 | 21.1 | 21.1 |
| | correlated: affine shift, two classes per batch | 100% | 0.40 | 57.0 | 66.8 | 66.8 |
| K 45, d 128, B 16 (diagonal map, k 15) | positive | 0% | 2.12 | 68.0 | 24.2 | 68.0 |
| | negative | 0% | 2.13 | 3.8 | 24.1 | 3.8 |
| | correlated | 0% | 2.34 | 62.7 | 83.1 | 62.7 |
| K 45, d 128, B 64 (diagonal map, k 44) | positive | 0% | 1.31 | 65.5 | 1.3 | 65.5 |
| | negative | 0% | 1.32 | 3.8 | 2.8 | 3.8 |
| | correlated | 0% | 1.57 | 59.8 | 58.1 | 59.8 |

Transport behaves as intended when its assumptions hold: in the paper's setting the diagonal map recovers most of the
accuracy under a class-shared affine shift (65.5% -> 1.3% at B = 64; 68.0% -> 24.2% at B = 16) and harms under
class-specific shifts at B = 16 (3.8% -> 24.1%) and on two-class batches at B = 16 (62.7% -> 83.1%). The certificate
accepted every batch in the small setting, including the correlated batches where transport is harmful (+9.8 points),
and **rejected every batch in the paper's setting, including the positive control where transport is clearly
beneficial**: with 45 classes a batch of 16 or 64 has about 0.4 or 1.4 samples per pseudo-class, so the per-class means
in the certificate are dominated by within-class sampling noise (of order sqrt(k) in the whitened space), and the ratio
stays above 1 (2.1 at B = 16, 1.3 at B = 64) whether or not the shift is class-shared. In our implementation the gate is
therefore uninformative at K = 45 and B <= 64, which is consistent with what was observed on the paper's remote-sensing
streams (acceptance 0% at tau = 0.8 and 0.5; 0-19% at tau = 1.5, selected on validation as the default 0.8). The
negative control is weak in the paper's setting (the class-specific shifts barely hurt the frozen head: 3.8%). Without
the official source we cannot say whether this matches the authors' implementation; the paper reports CASTER with and
without its gate and states that it is our implementation. The threshold was not changed using test outcomes.

## Conclusion

No implementation error was found in TENT, EATA, SAR or CASTER; their results are retained with the explanations above
(SAR/EATA deviations from the original repositories documented, not changed). Balanced BN: implementation error in the
research-code port (collapse to one class); corrected with the official V5 rule, and on 2026-12-01 additionally aligned
with the official TRIBE_BBN order (prediction before the update); to be rerun on all twelve test streams. TRIBE (empty
entropy mask) and the strong augmentation of TRIBE / ROID / RoTTA were aligned with the official code on 2026-12-01; all
runs of these methods must be redone with the new code.
