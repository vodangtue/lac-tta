# Provenance of the results in the draft (29 Nov 2026)

Generated with `python audit/audit.py` (inventory: `audit/run_inventory.csv`, research aggregates: `audit/research_runs.csv`).

## 1. Two code bases

| Code | Where it ran | Logs available here | Used for |
|---|---|---|---|
| research code `rsltta*.py` / `modal_decisive.py` | VM (RTX PRO 6000) and earlier Kaggle runs | per-seed errors for all methods; per-batch logs for LAC (lac10) only | Table 2 rows of the older baselines and of LAC; ablation, sensitivity, validation, memory and cost tables |
| `lac-tta` (this repository) | Kaggle T4 (16 GB) | per-batch CSV + JSON manifest for every run | full UniTTA, TRIBE, CASTER (Table 2), held-out (Table 3), ResNet-18 (Table 4), mechanism (Table 8), 2×2 ablation (Table 9) |

**Equivalence of the two code bases** (`tests/equivalence_research_code.py`, log in `audit/equivalence_research_code.log`, all assertions pass):
corruptions identical; all 17 streams (12 test, 5 validation) produce identical batch sequences (image indices, domains,
corruption seeds); LAC outputs agree to 6e-7 in log-probability over 25 batches for 8 configurations; class statistics
identical; MemBN and α-BN outputs identical, same number of resets.

**Reproduction of LAC in lac-tta on Kaggle T4** (paper checkpoint 5cea7ab58893): differences to the research-code means
in Table 2 are at most 0.31 points (D3; seed 0 on S/D, three seeds on X where the differences are ≤ 0.02).

## 2. Status of the lac-tta runs

| Folder | DONE | INCOMPATIBLE | Note |
|---|---|---|---|
| `held_in3` (held-out notebook) | 349 | 0 | R50 + R18 held-out, R18 X and S/D |
| `ovn_in1` (overnight notebook) | 263 | 0 | full UniTTA / TRIBE / CASTER, 2×2 ablation, controls |
| `acc1_in` (earlier run) | 0 | 27 | older code hash (TRIBE without the FP32 fallback); superseded by `ovn_in1`, not used |

* Checks per run: `0 ≤ correct ≤ n` per batch, total samples equal to the stream definition (for D3, whose class plan caps
  the images per class, equal to the common value of all runs, 34,200), stream definition equal to the current one,
  checkpoint hash equal to the reference of its architecture (R50 5cea7ab58893, R18 8142a42d3495), code hash equal to the
  current one or the documented round-2 hash of its method family. No logical job appears twice with different results.
* Non-finite outputs in DONE runs: only the two 2×2 variants with `a_max = 4` (203,800 and 168,800 predictions), reported
  as divergence in Table 9. None in TRIBE after the FP32 fallback.

## 3. Missing or failed

| Item | Status |
|---|---|
| TRIBE R50 on S1, S3, D3, D4-i, D4-s64 (seed 0) | FAILED: CUDA out of memory on 16-GB T4 (both attempts) |
| TRIBE R50 on H3 (seeds 0–2) | FAILED: out of memory (GPU shared with the R18 analysis) |
| Validation selection of TRIBE / UniTTA / CASTER | not run (Colab run not returned) |
| Controlled latency benchmark | not run (Table 10 is single-run, mixed with the research code on RTX PRO 6000) |

## 4. Corrections to the draft found by the audit

1. **Held-out streams have no haze.** The definition used for all H runs is three domains (CLRS, RSD46-WHU, RSI-CB256),
   600 images per visit, 6 rounds. The draft said "each also with haze". Corrected in the ESI and Neurocomputing versions.
2. **LAC mean over the 12 streams is 23.154** at full precision (per-seed logs); the table showed 23.1 because it averaged
   rounded values. Corrected to 23.2.
3. **Seed counts of the older baselines** (research code), by stream; the setup paragraph of the draft is imprecise:

   | Method | 3 seeds | 1 seed |
   |---|---|---|
   | ROID, ReservoirTTA | S3, S4, D4-s64, D4-s16 | S1, D1–D4-i, X (3 seeds exist under a separate label for X) |
   | MemBN | S3, S4, D4-s64, D4-s16, X1/X3/X4 | S1, D1, D2, D3, D4-i |
   | UniTTA-BDN | S3, S4, D4-s64, X1/X3/X4 | S1, D1, D2, D3, D4-i, D4-s16 |
   | Balanced BN | S3, S4, D4-s64, D4-s16 | S1, D1–D4-i; not run on X |
   | Source, BN-Adapt, α-BN, RoTTA | X (separate labels) | S, D |
   | TENT, EATA, SAR, UnMix-TNS | — | S, D; not run on X |

   Mean and rank over 12 streams therefore mix 3-seed LAC with mostly 1-seed baselines; the caption now says so. A
   matched seed-0 table can be generated from the logs.
4. The mechanism explanation for ResNet-50 (running average of the stored code) was not measured; the text now states it
   as a hypothesis.

## 5. Not reproducible from per-batch logs here

The older baselines in Table 2 exist only as per-seed errors from the research code; their per-batch logs are not in
this workspace. Since both code bases produce identical streams, the planned consolidated rerun in lac-tta (one
environment, per-batch logs for everything) replaces these numbers rather than reconciling them.
