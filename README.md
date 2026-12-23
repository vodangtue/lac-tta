# LAC: Label-Aware Affine Codes for test-time adaptation on class-correlated streams

Code, benchmark, run logs and table scripts for

> **Test-Time Adaptation on Class-Correlated Remote-Sensing Streams via Label-Aware Affine Codes**
> Dang Tue Vo, Le Trong Hiep Van, Pham Gia Nguyen Truong, Quoc Cuong Tran
> Submitted to *Image and Vision Computing*, 2026.

## The problem

Test-time adaptation by re-estimating batch-normalization (BN) statistics assumes that every test batch is a fair sample
of the target domain. Remote-sensing scenes processed in acquisition order break this assumption: consecutive images often
share a land-cover class, so the batch mean and variance describe the classes in the batch as much as the domain.
Normalizing with them erases the offsets that separate the classes. On our benchmark, BN-Adapt has 19.9% error on a
shuffled corrupted RESISC45 stream, 60.6% on the same stream sorted by class (unadapted model: 56.7%), and 83.3% at batch
size 16.

## The method

LAC treats the class mix of a batch as a known quantity inside every BN layer instead of balancing it away.

* **Before deployment:** compute the class-conditional first and second moments of the input of every BN layer from 100
  labeled source images per class.
* **At test time:** model the domain shift entering a layer as a channel-wise affine map `(a, b)` shared by all classes.
  Given the class proportions `p` of the batch, the map (the *affine code* of the batch) has a closed form in the batch
  mean and variance. LAC standardizes the batch and restores the moments that a source batch with proportions `p` would
  have. Under an affine shift and correct `p`, the result does not depend on the class mix (Proposition 2 of the paper).
  With uniform `p`, LAC reduces to BN-Adapt.
* **Two codes per layer.** The proportions come from the model's own predictions, which closes a feedback loop:
  * a *running code*, updated slowly from **mean** predictions and used only to produce probe predictions for the next
    batch;
  * a per-batch *output code*, computed with **EM** proportions, used for the returned prediction and then discarded.

  Storing EM-based codes makes several streams collapse (V-iid: 96.6% error), which is why EM is kept out of the stored
  state.
* No backpropagation, no stored samples, and no pseudo-label for any individual sample. LAC uses three forward passes
  per batch. One set of constants (`a_max = 2`, `a_max_out = 4`, `kappa = 4`) is used for every stream, backbone and
  dataset; it was chosen on validation streams only.

## Results (ResNet-50, RESISC45 source, error %, mean of seeds 0, 1, 2)

| Method | S-iid | S-sort64 | S-sort16 | Fix-sort64 | Swap-sort64 | Swap-sort16 | X-iid | X-sort64 | X-sort16 | Mean (12 streams) |
|---|---|---|---|---|---|---|---|---|---|---|
| Source | 56.8 | 56.7 | 56.8 | 41.4 | 56.9 | 56.9 | 34.2 | 34.1 | 34.2 | 48.7 |
| BN-Adapt | **19.9** | 60.6 | 83.3 | 51.5 | 76.9 | 87.7 | 23.8 | 73.0 | 87.7 | 54.8 |
| UniTTA-BDN | 35.8 | 36.3 | 38.1 | 9.0 | 39.3 | 41.1 | 21.5 | 22.2 | 22.3 | 31.0 |
| TRIBE (selected) | 43.4 | 41.6 | 38.5 | 7.9 | 43.6 | 41.4 | 19.7 | 23.8 | 21.5 | 32.4 |
| UniTTA (selected) | 41.5 | 34.2 | 34.6 | 15.7 | 36.7 | 37.7 | 26.9 | 20.2 | **19.6** | 33.3 |
| **LAC** | 31.1 | **24.0** | **17.8** | **4.2** | **22.2** | **23.9** | 21.0 | **19.5** | 20.4 | **23.0** |

The paper compares LAC with 18 methods on twelve test streams: Source, BN-Adapt, alpha-BN, TENT, EATA, SAR, ROID, RoTTA,
UnMix-TNS, LAME, Balanced BN, MemBN, ReservoirTTA, UniTTA-BDN, UniTTA, TRIBE, NOTE and CASTER. Every tuned baseline is
selected on validation streams with one rule.

* **Where LAC wins.** It has the lowest mean error (23.0% against 31.0% for the next method). On the four class-sorted
  streams with recurring corruptions it is 10.2-16.8 points below the best baseline run on all streams. Across a sweep
  from shuffled to sorted order, its error varies by 1.7 points; that of BN-Adapt varies by 49.2.
* **Where it loses.** On shuffled all-class streams with changing corruptions (S-iid, Swap-iid), BN-Adapt is 7.4-11.2
  points better. On the persistent five-class shift of Few-iid, alpha-BN, TRIBE and MemBN are better. On the held-out
  stream H-sort16, LAME is better with both backbones, and UniTTA with ResNet-50. The paper discusses each case.
* **Beyond remote sensing.** On CIFAR-100-C, run unchanged inside the official UniTTA benchmark code, LAC is best in all
  three class-correlated settings: 14.4 / 23.1 / 24.3% against 25.0 / 27.1 / 29.7% for UniTTA. With i.i.d. classes,
  BN-Adapt is 1.1 points better.

All numbers are regenerated from the per-batch logs in `results/` (see [Reproducing the paper](#reproducing-the-paper)).

## Repository layout

```
lac/method.py           LAC, class-conditional source statistics, Source, Source with reference statistics, BN-Adapt
lac/baselines.py        UniTTA (BDN + COFA), TRIBE, CASTER, MemBN, alpha-BN
lac/extra_baselines.py  TENT, EATA, SAR, UnMix-TNS, Balanced BN (research version)
lac/roid_rotta.py       ROID, RoTTA, ReservoirTTA
lac/lame.py, lac/bbn_v5.py, lac/note_official.py   LAME, Balanced BN (official V5 update), NOTE (official, via UniTTA)
lac/corruptions.py      the 10 test and 7 validation corruptions (severity 5)
lac/streams.py          every stream of the RS-LTTA benchmark (test, validation, held-out, sweep)
lac/data.py             datasets at pinned Hugging Face revisions with SHA-1 checks of the image pools; source training
lac/diagnostics.py      diagnostics: LAC with true proportions (oracle), logged LAC, EMA-BN control
run.py                  runs methods on streams; per-batch CSV logs with a JSON manifest; fail-closed summary
suite.py                the experiment plan (every table cell) and the validation selection rule
run_all.py              driver of the full rerun (crash-safe, resumable, self-finishing)
bench.py, analysis.py, smoke.py, train_iabn.py   cost benchmark, mechanism analysis, GPU smoke tests, IABN source model
cifar/                  CIFAR-100-C inside the official UniTTA benchmark code: installer, LAC adapter, runner
scripts/                plan generator, recalibrated checkpoint, sweep statistics, corruption figure, self-termination
paper_tools/            merge of result zips, every table and figure of the paper
tests/                  unit, pipeline and data tests; equivalence checks of the baselines (see below)
audit/                  audits of the baselines that behave unusually (gradient, Balanced BN, CASTER controls)
plans/paper_full/       the generated job plan of the paper's run
results/                logs and tables of the paper's run (see below)
```

## Install

Python 3.10-3.13, Linux.

```bash
bash setup_rent.sh ~/data
source .venv/bin/activate
```

`setup_rent.sh` creates a virtual environment and installs the pinned PyTorch build and the requirements
(`-c constraints.txt`). It also installs the official UniTTA code at a pinned commit (needed for UniTTA, TRIBE, NOTE and
CIFAR-100-C), prefetches the ImageNet weights and every dataset at its pinned revision, and checks the host.

* The default build is `torch 2.8.0+cu128` (NVIDIA).
* For AMD GPUs (the paper's runs), set the following before running the setup:
  ```bash
  export TORCH_VERSION=2.8.0+rocm6.4 TORCHVISION_VERSION=0.23.0+rocm6.4 \
         TORCH_INDEX=https://download.pytorch.org/whl/rocm6.4
  ```

## Use LAC with your own model

```python
from lac import LAC, class_stats

E1, E2 = class_stats(model, train_loader, num_classes, device)   # once, on labeled source data (100 images per class)
adapter = LAC(model, E1, E2)
for x in test_batches:                                           # images in the range the model expects
    log_probs = adapter(x)
```

`model` is any network with `BatchNorm2d` layers; `train_loader` yields `(images, labels)`.

## The RS-LTTA benchmark

All corruptions are applied at severity 5. The validation corruptions are disjoint from the test corruptions.

| Paper name | Code ID | Content | Batch size |
|---|---|---|---|
| S-iid / S-sort64 / S-sort16 | S1 / S3 / S4 | RESISC45 test, 10 test corruptions x 10 rounds; shuffled / class-sorted | 64 / 64 / 16 |
| Fix-iid / Fix-sort64 | D1 / D2 | one constant corruption (haze) for 30 visits | 64 |
| Few-iid | D3 | 10 corruptions, only 5 fixed classes | 64 |
| Swap-iid / -sort64 / -sort16 | D4-i / D4-s64 / D4-s16 | a returning corruption shows the other half of the classes | 64 / 64 / 16 |
| X-iid / X-sort64 / X-sort16 | X1 / X3 / X4 | real shift to UC Merced and PatternNet, each clean and with haze | 64 / 64 / 16 |
| XC-iid, XC-dir0.3/0.1/0.01, XC-sorted | XC-* | label-correlation sweep: the same corrupted images, only the order changes | 64 |
| H-iid / H-sort64 / H-sort16 | H1 / H3 / H4 | held-out, evaluated after the method was fixed: CLRS, RSD46-WHU, RSI-CB256 | 64 / 64 / 16 |
| V-iid, V-sort64, V-sort16, V-fix, V-real | V1L, V3, V4, V5, RV | validation: RESISC45 validation split with 7 other corruptions; Optimal-31 + WHU-RS19 | 64 / 64 / 16 / 64 / 16 |
| C-iid, C-corr-seq, C-corr-mix, C-corr | C1-C4 | CIFAR-100-C in the official UniTTA benchmark (settings i1n1, n111, n1i1, n1n1) | 64 |

How the streams are made:
* The random parameters of every corruption are drawn on the CPU from a generator seeded by a hash of the stream, seed,
  round, domain and batch.
* Every method sees the same images in the same order with the same corruption.
* The corrupted pixels do not depend on the method or the device.

## Reproducing the paper

### From the released logs (CPU, minutes)

```bash
python paper_tools/merge_results.py merged results/results_4090.zip    # re-verifies every run from its log and manifest
python paper_tools/make_tables.py merged paper_out                      # every table and figure of the paper
```

`results/` contains the following:

| File | Content |
|---|---|
| `results/results_4090.zip` | everything the paper's run wrote (SHA-1 recorded in `DONE.json`); see below |
| `results/DONE.json` | run id, exit code, SHA-1 of the zips, digest of the selected configurations |
| `results/tables/` | the tables and figures generated from that zip (`BUILD.json` records the SHA-1 of every input) |
| `results/checks/` | log of `tests/test_r3_baselines_official.py`; see the note under Equivalence checks |

`results_4090.zip` holds:
* 1,933 per-batch logs with their manifests;
* the CIFAR-100-C runs, the analysis outputs, the cost benchmark and the reference checks;
* the logs of the equivalence tests;
* the validation selection (`runs/selection.json`).

`results_4090.zip` and `results/tables/` both come from the run reported in the paper: one virtualized AMD Instinct
MI300X (192 GB), 20 vCPUs, PyTorch 2.8.0 + ROCm 6.4, run id `20261203T111807-74949`, exit code 0. Tables generated
from the zip on another machine were byte-identical to the tables written on the GPU machine.

### Rerunning everything

`REPRODUCE.md` describes the full rerun: phases, command sequence, stopping and resuming, and the settings used on the
MI300X.

Before you start:
* The two source checkpoints are not stored in this repository (ResNet-50: 94.7 MB, SHA-1 prefix `5cea7ab58893`;
  ResNet-18: 44.9 MB, `8142a42d3495`). The runner verifies them and never retrains them silently. Contact the
  corresponding author to obtain them.
* After data preparation, the paper's run took about 28 hours on the MI300X.
* GPU runs use float16 mixed precision. A run that produces a non-finite output is repeated from the start in float32.
  This happened in 63 of 1,933 runs, never for the final LAC configuration.
* Results are reproducible up to GPU rounding, about 0.1-0.3 points for the gradient-based methods.

## Equivalence checks of the baselines

Every ported baseline is checked against a second implementation on the CPU in float32, with the same weights, inputs
and random states (Table A.1 of the paper).

| Baseline | Compared with | Test | Largest difference |
|---|---|---|---|
| UniTTA, UniTTA-BDN, TRIBE, Balanced BN | official code (UniTTA commit `c41bce75`, TRIBE modules) | `tests/equivalence_official_baselines.py` | 0 |
| ReservoirTTA, SAR, EATA | official code, vendored in the test (ReservoirTTA `f876640`, SAR `20f6e24`, EATA `f739b36`) | `tests/test_r3_baselines_official.py` | 0, 0, 1.9e-5 |
| ROID | a reference transcribed from the official update function | `tests/test_r2_roid_official.py` | 0 |
| RoTTA, TENT, UnMix-TNS, LAME | our earlier development code | `tests/equivalence_roid_rotta.py`, `tests/equivalence_extra_baselines.py` | 0 |

The last row shows that the released code reproduces our earlier implementation, not that it reproduces the official
one.

The driver runs most of these tests during its prep phase; their logs are in `results_4090.zip` (`logs/`,
`equivalence.json`). `tests/test_r3_baselines_official.py` is not in the driver's test list. It was run separately on
the CPU on the released code, and its log is in `results/checks/`.

The tests against the development code need that code (`RESEARCH_DIR`), which is not part of this repository.

## Citation

```bibtex
@article{vo2026lac,
  title   = {Test-Time Adaptation on Class-Correlated Remote-Sensing Streams via Label-Aware Affine Codes},
  author  = {Vo, Dang Tue and Van, Le Trong Hiep and Truong, Pham Gia Nguyen and Tran, Quoc Cuong},
  journal = {Image and Vision Computing (submitted)},
  year    = {2026}
}
```

## Acknowledgements

We thank the authors of UniTTA, TRIBE, NOTE, LAME, ROID, RoTTA, ReservoirTTA, SAR, EATA and the test-time-adaptation
codebase for releasing their code. Cloud GPU compute was supported by complimentary AMD Developer Cloud credits from the
AMD AI Developer Program.

## License

MIT (see `LICENSE`). Code ported from other projects keeps the attribution and license of its original repository, named
in each file header. The official UniTTA code is downloaded at a pinned commit by `cifar/install_unitta.py` and is not
redistributed here. The datasets keep their own licenses.
