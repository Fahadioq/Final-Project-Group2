# Final validation, results workflow and limitations (Analysis & App)

## Execution record (Dec 7-8, 2026)

The code at `d4e0dc5` (`analysis/results`) was deployed to AWS and executed:

* Training queue: **68 of 68 runs and 8 of 8 robustness passes** finished (`queue.log` ends with `ALL DONE`).
* `analysis.metrics --all`, `analysis.shortcut_baseline --evaluate-only`, `analysis.transfer_matrix` and
  `analysis.figures` ran on the finished runs.
* **105 automated tests** passed on AWS (section 3).
* The app ran on the GPU (section 5); Detect, Shortcut lens, Stress test and Results were tested by hand (section 6).
* Added afterwards, the same evening: `analysis.attribution` (section 4a, E5 attribution and open set) ran on the same 68
  runs, then again after the undefined-metric fix; its 6 tests passed on AWS, 0 failed checks. The corrected outputs
  are committed in [`results/attribution/`](../results/attribution/) (validation in section 4a).

The outputs that are committed, with each figure's status and the metadata row-coverage check as verified from the
committed files, are listed in [`results/README.md`](../results/README.md). Which findings go into the report and the
presentation is a team decision and is not recorded here. The synthetic-store tests below check the pipeline, not
the science.

`analysis/results` also contains branches merged locally **for integration and testing only**:
`origin/analysis/shortcut-lens` (`d970c1b`) and `origin/model/run-experiments` (`c0a4973`), besides
`data/eval-pools-and-splits` and `analysis/shortcut-baseline`. They still need their own PR reviews into `main`.

## 1. Review against PLAN.md

Legend: **Completed**: implemented, tested and executed on the finished runs (Dec 7-8). **Implemented** (metrics,
figures and app features): built, tested, and used in that execution. **Pending**: planned, waiting on an input
or a decision. **Cancelled**: dropped by team decision. **Exploratory**: implemented, but not a reported result
until its protocol is confirmed. **Not implemented**: in PLAN.md, not built (no time; listed so the report does not
claim it).

### Experiments (PLAN section 7)

| ID | PLAN.md | Runs queued (`scripts/run_experiments.sh`) | Analysis and figures | Status |
|---|---|---|---|---|
| E0 | In-distribution baseline; ResNet-50 x 3 seeds, ConvNeXt-T x 3 seeds | 6 runs | `transfer_matrix.csv` (baseline rows), `e0_baseline_per_lineage`, `architecture` | Completed. The comparison with the paper's SwinV2 numbers is written by hand in the report |
| E1 | Train on one lineage, score every lineage | 7 families + `sdxl_with_anime` style ablation, seed 0 | `transfer_matrix.csv`, `transfer_<metric>_<variant>.csv`, `e1_transfer_auroc`, `style_ablation.csv`, `e1_style_ablation` | Completed |
| E2 | Leave one lineage out; 3 seeds ResNet-50 + 1 ConvNeXt-T | 21 + 7 runs | `loo_gaps.csv`, `loo_held_out.csv` (matching seeds only), `e2_loo_held_out`, `e2_loo_gap_heatmap`, `e2_flux2` | Completed |
| E3.1 | Metadata-only classifier | classifier trained (scikit-learn 1.9.0) | `--evaluate-only` on the CNN baseline's exact test rows; `e3_metadata_vs_cnn` (row ids checked), `e3_metadata_importance` | Completed. Reported as "not comparable (shared rows only)" if row ids differ; see `results/README.md` for the verified coverage |
| E3.2 | Pixel protocols C+FE, N, R for E0 and E2 | seed 0: baseline + 7 LOO per protocol | `e3_protocols` | Completed. Optional plain C (no FE) not queued |
| E3.3 format flip | JPEG on fakes only | `@fakejpeg75` on baseline s0 + 7 LOO s0 | `e3_flip_tests` | Completed. Q is fixed at 75 (LAION reals' median), not matched per image |
| E3.3 size flip | Density-cap **reals** only; watch false positives | not in the queue | none | **Pending**: needs Modeling to add the sets and confirm their name. The current flip figure plots fake detection rates, so a reals-side flip also needs a false-positive panel |
| E4 JPEG | Q in {none, 95, 85, 75, 60, 50} on E0/E2 models | baseline s0 + 7 LOO s0 | `e4_jpeg_robustness` | Completed |
| E4 resize | Stored C x0.75 / C x0.5 views | - | none (the app's downscale slider is a one-image demonstration) | **Cancelled**: the views were not prepared |
| E5 binary ablation | Binary-only head for E0 (3 seeds) and E2 (1 per lineage) | 3 + 7 runs | `e5_binary_vs_two_head` (balanced per lineage); `head_ablation_pooled.csv` (pooled, `analysis.attribution`, section 4a) | Completed: figure, and pooled table in `results/attribution/` |
| E5 open set | Macro-F1, unknown-detection AUROC vs max-softmax/energy, lineage-level attribution accuracy, head consistency | (head trained in every run) | `e5_open_set`: AUROC of `p_unknown_gen`, held-out-family fakes vs seen-family fakes. `analysis.attribution` (section 4a): exact / family accuracy, macro-F1, routing and AUROC (`p_unknown_gen` and max-softmax) per fake group, unknown-real routing, head consistency, and the E5 quick-check script's tables recomputed | `e5_open_set` **exploratory** until Modeling confirms the protocol. `analysis.attribution` **completed** (68 runs, 0 failed checks; every number of the E5 quick-check script reproduced; outputs in `results/attribution/`, section 4a). Energy baseline **not computable** (logits were not saved); open-set ROC **not implemented** |
| E6 (a) | Forward in time: every model on the v2.1 supplements | scored when the split files hold `test:supplement_*` roles | supplement sets appear in every table and figure that has them (fake-only sets as detection rate at tau) | Completed for the supplement sets present in the split files |
| E6 (b) | Release-date cutoffs (stretch) | - | none | **Not implemented** |
| Transfer predictors | Spearman correlation of E1 transfer with shared autoencoder, denoiser, access, release-date gap | - | `architecture` is descriptive only | **Not implemented**; the taxonomy's autoencoder entries are still marked "verify" |

Planned run count: 68 training runs + 8 robustness passes = 76 entries, all finished (`missing_runs.csv` lists
each with its status).

### Metrics and figures (PLAN section 9)

| PLAN.md | Where | Status |
|---|---|---|
| Per-generator F1 at dev tau, AUROC, TPR at 5% FPR, balanced accuracy, 95% bootstrap CIs (1,000) | `analysis/metrics.py`, balanced per group | Implemented |
| Oracle-tau F1; delta F1 and delta AUROC gaps | `oracle_f1`; `loo_gaps.csv` (`gap_*`) | Implemented |
| Mean +/- sd over 3 seeds; E1 one seed with CIs | `seed_summary`; single-seed rows keep CIs | Implemented |
| Transfer heatmap, metadata table, flip-test bars, JPEG curves | `e1_transfer_auroc`, `metadata_*.csv`, `e3_flip_tests`, `e4_jpeg_robustness` | Implemented (flip: format only; curves: JPEG only) |
| LOLO gap bars by protocol | `e3_protocols` shows held-out AUROC per protocol, `e2_loo_held_out` shows the gaps for C+FE | Partly: the gap per protocol is in `loo_gaps.csv`, not drawn |
| Open-set ROC | - | Not implemented (exploratory AUROC bars only) |
| Performance vs release date | - | Not implemented |

### App (PLAN section 13)

| PLAN.md | Status |
|---|---|
| Detect: p(fake) against tau; top generators; P(unknown-generator), P(unknown-real); optional Grad-CAM | Implemented with the run's own checkpoint, view, crop and tau. Shows the top 3 classes (inference's default) without their lineages, P(unknown-generator) captioned as exploratory, no P(unknown-real) and no Grad-CAM |
| Shortcut lens: header features, metadata verdict beside the CNN's | Implemented (unchanged from the Shortcut Lens branch) |
| Stress test: JPEG and downscale sliders, live re-prediction, p(fake) along the slider | Implemented; the curve is for the E4 JPEG qualities, the downscale slider gives one prediction (no curve) |
| Results: transfer matrix, LOLO gaps, flip tests, robustness, open set, per-generator table | Implemented from `~/of_data/analysis` (figures, summary tables, per-run tables) and committed `results/`; each item labelled complete, partial, preliminary, exploratory, provisional or OUT OF DATE |
| Same preprocessing as evaluation; AppTest smoke test | Implemented: `etl.views` and `inference.py` only; `tests/test_app.py` (32 tests, including live predictions from tiny trained runs of both backbones) |
| Week 4: freeze and a recorded demo | Team task |

### Deviations from PLAN.md

* Resize robustness (C x0.75 / C x0.5) cancelled; the size flip is not queued yet.
* The format flip uses one quality (75) for every fake.
* E3 protocols, E1, the LOO binary ablation and the LOO ConvNeXt-T runs use seed 0 only (as PLAN.md allows for
  E1 and the ablations).
* The app runs the CNN on the CPU by default while training holds the GPU, and on the GPU after training (section 5).
* `~/app-venv` gets PyTorch, torchvision and timm from `~/dl-venv` through `PYTHONPATH` instead of its own copies
  (section 2), so neither venv was changed.
* Run ids follow `<split>_<backbone>_s<seed>[_binary|_viewN|_viewR]`; runs renamed after training keep their old
  id inside `model_card.json`, and the analysis and the app use the directory name.

## 2. Deploy to AWS (PyCharm SFTP; reuse both venvs)

The AWS copy is `~/work/fahad/Final-Project-Group2/Code` (Fahad's own folder; never Muhannad's). Data:
`~/of_data`. Python: `~/dl-venv` for analysis and tests, the **existing** `~/app-venv` for the app. Nothing below
recreates either venv, installs packages or touches `~/of_data/runs`.

1. On the Mac, with `analysis/results` checked out at the commit to deploy, upload `Code/` with **Tools ->
   Deployment -> Upload to** (the existing mapping).
2. Check the upload is complete: both commands must print the same hash.
   ```bash
   # Mac
   cd /Users/fahads/Documents/GitHub/Final-Project-Group2 && find Code -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.csv' -o -name '*.txt' -o -name '*.md' \) -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256
   # AWS
   cd ~/work/fahad/Final-Project-Group2 && find Code -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.csv' -o -name '*.txt' -o -name '*.md' \) -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum | sha256sum
   ```
3. Check the environments (read-only):
   ```bash
   ~/dl-venv/bin/python -c "import torch, timm, sklearn, pandas, pyarrow, matplotlib; print('dl-venv', torch.__version__, timm.__version__, sklearn.__version__, pandas.__version__, pyarrow.__version__, matplotlib.__version__)"
   ~/app-venv/bin/python -c "import streamlit, sklearn, pyarrow, pandas; print('app-venv', streamlit.__version__, sklearn.__version__, pyarrow.__version__, pandas.__version__)"
   export APP_PYTHONPATH="$HOME/app-venv/lib/python3.13/site-packages:$HOME/dl-venv/lib/python3.13/site-packages"
   PYTHONPATH="$APP_PYTHONPATH" ~/app-venv/bin/python -c "import streamlit, sklearn, pyarrow, pandas, torch, torchvision, timm; [print(m.__name__, m.__version__, m.__file__) for m in (streamlit, sklearn, pyarrow, pandas, torch, torchvision, timm)]"
   ```
   Expected: dl-venv torch 2.13.0, timm 1.0.31, scikit-learn 1.9.0, pandas 3.0.5, pyarrow 25.0.0. With
   `APP_PYTHONPATH`, Streamlit, scikit-learn and pyarrow (26.x) must resolve from `app-venv`, and torch, torchvision
   and timm from `dl-venv` (the printed file paths show which). The app uses exactly this `PYTHONPATH` (section 5).

## 3. Validate on AWS

Executed on Dec 7-8: **105 tests passed**. If anything else uses the GPU, keep the tests on the CPU
(`CUDA_VISIBLE_DEVICES=""`, so no test grabs the GPU outside the shared lock) and under `nice`.

```bash
cd ~/work/fahad/Final-Project-Group2/Code
tail -3 ~/of_data/logs/runs/queue.log
~/dl-venv/bin/python -m analysis.run_catalog | tail -30           # status of every run directory
export CUDA_VISIBLE_DEVICES=""
for t in test_etl test_analysis test_transfer_matrix test_figures test_shortcut_baseline test_inference test_evaluate; do
  nice -n 10 ~/dl-venv/bin/python -m tests.$t 2>&1 | tail -1
done
PYTHONPATH="$APP_PYTHONPATH" nice -n 10 ~/app-venv/bin/python -m tests.test_app 2>&1 | tail -1
unset CUDA_VISIBLE_DEVICES
```

Expected: 9, 17, 13, 11, "15 tests passed, 0 skipped", 5, 3 and 32 tests passed (105). `test_app` and `test_inference`
train tiny CPU models; they take a few minutes and about 1-2 GB of RAM.

Added on Dec 8, after that execution: `nice -n 10 ~/dl-venv/bin/python -m tests.test_attribution` (6 tests; synthetic
store built with `etl.make_splits.SplitBuilder`, including runs without an unknown-generator or unknown-real class).
It passed locally with pandas 2.2.3 / scikit-learn 1.6.1 and with pandas 3.0.5 / scikit-learn 1.9.0, and on AWS
(6 tests passed) before the corrected execution of section 4a.

## 4. Generate the research results

All steps read `~/of_data/runs` and write only under `~/of_data/analysis` (outside git and the run directories).
They are CPU-only and incremental, so they can run while training continues and again after it ends.

```bash
cd ~/work/fahad/Final-Project-Group2/Code
nice -n 10 ~/dl-venv/bin/python -m analysis.metrics --all                    # per-run tables of new or changed runs
nice -n 10 ~/dl-venv/bin/python -m analysis.shortcut_baseline --evaluate-only 2>&1 | tee ~/of_data/logs/e31_evaluate_only.log
~/dl-venv/bin/python -m analysis.transfer_matrix                             # cross-run tables -> analysis/summary
nice -n 10 ~/dl-venv/bin/python -m analysis.figures --pdf                    # figures + statuses -> analysis/figures
```

Order matters: per-run metrics, then the cross-run tables, then the figures. Rerun all of them whenever runs
finish; the app marks older tables and figures OUT OF DATE. `--evaluate-only` needs rerunning only if the split
files or the taxonomy change. Rough CPU time: about 1 minute per run and 5 per robustness run for `metrics`
(~1.5 h for all 76 entries the first time, then only new runs), a few minutes for each of the other steps.

**Before quoting any number** (the report and the slides):

1. `queue.log` ends with `ALL DONE`; `figures_status.csv` has `preliminary` False.
2. `missing_runs.csv`: every planned run is `ready`/`done`, or its failure is listed in the report.
3. `figures_status.csv`: each figure used is `drawn`; a `partial` figure is shown with its `missing` column.
   `exploratory` (open set) is never a headline result.
4. `metadata_vs_cnn_coverage.csv`: `exact` True on every row; otherwise the metadata comparison is reported as
   provisional (shared rows only).
5. `~/of_data/analysis/metadata/metadata_eval_source.json`: `rebuilt_differs` false and the `test_rows` coverage
   as expected.
6. The app's Results page shows no OUT OF DATE label.

The committed copies of these outputs, what stays on AWS, and how they were transferred and checked are in
[`results/README.md`](../results/README.md). No dataset images, checkpoints or row-level predictions are committed.

## 4a. E5 attribution and open-set analysis (added and executed Dec 8; validated)

`analysis.attribution` reads the saved predictions only: no GPU, no checkpoints, no retraining, no new scoring. It
writes `~/of_data/analysis/attribution/`; existing outputs (`analysis/summary`, `figures`, `metadata`, per-run
folders) and the `e5_open_set` figure are not touched.

```bash
cd ~/work/fahad/Final-Project-Group2/Code
export CUDA_VISIBLE_DEVICES=""
nice -n 10 ~/dl-venv/bin/python -m tests.test_attribution 2>&1 | tail -1      # expect "6 tests passed"
nice -n 10 ~/dl-venv/bin/python -m analysis.attribution 2>&1 | tee ~/of_data/logs/attribution.log
unset CUDA_VISIBLE_DEVICES
```

If it reports failed checks, read `attribution_checks.csv` (`detail`) before anything else; `--keep-going` writes
the other tables without the failed (run, set) pairs and records their number in `attribution_source.json`.

**Checks** (`attribution_checks.csv`, one row per run and evaluation set): the predictions hold exactly the split's
`test:<set>` rows (`n_missing`, `n_extra`, `n_duplicate` all 0); every predicted label equals the index label;
`model_card.json` `classes` equals the split's class list and every `attr_probs` vector has that length and sums to 1;
`p_unknown_gen` / `p_unknown_real` equal their `attr_probs` columns; every class and test generator maps to one
taxonomy lineage; the split's `attr_class` agrees with the groups below; the outlier-exposure generators rebuilt with
`etl.make_splits.holdback` agree with the split. A pooled AUROC that differs from `metrics.json` (evaluate.py's quick
check) is a `warning`.

**Fake groups**, from each run's own split file (`split_generator_groups.csv` lists every generator's group):

| Group | Meaning | Genuinely unseen |
|---|---|---|
| `known_generator` | a known attribution class | - |
| `outlier_exposure` | held back as unknown-generator in training (`holdback_frac`) | no: trained with the unknown-generator target |
| `small_class` | fewer than `min_class_images` train images, so trained as unknown-generator | no |
| `held_out_family` | a training family the run did not train on (the left-out family in E2) | yes |
| `excluded_style` | a test-only style (SDXL anime / illustration) of a trained family | yes |
| `unseen_generator_trained_family` | a trained family's generator absent from the run's training rows (e.g. core_test's held-out generators) | yes |
| `test_only_lineage` | `other_dit`, `unknown_arch` | yes |
| `wild` | Reddit fakes (generator unknown) | yes |

Unions: `genuinely_unseen`, `trained_as_unknown` (outlier exposure + small class) and `all_unknown_generator_class`
(both; the quick-check script's "unseen"). Reals: `known_real_source`, `real_source_exposed_as_unknown_real` (the
exposure sources COCO, YFCC, FFHQ) and `unseen_real_source`.

**Definitions.** Attribution prediction = argmax over all classes. Exact accuracy (known-generator fakes): prediction
equals the class; also reported with the argmax over known generator classes only. Family accuracy: the predicted
class's taxonomy lineage equals the true one (an unknown or real prediction counts as wrong). Macro-F1 over the known
generator classes present (and over all known classes, reals included). Routing: share predicted unknown-generator
(fakes) or unknown-real (reals). Open-set AUROC: each unknown-generator population against the known-generator fakes,
scored by `p_unknown_gen` and by 1 - max known-class probability (max-softmax baseline); `within_set` uses one
evaluation set, `cross_set` pools core_validation + core_test. Head consistency: the binary decision `p_fake >= tau`
against the attribution head's fake mass >= 0.5, and their rank correlation. **Pooled AUROC** = every row of a set,
unbalanced; it is not the balanced per-lineage metric of `analysis.metrics` and the figures. Every metric is per run;
`attribution_summary.csv` gives mean +/- sd over seeds with the seeds used. A metric that cannot be defined (no
positives, no known-generator fakes in the set, a fake-only set) is empty with a `status` saying why. A run whose
class list has no unknown-generator (or unknown-real) class cannot route anything there, so its routing shares, mean
`p_unknown_gen` (`p_unknown_real`) and `p_unknown_gen` AUROCs are empty with status "run has no unknown-generator
class" ("... unknown-real class"), never 0. On the real runs this applies to the E1 single-family `flux2` and `sd35`
runs: their families have three and one generators, so `holdback` held none back and none was below
`min_class_images`.

**Outputs**: `attribution_checks.csv`, `split_generator_groups.csv`, `pooled_auroc.csv`, `head_ablation_pooled.csv`
(both heads on identical rows at their common seeds; `seed_note` says "seed 0 only, sd unavailable" for the E2
ablation), `attribution_closed_set.csv`, `attribution_groups.csv`, `open_set_auroc.csv`, `head_consistency.csv`,
`open_set_loo.csv` (the `e5_open_set` figure's numbers from `analysis.figures.open_set_table`, unchanged, next to the
same held-out family scored against known-generator fakes only), `attribution_summary.csv`,
`e5_check_reconciliation.csv` and `attribution_source.json` (input and output hashes; deleted at the start, written
last).

**The E5 quick-check script** (Muhannad, Dec 8; not committed without his approval) is recomputed in
`e5_check_reconciliation.csv` with its own definitions, next to this module's: table 1 (E0, pooled AUROC from
`metrics.json`, beside the value recomputed from `preds.parquet`), table 2 (E2, held-out family vs all reals,
core_validation, seed 0) and table 3 (both baselines; core_validation + core_test fakes; per seed and mean over the
three seeds). Compare its `e5_check_definition` column with the script's printed output: they should agree. Its
table 3 counts every unknown-generator fake as "unseen", including the outlier-exposure and small-class generators
the model was trained to call unknown, and its AUROC pairs mostly core_test positives with core_validation negatives
(core_test has no known-generator fakes); the `independent` column gives the separated and within-set versions.

**Execution and validation (Dec 8).** First run at 23:49 UTC with `attribution.py` `e312169f...`; corrected
rerun at 00:30 UTC (Dec 9) with `0b226e9b...` after the undefined-metric fix. The rerun is the one committed, in
[`results/attribution/`](../results/attribution/), with `SHA256SUMS_aws.txt` computed on AWS (all 12 files verified
after the download and again after the copy into the repository). Checked before committing:

* **Inputs**: 68 queue-confirmed runs, exactly the ready runs of `results/summary/run_inventory.csv`; every
  `preds.parquet` has the SHA-256 recorded in that run's `results/per_run/<run>/source.json`, and the taxonomy hash
  is the same, so these tables come from the same predictions as the committed per-run metrics. 16 split files,
  `configs/splits.yaml` and the code hashes are recorded in `attribution_source.json`.
* **Checks**: 340 (run, set) rows, all `ok`: no missing, extra, duplicate, label-mismatched or unindexed rows; class
  order, probability vectors, `p_unknown_*` columns and taxonomy correct; the pooled AUROC equals `metrics.json` to
  within 3e-16. The 11 baseline runs (both backbones, both heads, every seed, views N and R) share identical row
  populations on every set; every defined head-ablation row compares identical rows across heads and seeds.
* **Groups**: outlier-exposure generators rebuilt with `holdback` agree with every split; no test fake falls
  outside a group; outlier-exposure generators all have training rows, genuinely unseen ones none.
* **Aggregates**: the 10,766 summary rows were recomputed from the per-run tables with no mismatch.
* **Quick-check script**: every number of its printed output (table 1: four sets x two heads; table 2: seven
  families x two heads; table 3: both backbones, with 12,289 known and 11,898 unknown-class fakes) is reproduced in
  `e5_check_reconciliation.csv`.
* **First run vs rerun**: 8 of the 11 tables byte-identical. The other three differ only in rows of the two runs
  without an unknown-generator class (`single_family_flux2_resnet50_s0`, `single_family_sd35_resnet50_s0`): 53 rows
  of `attribution_groups.csv` (routing 0.0 -> empty, status "partly unavailable"), the status text of 49 rows of
  `open_set_auroc.csv`, and 57 rows of `attribution_summary.csv` (0.0 -> "unavailable for every seed"). No finite
  value changed anywhere. The first run's outputs are not committed.

**Limits.** No energy baseline: the runs saved softmax probabilities, not logits, so it needs a new GPU scoring
pass (not planned). The max-softmax baseline uses the same head, which was itself trained with outlier exposure.
Reals routed to unknown-real cover only the real sources in the evaluation sets (core_validation's reals are LAION
and Pexels, both known classes). The E2 binary ablation and the ConvNeXt-T LOO runs have seed 0 only. Rules for
quoting these numbers are those of section 4; whether the open-set results leave "exploratory" is Modeling's call.

## 5. Run the app on AWS

The command used on Dec 7-8 (GPU, after training finished):

```bash
cd ~/work/fahad/Final-Project-Group2/Code
PYTHONPATH="$HOME/app-venv/lib/python3.13/site-packages:$HOME/dl-venv/lib/python3.13/site-packages" \
  OF_APP_DEVICE=cuda OF_APP_THREADS=2 nice -n 10 ~/app-venv/bin/python -m streamlit run app/Home.py \
  --server.port 8501 --server.address 127.0.0.1 --server.headless true
# Mac, second terminal: ssh -N -L 8501:localhost:8501 <remote host>, then open http://localhost:8501
```

`app-venv` is listed first in `PYTHONPATH` so its pyarrow (26, needed by Streamlit 1.67.0) wins; PyTorch, torchvision
and timm come from `dl-venv`. `--server.address 127.0.0.1` keeps the app reachable only through the tunnel. Use
`OF_APP_DEVICE=cpu` whenever training or another job holds the GPU (`nvidia-smi`); the GPU demo avoids any doubt about
the professor's remark that a model running on the CPU gets zero.

## 6. App testing checklist

Run by hand on Dec 7-8 with the GPU launch above (Detect, Shortcut lens, Stress test, Results). Use your own test
images (a phone photo, an AI image you generated). Do not use OpenFake images outside the instance: the dataset is
CC BY-NC 4.0. Single-image results from these checks are demonstrations, not research results.

| # | Page | Action | Expected |
|---|---|---|---|
| 1 | Home | Open | Default run `baseline_all_families_resnet50_s0` when ready; backbone, experiment, seed, protocol, tau, checkpoint; "Training is still running" until ALL DONE |
| 2 | Sidebar | Open the run list | Every run shows its backbone and status; mock runs say MOCK; runs not in `queue.log` show a warning |
| 3 | Detect | Upload a photo, then an AI image | Uploaded image, the run's view and its 224 crop; P(fake), tau, verdict; top classes; P(unknown generator) captioned exploratory; caption names the run and the device (`cuda`, or "cpu (2 threads)") |
| 4 | Detect | Tick "Also score with the matching convnext_tiny run" | A second row from `baseline_all_families_convnext_tiny_s0` (when ready) |
| 5 | Detect | Upload an image smaller than 256 x 256 | "cannot be scored", no prediction |
| 6 | Detect | Select a run that is still training | "is not a finished, queue-confirmed run ... checkpoint is not loaded", no prediction |
| 7 | Detect | Select a MOCK run (if present) | "no checkpoint", no prediction |
| 8 | Stress | Factor 1.0, JPEG off | Two identical P(fake) values |
| 9 | Stress | JPEG on, quality 50; then factor 0.5 | The stressed P(fake) changes; "the verdict flips" only if it crosses tau |
| 10 | Stress | Tick the E4 JPEG sweep | A curve and table for unchanged, 95, 85, 75, 60, 50; caption says demonstration, not a result |
| 11 | Shortcut lens | Upload a PNG and a JPEG | Header table; metadata verdict (needs scikit-learn 1.9.0); CNN row from the selected run; agree/disagree line |
| 12 | Results -> Figures | Step through every figure | Status label matches `figures_status.csv`; PRELIMINARY while training runs; missing runs listed for partial figures |
| 13 | Results -> Figures | After a run finishes, before rerunning the analysis | OUT OF DATE label |
| 14 | Results -> Summary tables | Open `loo_held_out.csv` | Pending rows counted; OUT OF DATE when runs changed |
| 15 | Results -> Selected run | Pick a ready run | Per-lineage / per-generator table with CIs; an error, not numbers, if its metrics are out of date |
| 16 | All | Watch `nvidia-smi` while scoring | An app process on the GPU only with `OF_APP_DEVICE=cuda` |
| 17 | All | Time the first and later predictions | First load a few seconds (checkpoint), later predictions well under a second |

## 7. Remaining limitations

1. **One execution, findings not yet selected.** All outputs come from the Dec 7-8 execution; the team has not yet
   decided which findings and figures the report and presentation use. Single-image app checks are demonstrations,
   not results.
2. **Size flip pending** (section 1): set names and the reals-side design need Modeling; the flip figure then needs a
   false-positive panel. Until then `SIZE_FLIP_PREFIX` stays unset and any other `@fake*` set is listed, not drawn.
3. **Open set**: the `e5_open_set` figure stays exploratory. `analysis.attribution` (section 4a, `results/attribution/`)
   adds the other E5 metrics; whether they are reported as exploratory is Modeling's call (section 8). No energy baseline
   (logits not saved); the open-set ROC is not drawn.
4. **Not implemented from PLAN.md**: transfer-predictor correlations, release-date analysis (E6 b), open-set ROC,
   LOLO-gap-by-protocol bars, Grad-CAM, top-5 with lineages and P(unknown-real) in Detect, a downscale curve in
   Stress.
5. **Single seeds** for E1, E3 protocols, the LOO ablations and the flip and JPEG passes: their differences need
   the bootstrap CIs, not the point values.
6. **Metadata vs CNN**: exact only if both scored the same row ids; unreadable headers are skipped by the metadata
   model, which makes the comparison provisional. The classifier loads only with scikit-learn 1.9.0 (not on the Mac).
7. **App**: CPU by default (GPU with `OF_APP_DEVICE=cuda`); Stress JPEG uses libjpeg on the CPU while evaluation
   used nvJPEG on the GPU (small pixel differences); views N and R are untested with real checkpoints; downscaling
   calls `etl.views._resize` (private); the app runs on AWS through a tunnel, not on the Mac's Anaconda.
   * **Environment**: `~/app-venv` relies on `~/dl-venv` for PyTorch, torchvision and timm through `PYTHONPATH`
     (section 5); without that `PYTHONPATH`, Detect, Stress and the CNN side of the Shortcut lens report that the
     inference code could not be imported.
   * **Photo orientation**: uploads are not rotated by their EXIF orientation tag, so some phone photos appear
     rotated. This is deliberate consistency, not an app bug: `etl.views.load_rgb` (the dataset pipeline's loader)
     never applies EXIF rotation, so the model sees uploads the way it saw its training images. Changing it is a
     Data-role decision.
   * **Formats**: PNG, JPEG and WebP only; HEIC (iPhone default) is not accepted. Export as JPEG first.
8. **Staleness checks use file times on AWS**: copying `~/of_data/analysis` elsewhere changes them.
9. **Taxonomy**: autoencoder and some lineage entries are marked "verify"; the architecture figure inherits them.
10. **Process**: the dependency merges are local; `main` still needs the PRs (open on Dec 8: #14, #16, #19, #21,
    #22, #24; `analysis/shortcut-lens` has no PR). The course structure check is open (PLAN.md section 16.8:
    `Group_Proposal/` vs the required `Group-Proposal/`, and each member's `firstname-lastname-individual-project/`
    folder).

## 8. Coordination still needed

* **Muhannad**: size-flip sets (name, reals-side design) or confirmation they are dropped; the open-set protocol
  and the meaning of `p_unknown_gen`; whether his E5 quick-check script is committed (not without his approval) and
  whether the group definitions of section 4a match his intent; his open PRs #24 (run queue), #19 (inference API) and #16
  (evaluation).
* **Alexander**: taxonomy entries marked "verify"; whether `views._resize` should become public; the folder-name
  decision.
* **Alexander**: PR #22 (evaluation pools and split files, approved).
* **Team**: reviews of #14 and #21 (Fahad), the `analysis/results` code PR and the `analysis/final-results` results
  PR; which findings and figures go into the report and presentation; who records the app demo. Suggested for
  whoever owns `.gitignore`: ignore `*.parquet`, `*.joblib` and `*.stale.*`, so row-level exports, pickled models
  and retired figures cannot be committed by accident.
