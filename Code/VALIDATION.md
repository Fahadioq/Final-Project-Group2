# Final validation, results workflow and limitations (Analysis & App)

State at commit `412716d` on `analysis/results` (Phase 4). Training continues until Monday night (Dec 7), so **no
research result exists yet**: every number the pipeline produces stays PRELIMINARY until `queue.log` ends with
`ALL DONE`. All test results below come from synthetic stores and tiny stand-in runs; they check the pipeline, not
the science.

`analysis/results` also contains two branches merged locally **for integration and testing only**:
`origin/analysis/shortcut-lens` (`d970c1b`) and `origin/model/run-experiments` (`c0a4973`). They still need their
own PR reviews into `main`.

## 1. Review against PLAN.md

Legend: **Implemented**: code and tests done, results pending real runs. **Pending**: planned, waiting on an input
or a decision. **Cancelled**: dropped by team decision. **Exploratory**: implemented, but not a reported result
until its protocol is confirmed. **Not implemented**: in PLAN.md, not built (no time; listed so the report does not
claim it).

### Experiments (PLAN section 7)

| ID | PLAN.md | Runs queued (`scripts/run_experiments.sh`) | Analysis and figures | Status |
|---|---|---|---|---|
| E0 | In-distribution baseline; ResNet-50 x 3 seeds, ConvNeXt-T x 3 seeds | 6 runs | `transfer_matrix.csv` (baseline rows), `e0_baseline_per_lineage`, `architecture` | Implemented. The comparison with the paper's SwinV2 numbers is written by hand in the report |
| E1 | Train on one lineage, score every lineage | 7 families + `sdxl_with_anime` style ablation, seed 0 | `transfer_matrix.csv`, `transfer_<metric>_<variant>.csv`, `e1_transfer_auroc`, `style_ablation.csv`, `e1_style_ablation` | Implemented |
| E2 | Leave one lineage out; 3 seeds ResNet-50 + 1 ConvNeXt-T | 21 + 7 runs | `loo_gaps.csv`, `loo_held_out.csv` (matching seeds only), `e2_loo_held_out`, `e2_loo_gap_heatmap`, `e2_flux2` | Implemented |
| E3.1 | Metadata-only classifier | classifier trained (scikit-learn 1.9.0) | `--evaluate-only` on the CNN baseline's exact test rows; `e3_metadata_vs_cnn` (row ids checked), `e3_metadata_importance` | Implemented. Becomes "not comparable (shared rows only)" if row ids differ |
| E3.2 | Pixel protocols C+FE, N, R for E0 and E2 | seed 0: baseline + 7 LOO per protocol | `e3_protocols` | Implemented. Optional plain C (no FE) not queued |
| E3.3 format flip | JPEG on fakes only | `@fakejpeg75` on baseline s0 + 7 LOO s0 | `e3_flip_tests` | Implemented. Q is fixed at 75 (LAION reals' median), not matched per image |
| E3.3 size flip | Density-cap **reals** only; watch false positives | not in the queue | none | **Pending**: needs Modeling to add the sets and confirm their name. The current flip figure plots fake detection rates, so a reals-side flip also needs a false-positive panel |
| E4 JPEG | Q in {none, 95, 85, 75, 60, 50} on E0/E2 models | baseline s0 + 7 LOO s0 | `e4_jpeg_robustness` | Implemented |
| E4 resize | Stored C x0.75 / C x0.5 views | - | none (the app's downscale slider is a one-image demonstration) | **Cancelled**: the views were not prepared |
| E5 binary ablation | Binary-only head for E0 (3 seeds) and E2 (1 per lineage) | 3 + 7 runs | `e5_binary_vs_two_head` | Implemented |
| E5 open set | Macro-F1, unknown-detection AUROC vs max-softmax/energy, lineage-level attribution accuracy, head consistency | (head trained in every run) | `e5_open_set`: AUROC of `p_unknown_gen`, held-out-family fakes vs seen-family fakes | **Exploratory** until Modeling confirms the protocol. The other open-set metrics and the open-set ROC are **not implemented** |
| E6 (a) | Forward in time: every model on the v2.1 supplements | scored when the split files hold `test:supplement_*` roles | supplement sets appear in every table and figure that has them (fake-only sets as detection rate at tau) | Implemented; coverage depends on which evaluation pools are in the split files |
| E6 (b) | Release-date cutoffs (stretch) | - | none | **Not implemented** |
| Transfer predictors | Spearman correlation of E1 transfer with shared autoencoder, denoiser, access, release-date gap | - | `architecture` is descriptive only | **Not implemented**; the taxonomy's autoencoder entries are still marked "verify" |

Planned run count: 68 training runs + 8 robustness passes = 76 entries (`missing_runs.csv` lists each with its
current status).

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
* The app runs the CNN on the CPU by default while training holds the GPU (section 5).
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
   ~/app-venv/bin/python -c "import torch, torchvision, timm; print('app-venv', torch.__version__, torchvision.__version__, timm.__version__)"
   ```
   Expected: dl-venv torch 2.13.0, timm 1.0.31, scikit-learn 1.9.0, pandas 3.0.5, pyarrow 25.0.0; app-venv
   Streamlit 1.67.0, scikit-learn 1.9.0, pyarrow 26.x. If the third command fails, `~/app-venv` lacks torch, torchvision or
   timm: Detect, Stress and the CNN side of the Shortcut lens then show "could not be imported" and no prediction.
   Adding them (the pins in `requirements-app.txt`) is a separate, team-approved step.

## 3. Validate on AWS

Run while training continues: everything on the CPU (`CUDA_VISIBLE_DEVICES=""`, so no test grabs the GPU outside
the shared lock) and under `nice`.

```bash
cd ~/work/fahad/Final-Project-Group2/Code
tail -3 ~/of_data/logs/runs/queue.log
~/dl-venv/bin/python -m analysis.run_catalog | tail -30           # status of every run directory
export CUDA_VISIBLE_DEVICES=""
for t in test_etl test_analysis test_transfer_matrix test_figures test_shortcut_baseline test_inference test_evaluate; do
  nice -n 10 ~/dl-venv/bin/python -m tests.$t 2>&1 | tail -1
done
nice -n 10 ~/app-venv/bin/python -m tests.test_app 2>&1 | tail -1
unset CUDA_VISIBLE_DEVICES
```

Expected: 9, 17, 13, 11, "15 tests passed, 0 skipped", 5, 3 and 32 tests passed. `test_app` and `test_inference`
train tiny CPU models; they take a few minutes and about 1-2 GB of RAM.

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

Then download `~/of_data/analysis/figures/` and `~/of_data/analysis/summary/` with PyCharm. Reviewed small CSVs go
to `results/` through a PR (no images of the dataset, no checkpoints); figures go into the report and the slides.

## 5. Run the app on AWS

```bash
cd ~/work/fahad/Final-Project-Group2/Code
OF_APP_DEVICE=cpu OF_APP_THREADS=2 nice -n 10 ~/app-venv/bin/python -m streamlit run app/Home.py \
  --server.port 8501 --server.address 127.0.0.1 --server.headless true
# Mac, second terminal: ssh -N -L 8501:localhost:8501 <remote host>, then open http://localhost:8501
```

`--server.address 127.0.0.1` keeps the app reachable only through the tunnel. The CPU default leaves the GPU to
training. For the presentation, once `queue.log` shows `ALL DONE` and `nvidia-smi` shows nothing else running,
restart with `OF_APP_DEVICE=cuda` so the demo also runs on the GPU. Training runs on the GPU either way; a GPU demo
avoids any doubt about the professor's remark that a model running on the CPU gets zero.

## 6. App testing checklist

Use your own test images (a phone photo, an AI image you generated). Do not use OpenFake images outside the
instance: the dataset is CC BY-NC 4.0.

| # | Page | Action | Expected |
|---|---|---|---|
| 1 | Home | Open | Default run `baseline_all_families_resnet50_s0` when ready; backbone, experiment, seed, protocol, tau, checkpoint; "Training is still running" until ALL DONE |
| 2 | Sidebar | Open the run list | Every run shows its backbone and status; mock runs say MOCK; runs not in `queue.log` show a warning |
| 3 | Detect | Upload a photo, then an AI image | Uploaded image, the run's view and its 224 crop; P(fake), tau, verdict; top classes; P(unknown generator) captioned exploratory; caption names the run and "cpu (2 threads)" |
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
| 16 | All | Watch `nvidia-smi` while scoring | No app process on the GPU (CPU default) |
| 17 | All | Time the first and later predictions | First load a few seconds (checkpoint), later predictions well under a second on the CPU |

## 7. Remaining limitations

1. **No real results yet.** Everything depends on the training queue finishing; partial queues give partial
   figures, labelled as such.
2. **Size flip pending** (section 1): set names and the reals-side design need Modeling; the flip figure then needs a
   false-positive panel. Until then `SIZE_FLIP_PREFIX` stays unset and any other `@fake*` set is listed, not drawn.
3. **Open set exploratory and incomplete**: only one AUROC; PLAN.md's other open-set metrics and the ROC are not
   implemented.
4. **Not implemented from PLAN.md**: transfer-predictor correlations, release-date analysis (E6 b), open-set ROC,
   LOLO-gap-by-protocol bars, Grad-CAM, top-5 with lineages and P(unknown-real) in Detect, a downscale curve in
   Stress.
5. **Single seeds** for E1, E3 protocols, the LOO ablations and the flip and JPEG passes: their differences need
   the bootstrap CIs, not the point values.
6. **Metadata vs CNN**: exact only if both scored the same row ids; unreadable headers are skipped by the metadata
   model, which makes the comparison provisional. The classifier loads only with scikit-learn 1.9.0 (not on the Mac).
7. **App**: CPU by default; Stress JPEG uses libjpeg on the CPU while evaluation used nvJPEG on the GPU (small
   pixel differences); views N and R are untested with real checkpoints; downscaling calls `etl.views._resize`
   (private); the app needs the app-venv packages and runs on AWS through a tunnel, not on the Mac's Anaconda.
8. **Staleness checks use file times on AWS**: copying `~/of_data/analysis` elsewhere changes them.
9. **Taxonomy**: autoencoder and some lineage entries are marked "verify"; the architecture figure inherits them.
10. **Process**: the two dependency merges are local; `main` still needs the PRs. The course structure check is
    open (PLAN.md section 16.8: `Group_Proposal/` vs the required `Group-Proposal/`, and each member's
    `firstname-lastname-individual-project/` folder).

## 8. Coordination still needed

* **Muhannad**: size-flip sets (name, reals-side design) or confirmation they are dropped; the open-set protocol
  and the meaning of `p_unknown_gen`; PR for `model/run-experiments`.
* **Alexander**: taxonomy entries marked "verify"; whether `views._resize` should become public; the folder-name
  decision.
* **Team**: PR reviews for `analysis/shortcut-lens`, the Phase 1-5 work and the integration merges; who records the
  app demo.
