# Code

All project code. The data contracts between roles are in
[`common/schemas.py`](common/schemas.py) and the paths in [`common/paths.py`](common/paths.py).

Run every command from the repo root on `Final-Project-Group2` unless noted. Python is `~/dl-venv/bin/python`.
Data lives outside the repo in `~/of_data/` (EBS, durable) and `/mnt/nvme/` (instance store, wiped on
every stop/start). Never commit images, crops, or checkpoints: the data is CC BY-NC 4.0.

[`VALIDATION.md`](VALIDATION.md): status against PLAN.md (completed, pending, cancelled, exploratory), AWS
deployment and validation commands, the workflow for the real results and figures, the app testing checklist,
and the remaining limitations.

## Run order

| Step | Command | Status | What it does |
|---|---|---|---|
| 0 | `bash Code/scripts/mount_nvme.sh` | ready | Mount the instance store at `/mnt/nvme` (every session; formats it only if blank) |
| 1 | `bash Code/scripts/run_etl.sh A` (inside tmux) | ready | Pass A: stream 150 `core/train` shards, index every row, keep views of a stratified subset |
| 2 | `bash Code/scripts/run_etl.sh B` (inside tmux) | ready | Pass B: the remaining 458 shards; tops up rare buckets, completes the census |
| 3 | `cd Code && python -m etl.census --pool core_train` | ready | Census-gate tables in `results/` |
| 4 | `cd Code && python -m etl.contact_sheet --model tiny-random-sana --out ~/of_data/logs/sana.png` | ready | Visual check of a model string (Phase 0) |
| 5 | `bash Code/scripts/run_etl.sh <pool>` (inside tmux), one pool at a time: `core_validation`, `core_test`, `reddit_test`, `supplement_t2i`, `supplement_edit` | ready | Evaluation pools: the same ETL with a fixed per-pool plan from a metadata-only prescan (`configs/etl_eval.yaml`); `supplement_edit` also stores each edit's source photo |
| 6 | `cd Code && python -m etl.make_splits` | ready | Split files `baseline/all_families`, `single_family/<family>` (+ `sdxl_with_anime`), `leave_one_out/without_<family>`, and `results/splits_summary.csv`; rules in `configs/splits.yaml`. Re-run after each evaluation pool to add its `test:<pool>` role |
| 7 | `bash Code/scripts/stage_data.sh C R` | ready | Copy views from EBS to NVMe before training |
| 8 | `bash Code/scripts/gpu_run.sh python Code/train.py --split <split.parquet> --run-id <name>` | ready | Train (queued behind the shared GPU lock); settings in `configs/train_base.yaml`, override with `--set key=value`; `--standin` checks the pipeline on synthetic data |
| 9 | `python Code/evaluate.py --run <run_dir> --split <split.parquet>` | ready | Scores every `test:<set>` role into the run's `preds.parquet`; `--jpeg Q ...` adds `<set>@jpeg<Q>` (E4), `--jpeg-fakes Q ...` adds `<set>@fakejpeg<Q>` (E3 format flip) |
| 9b | `bash Code/scripts/stage_data.sh C R N && PYTHON=~/dl-venv/bin/python bash Code/scripts/run_experiments.sh` (inside tmux) | ready | Every experiment: E0 and E2 with 3 seeds and ConvNeXt-T, E1, E5 binary-only ablation, E3 protocols N and R, then E4 JPEG sweep and format flip; finished runs are skipped on re-run; progress in `~/of_data/logs/runs/queue.log` |
| 9c | `python Code/inference.py --run <run_dir> <image> ...` | ready | Score image files with a trained run; the app uses `inference.load(run_dir).predict(pil_image)` |
| 10 | `cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.metrics --all` | ready | Per-generator and per-lineage metrics for every finished run (`analysis.run_catalog`: `done` in `logs/runs/queue.log`, all run files present, not smoke or mock) into `~/of_data/analysis/<run_id>/`; incremental (a run is recomputed when its `preds.parquet` or the taxonomy CSV changes, by content hash), so rerun it as runs finish (`--force` recomputes, `--run <dir>` scores single runs). `python -m analysis.run_catalog` prints the inventory |
| 10a | `cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.shortcut_baseline --evaluate-only` | ready | E3.1 metadata-only baseline, evaluation only (CPU; needs the scikit-learn version the classifier was saved with, 1.9.0 on the remote): the saved classifier in `~/of_data/shortcut/metadata_hgb/` and its tau, never retrained or written, on the test rows of `splits/baseline/all_families.parquet` (the CNN baseline's images); set, lineage and generator metrics, the scored rows (`metadata_preds.parquet`), permutation importance and single-feature rules into `~/of_data/analysis/metadata/`. Without `--evaluate-only` it trains the classifier (done once; writes `results/metadata_*.csv`) |
| 10b | `cd Code && ~/dl-venv/bin/python -m analysis.transfer_matrix` | ready | E1 transfer matrix (core_validation primary, other sets too), E2 leave-one-out gaps against the baseline of the same variant and seed (seeds without a matching baseline run are listed as pending), SDXL style ablation, run inventory and coverage, into `~/of_data/analysis/summary/`; copy reviewed tables to `results/` |
| 10c | `cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.figures` | ready | Report figures (E0-E5, E3.1 metadata vs CNN, architecture) from queue-confirmed runs into `~/of_data/analysis/figures/`, with `figures_status.csv` (drawn / partial / pending / not comparable, and the runs used) and `missing_runs.csv` (every run `scripts/run_experiments.sh` plans); stamped PRELIMINARY until `queue.log` has ALL DONE. The metadata-vs-CNN figure checks row ids against each baseline run's `preds.parquet` (`metadata_vs_cnn_coverage.csv`). If they differ, the figure is drawn on one common set of rows per backbone and set and marked PROVISIONAL, not a full-set comparison; runs whose labels disagree with the metadata rows are excluded and flagged. A figure missing any planned run, seed, family or JPEG quality is `partial`, with the missing combinations listed. Run `analysis.metrics --all` first. Dataset resize robustness was cancelled; the size flip stays pending until its set name is confirmed (`SIZE_FLIP_PREFIX`); the open-set figure is exploratory until its protocol is confirmed |
| 10d | `cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.attribution` | ready (executed Dec 8; outputs in `results/attribution/`) | E5 attribution and open-set metrics from saved predictions only (no GPU, no checkpoints): row-coverage, label, class-order and taxonomy checks per run and set (`attribution_checks.csv`; a failed check stops the step unless `--keep-going`, which leaves that run and set out); pooled (unbalanced) AUROC and the two-heads vs binary-only ablation on identical rows at common seeds; closed-set exact / family accuracy and macro-F1; routing and `p_unknown_gen` / max-softmax AUROC per fake group, with outlier-exposure and small-class generators kept apart from genuinely unseen ones and within-set AUROC apart from cross-set; unknown-real routing; head consistency; mean +/- sd over seeds; and the E5 quick-check script's three tables recomputed next to these definitions. Writes `~/of_data/analysis/attribution/` (`attribution_source.json` last). Definitions and limits: `VALIDATION.md` section 4a |
| 11 | `cd Code &&` the launch command below | ready | Streamlit app. Detect and Stress test score images live with the selected run's own checkpoint (finished, queue-confirmed runs only) through `inference.py` (the run's view from `etl/views.py`, its crop and tau; Stress JPEG with `data/gpu_aug.jpeg`, as evaluation). CPU by default (`OF_APP_DEVICE=cuda` for the GPU once no training runs), `OF_APP_THREADS` CPU threads (default 2). No prediction without the run's checkpoint: never another run or mock numbers. Shortcut lens compares the E3.1 metadata-only verdict with the CNN. Results shows the `analysis.figures`, `analysis.transfer_matrix` and `analysis.metrics` outputs labelled complete, partial, preliminary, exploratory or provisional, and OUT OF DATE when their inputs changed after they were written. Needs `requirements-app.txt` |

App on the remote: the existing `~/app-venv` (Streamlit 1.67.0, pyarrow 26, scikit-learn 1.9.0) supplies its own packages, and PyTorch, torchvision and timm come from `~/dl-venv` through `PYTHONPATH`, with `~/app-venv` listed first so its pyarrow wins; neither venv is modified. The launch used on Dec 7 (GPU, after training finished):

```bash
cd ~/work/fahad/Final-Project-Group2/Code
PYTHONPATH="$HOME/app-venv/lib/python3.13/site-packages:$HOME/dl-venv/lib/python3.13/site-packages" \
  OF_APP_DEVICE=cuda OF_APP_THREADS=2 nice -n 10 ~/app-venv/bin/python -m streamlit run app/Home.py \
  --server.port 8501 --server.address 127.0.0.1 --server.headless true
```

Use `OF_APP_DEVICE=cpu` while training holds the GPU. On the Mac: `ssh -N -L 8501:localhost:8501 <remote>`, then http://localhost:8501. Each member uses their own port (8501/8502/8503). The app loads checkpoints only from finished, queue-confirmed runs.

ETL controls: stop gracefully with `touch ~/of_data/manifests/STOP` (delete the file before resuming);
resume by re-running the same command; check progress with `tail -f ~/of_data/logs/etl_*.log`;
`--dry-run` prints the current per-bucket thresholds (for an evaluation pool: its plan, without saving it).

Tests: `cd Code && ~/dl-venv/bin/python -m tests.test_etl` (Data), `python -m tests.test_data` (Modeling data path), `python -m tests.test_models` (two-head detector), `python -m tests.test_train` (training and run directories), `python -m tests.test_evaluate` (evaluation), `python -m tests.test_inference` (inference API), `python -m tests.test_analysis`, `python -m tests.test_transfer_matrix`, `python -m tests.test_figures` and `python -m tests.test_attribution` (Analysis), and `python -m tests.test_app` (App).

E3.1 tests (synthetic fixtures): `cd Code && python -m tests.test_shortcut_baseline`. Tests that fit the classifier need scikit-learn with `fit(X_val, y_val)` and print SKIPPED otherwise; run the full suite with `~/dl-venv/bin/python` on the remote before review.

Loader benchmark: `cd Code && python -m data.memmap_dataset` (synthetic store) or `--split <split.parquet>` (real views).

## Layout and ownership

| Path | Owner | Contents |
|---|---|---|
| `common/` | shared (changes reviewed by another role) | `schemas.py` (index, split, run, prediction contracts), `paths.py` |
| `etl/` | Data | `stream.py` (pass driver), `shard.py` (per-shard worker), `selection.py` (hash-threshold sampler), `views.py` (C/N/R recipes), `header_feats.py`, `census.py`, `contact_sheet.py`, `make_splits.py` |
| `taxonomy/` | Data | `generator_taxonomy.csv`: model string -> canonical name, lineage, denoiser, autoencoder (draft; verify) |
| `configs/` | each role, its own files | `etl_core_train.yaml` (caps, view recipe, runtime), `etl_eval.yaml` (evaluation pools), `splits.yaml` (census-gate decisions and split rules) |
| `scripts/` | Data (Modeling: `run_experiments.sh`) | `mount_nvme.sh`, `run_etl.sh`, `stage_data.sh`, `gpu_run.sh`, `run_experiments.sh` |
| `data/`, `models/`, `train.py`, `evaluate.py`, `inference.py` | Modeling | loader (`memmap_dataset.py`), GPU augmentation (`gpu_aug.py`), synthetic stand-in store for testing (`standin.py`), backbones, two-head model (`models/`), training (`train.py`, `configs/train_base.yaml`), run directories and shared prediction code (`models/runs.py`), evaluation, inference API |
| `analysis/`, `app/` | Analysis & App | metrics, shortcut baseline, transfer matrix, figures, E5 attribution, mock runs, Streamlit app |
| `tests/` | each role, its own files | `test_etl.py`, `test_data.py`, `test_models.py`, `test_train.py`, `test_evaluate.py`, `test_inference.py`, `test_analysis.py`, `test_shortcut_baseline.py`, `test_transfer_matrix.py`, `test_figures.py`, `test_attribution.py`, `test_app.py` |

## Data on disk

```
~/of_data/
  manifests/core_train_passes.json   fixed Pass A / Pass B shard lists
  manifests/<pool>.jsonl             one line per finished shard (thresholds used + per-bucket counts)
  manifests/<pool>_plan.json         evaluation pools: files, row counts and fixed thresholds
  index/<pool>/<shard>.parquet       one row per streamed image (common.schemas.INDEX_SCHEMA)
  views/{C,R,N}/<pool>/<shard>.npy   uint8 [n, 256, 256, 3]; rows addressed by index view_off / n_off
  splits/<experiment>/<variant>.parquet   split files (common.schemas.SPLIT_SCHEMA)
  logs/
/mnt/nvme/landing/                   raw parquet shards, deleted after processing
```
