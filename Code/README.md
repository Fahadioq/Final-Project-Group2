# Code

All project code. The data contracts between roles are in
[`common/schemas.py`](common/schemas.py) and the paths in [`common/paths.py`](common/paths.py).

Run every command from the repo root on `Final-Project-Group2` unless noted. Python is `~/dl-venv/bin/python`.
Data lives outside the repo in `~/of_data/` (EBS, durable) and `/mnt/nvme/` (instance store, wiped on
every stop/start). Never commit images, crops, or checkpoints: the data is CC BY-NC 4.0.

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
| 10 | `cd Code && python -m analysis.metrics --run <run_dir>` | partial | Per-generator and per-lineage metrics; transfer matrix and figures pending (metadata baseline: step 10a) |
| 10a | `cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.shortcut_baseline` | ready (needs evaluation pools) | E3.1 metadata-only baseline (CPU; needs the remote's scikit-learn 1.9.0): `results/metadata_*.csv`, classifier in `~/of_data/shortcut/metadata_hgb/`; missing evaluation pools are reported as incomplete |
| 10b | `python Code/inference.py --run <run_dir> <image> ...` | ready | Score image files with a trained run; the app uses `inference.load(run_dir).predict(pil_image)` |
| 11 | `cd Code && streamlit run app/Home.py` | partial | Streamlit app skeleton; live inference pending |

ETL controls: stop gracefully with `touch ~/of_data/manifests/STOP` (delete the file before resuming);
resume by re-running the same command; check progress with `tail -f ~/of_data/logs/etl_*.log`;
`--dry-run` prints the current per-bucket thresholds (for an evaluation pool: its plan, without saving it).

Tests: `cd Code && ~/dl-venv/bin/python -m tests.test_etl` (Data), `python -m tests.test_data` (Modeling data path), `python -m tests.test_models` (two-head detector), `python -m tests.test_train` (training and run directories), `python -m tests.test_evaluate` (evaluation), `python -m tests.test_inference` (inference API), `python -m tests.test_analysis` (Analysis), and `python -m tests.test_app` (App).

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
| `analysis/`, `app/` | Analysis & App | metrics, shortcut baseline, transfer matrix, figures, mock runs, Streamlit app |
| `tests/` | each role, its own files | `test_etl.py`, `test_data.py`, `test_models.py`, `test_train.py`, `test_evaluate.py`, `test_inference.py`, `test_analysis.py`, `test_app.py` |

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
