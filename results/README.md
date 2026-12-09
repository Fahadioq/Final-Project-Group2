# Research outputs (Dec 7-8, 2026 execution)

Aggregate outputs of the analysis pipeline in `Code/analysis/`, from the execution on the course AWS instance
described in [`Code/VALIDATION.md`](../Code/VALIDATION.md): 68 of 68 training runs and 8 of 8 robustness passes,
code deployed from `analysis/results` at `d4e0dc5`. Only small aggregate tables, figures and their status files are
here. No dataset images, checkpoints or row-level predictions (OpenFake is CC BY-NC 4.0).

This folder records what was produced and its status. Which findings go into the report and the presentation is a
team decision and is not recorded here.

## Provenance

* **Source.** The files were produced on AWS under `~/of_data/analysis/`, copied to a local folder
  (`OpenFake_Final_Results`), and from there into this repository on Dec 8, 2026, unchanged.
* **Verified against the AWS originals (Dec 9, 2026, UTC).** The checksums made when the files were first copied
  off AWS were not kept, so the committed manifest served as the reference: `provenance/SHA256SUMS_aws_reference.txt`
  is `provenance/SHA256SUMS_local.txt` with the `per_run/` prefix removed (on AWS the per-run folders sit directly in
  `~/of_data/analysis/`), otherwise byte-identical. Checked on AWS in `~/of_data/analysis/`, all 258 files passed
  with no failure (`provenance/aws_verification.log`), so the committed files are byte-identical to the AWS files.
  Details and what this does not cover: [`provenance/README.md`](provenance/README.md).
* **Completion.** The run log (`~/of_data/logs/runs/queue.log`) is not in the repository; completion is recorded by
  `figures/missing_runs.csv` (76 of 76 planned runs and robustness passes ready) and `summary/run_inventory.csv`
  (68 ready runs; 5 smoke tests excluded).
* **Checks run on the local copy before it was committed:**
  * the six E3.1 outputs match the SHA-256 hashes the evaluation recorded when it wrote them
    (`metadata/metadata_eval_source.json`, `outputs_sha256`; five are committed, the row-level
    `metadata_preds.parquet` is not);
  * every figure listed in `figures/figures_status.csv` exists, as a PNG and PDF pair, with valid file signatures;
  * the 68 per-run folders are exactly the ready runs of `summary/run_inventory.csv`, each with its three files, all
    computed with the same taxonomy (identical hash), 1,000 bootstrap resamples and seed;
  * the files were written in pipeline order (per-run tables, metadata, summary, figures), so none is out of date;
  * no mock rows, no stale (`*.stale.*`) files, no duplicates.
* **`provenance/SHA256SUMS_local.txt` is generated locally**, on Dec 8, 2026, from the 258 copied files when they
  were added here. It lets anyone verify these files from now on
  (`cd results && shasum -a 256 -c provenance/SHA256SUMS_local.txt`); the AWS check above ties those same hashes
  to the files on AWS.

## Contents

| Path | Written by | Contents |
|---|---|---|
| `summary/` | `analysis.transfer_matrix` | `run_inventory.csv` (every run directory and its status), `coverage.csv` (runs, seeds and sets per experiment and variant), `transfer_matrix.csv` and `transfer_<auroc\|f1>_<backbone>_<protocol>_<head>.csv` (E1, with the E0 baseline row), `loo_gaps.csv` (E2 gaps against the baseline of the same variant and seed, every test lineage), `loo_held_out.csv` (E2 held-out lineage only), `style_ablation.csv` (SDXL with vs without anime/illustration) |
| `metadata/` | `analysis.shortcut_baseline --evaluate-only` | E3.1 metadata-only classifier on the CNN baseline's exact test rows: `metadata_metrics.csv` (per set), `metadata_per_lineage.csv`, `metadata_per_generator.csv`, `metadata_importance.csv` (permutation importance), `metadata_single_feature.csv` (best single-feature rules), `metadata_eval_source.json` (classifier, tau, split and taxonomy hashes, row coverage, output hashes) |
| `figures/` | `analysis.figures` | 14 figures as PNG and PDF; `figures_status.csv` (status, runs plotted, missing combinations); `missing_runs.csv` (every planned run and its status); `metadata_vs_cnn.csv` and `metadata_vs_cnn_coverage.csv` (E3.1 vs CNN on identical rows) |
| `per_run/<run_id>/` | `analysis.metrics` | For each of the 68 runs: `per_lineage.csv` and `per_generator.csv` (balanced per-group metrics with 95% bootstrap CIs on every evaluation set the run was scored on) and `source.json` (hashes of the predictions and taxonomy used). The 8 robustness runs (`baseline_all_families_resnet50_s0` and the seven `leave_one_out_without_*_resnet50_s0`) also have the JPEG sets (`<set>@jpeg<Q>`) and the format-flip sets (`<set>@fakejpeg75`) |
| `attribution/` | `analysis.attribution` | E5 attribution and open-set tables, `attribution_source.json` and `SHA256SUMS_aws.txt` (see below) |
| `provenance/` | locally and on AWS | `SHA256SUMS_local.txt` (checksums of the 258 files), `SHA256SUMS_aws_reference.txt` and `aws_verification.log` (the check of those files on AWS), and a README explaining what they do and do not prove |
| `census_core_train.csv`, `header_summary_core_train.csv`, `splits_summary.csv` | `etl.census`, `etl.make_splits` | Data role's earlier summaries (unchanged) |

Run ids follow `<split>_<backbone>_s<seed>[_binary|_viewN|_viewR]`.

**Unscheduled evaluation sets.** Three runs carry sets that `Code/scripts/run_experiments.sh` does not schedule, and
how they were produced is not recorded here: `baseline_all_families_resnet50_s0` also has JPEG quality 65
(`<set>@jpeg65`), and `baseline_all_families_resnet50_s0_viewN` and `_viewR` have the format flip
(`<set>@fakejpeg75`) on all five sets. No figure uses them; they appear only in those runs' per-run tables.

## Figure status (`figures/figures_status.csv`)

None of the figures is preliminary: every planned run had finished when they were drawn.

| Figure | Status | Runs plotted |
|---|---|---:|
| `e0_baseline_per_lineage` | drawn | 6 |
| `e1_transfer_auroc` | drawn | 10 |
| `e1_style_ablation` | drawn | 2 |
| `e2_loo_held_out` | drawn | 24 |
| `e2_loo_gap_heatmap` | drawn | 24 |
| `e2_flux2` | drawn | 6 |
| `e3_flip_tests` | **partial**: format flip (`fakejpeg75`) only; the size flip was never run | 8 |
| `e3_protocols` | drawn | 24 |
| `e3_metadata_vs_cnn` | drawn: row ids identical for every compared run and set | 3 |
| `e3_metadata_importance` | drawn | - |
| `e4_jpeg_robustness` | drawn | 8 |
| `e5_binary_vs_two_head` | drawn | 20 |
| `e5_open_set` | **exploratory**: protocol not confirmed; not a reported result | 21 |
| `architecture` | drawn (descriptive; taxonomy entries marked "verify") | 3 |

## Metadata vs CNN row coverage (`figures/metadata_vs_cnn_coverage.csv`)

For all six E0 runs (ResNet-50 and ConvNeXt-T, seeds 0-2) and all five evaluation sets, the metadata classifier
and the CNN scored exactly the same row ids, with no label mismatch (30 of 30 pairs exact):

| Set | Rows |
|---|---:|
| `core_validation` | 26,060 |
| `core_test` | 16,111 |
| `reddit_test` | 14,611 |
| `supplement_edit` | 6,395 |
| `supplement_t2i` (fakes only: detection rate at tau) | 4,000 |

## E5 attribution outputs (`attribution/`)

Written by `analysis.attribution` on AWS on Dec 8 (corrected rerun at 00:30 UTC on Dec 9, code `0b226e9b...`), from
the same 68 runs: every run's `preds.parquet` hash equals the one in its `per_run/<run>/source.json`. Definitions,
checks and the full validation are in [`Code/VALIDATION.md`](../Code/VALIDATION.md) section 4a.

* **Provenance.** `attribution/SHA256SUMS_aws.txt` was computed **on AWS** before the download, so this folder can
  be checked against the AWS originals directly:
  `cd results/attribution && shasum -a 256 -c SHA256SUMS_aws.txt` (12 files). `attribution_source.json` records the
  hashes of every input (predictions, model cards, configs, metrics, split files, taxonomy, `splits.yaml`, code)
  and of every output. This folder is not in `provenance/SHA256SUMS_local.txt`, which still covers exactly the 258
  files above, unchanged.
* **Status.** 68 runs, 340 (run, set) checks, all `ok`; the E5 quick-check script's printed numbers are reproduced
  in `e5_check_reconciliation.csv`. Empty values are undefined, with a `status` saying why (for example no reals,
  no known-generator fakes in the set, or a run without an unknown-generator class).
* **Contents.** `attribution_checks.csv`, `split_generator_groups.csv`, `pooled_auroc.csv`, `head_ablation_pooled.csv`,
  `attribution_closed_set.csv`, `attribution_groups.csv`, `open_set_auroc.csv`, `head_consistency.csv`,
  `open_set_loo.csv`, `attribution_summary.csv`, `e5_check_reconciliation.csv`, `attribution_source.json`.
* **Reading them.** AUROCs here are pooled (every row of a set, unbalanced) or open-set AUROCs, labelled as such;
  they are not the balanced per-lineage metrics in `summary/` and `per_run/`. Open-set AUROCs are within one set
  (`within_set`) or pooled over core_validation + core_test (`cross_set`). Outlier-exposure and small-class
  generators (trained with the unknown-generator target) are kept apart from genuinely unseen ones. The
  `e5_open_set` figure stays exploratory; which E5 results the report uses is a team decision.

## Not in the repository (kept on AWS)

Checkpoints and run directories (`~/of_data/runs/`), row-level predictions (`preds.parquet`,
`metadata_preds.parquet`), the pickled metadata classifier, views, the image index, split parquets, and logs. Dataset
resize robustness (C x0.75 / C x0.5) was cancelled and has no outputs.

The app's Results page reads these outputs from `~/of_data/analysis/` on AWS; its "Repository results/" tab lists
only the CSV files at the top of this folder.
