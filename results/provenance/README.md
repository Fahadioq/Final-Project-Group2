# Provenance of `results/`

These files cover the 258 research outputs in `summary/`, `metadata/`, `figures/` and `per_run/`. The E5 folder
`attribution/` carries its own checksums, computed on AWS (`attribution/SHA256SUMS_aws.txt`).

| File | Made | Contents |
|---|---|---|
| `SHA256SUMS_local.txt` | locally, Dec 8, 2026, when the 258 files were added to this repository from the local copy `OpenFake_Final_Results` | SHA-256 of every file; paths relative to `results/` |
| `SHA256SUMS_aws_reference.txt` | derived from `SHA256SUMS_local.txt` | the same 258 lines with the `per_run/` prefix removed, because on AWS the per-run folders sit directly in `~/of_data/analysis/` (`~/of_data/analysis/<run_id>/`); otherwise byte-identical |
| `aws_verification.log` | on AWS, Dec 9, 2026 (UTC), after the E5 attribution rerun | output of `sha256sum -c SHA256SUMS_aws_reference.txt` run in `~/of_data/analysis/`: 258 lines, every one `OK` |

Verify, from the repository root:

```bash
cd results && shasum -a 256 -c provenance/SHA256SUMS_local.txt                           # the committed files
sed 's#  per_run/#  #' provenance/SHA256SUMS_local.txt | cmp - provenance/SHA256SUMS_aws_reference.txt \
  && echo "reference = local manifest without per_run/"
grep -c ': OK$' provenance/aws_verification.log; grep -vc ': OK$' provenance/aws_verification.log   # 258 and 0
```

**What this shows.** Every committed file has the same SHA-256 as the corresponding file on AWS at the time of the
check, and has not changed since it was added here. Together: the 258 committed files are byte-identical to the
AWS outputs.

**What it does not show.**

* The check was made after the fact. The checksums made when the files were first copied off AWS were temporary and
  are not available, so the AWS files were checked against the committed hashes rather than the other way round.
* `aws_verification.log` is the verbatim output of `sha256sum -c`; it records no host, directory or time itself (the
  date above is when it was written). The directory is implied by its paths, which are relative to
  `~/of_data/analysis/`.
* The run log `~/of_data/logs/runs/queue.log` is not in the repository. Completion is recorded by
  `figures/missing_runs.csv` (76 of 76 planned runs and passes ready) and `summary/run_inventory.csv`.

**Also checked before the files were committed** (details in [`../README.md`](../README.md)): the E3.1 outputs match
the hashes recorded by the evaluation itself (`metadata/metadata_eval_source.json`); the per-run tables, summaries
and figures are mutually consistent and were written in pipeline order.
