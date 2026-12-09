# Fahad Aloqayli: individual project (Analysis & App)

- `Individual-Final-Project-Report/`: the individual report (PDF, and the Word original).
- `Code/`: copies of the files I wrote for the group project. They run from the group's `Code/`
  folder, which also holds the data and modeling code they import; see `Code/README.md` at the top of the repo
  for the run order.

| File | What it does |
|---|---|
| `Code/analysis/run_catalog.py` | Finds the finished runs and checks that every run file is present before any analysis uses them |
| `Code/analysis/metrics.py` | Per-generator and per-lineage metrics for each run: F1 at the run's threshold, AUROC, TPR at 5% FPR, bootstrap CIs, generalization gaps |
| `Code/analysis/shortcut_baseline.py` | E3.1 metadata-only baseline: can file headers alone, without pixels, tell real from fake? |
| `Code/analysis/transfer_matrix.py` | E1 transfer matrix, E2 leave-one-out gaps and the SDXL style ablation, across runs |
| `Code/analysis/figures.py` | Report figures (E0-E5 and E3.1 metadata vs CNN) from finished runs only |
| `Code/analysis/attribution.py` | E5 attribution and open-set metrics from saved predictions (no GPU, no retraining) |
| `Code/analysis/make_mock_run.py` | Synthetic MOCK runs, used only to build and test the analysis and the app before real runs existed |
| `Code/app/Home.py`, `Code/app/pages/` | Streamlit app: Detect, Shortcut lens, Stress test and Results pages |
| `Code/app/app_utils.py` | App helpers: run selection, live predictions through `Code/inference.py`, safe reading of the analysis outputs |
| `Code/requirements-app.txt` | Packages for the Streamlit app |
| `Code/VALIDATION.md` | Execution record, checks, metric definitions and limits of the analysis |
| `Code/tests/` | 94 unit tests for the files above |

Alex created the first stubs of five `analysis/` files, `app/Home.py` and `requirements-app.txt`. Only a few
lines of those stubs are left (blank lines, imports, the `__main__` guard, the app title and one package line);
the rest of these files is my work.
The app uses `Code/inference.py` (Muhannad) for predictions and `Code/etl/views.py` (Alex) for preprocessing;
those files are not copied here.
