"""Results: the analysis outputs, each labelled as complete, partial, preliminary, exploratory or provisional.

Sources (all read-only):
  Figures            <OF_DATA>/analysis/figures/ from analysis.figures (figures_status.csv gives each figure's status)
  Summary tables     <OF_DATA>/analysis/summary/ from analysis.transfer_matrix
  Selected run       <OF_DATA>/analysis/<run_id>/per_<by>.csv from analysis.metrics (only if computed from the
                     run's current predictions and taxonomy)
  Repository results/  committed summaries of real runs only (mock rows are refused)
Training is still running until queue.log has ALL DONE: everything is then marked PRELIMINARY."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/app, for app_utils

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import app_utils as U  # noqa: E402
from common import paths  # noqa: E402

METRIC_LABELS = {"f1": "F1 at tau", "auroc": "AUROC", "tpr_at_5fpr": "TPR at 5% FPR",
                 "balanced_acc": "Balanced accuracy", "oracle_f1": "Oracle-tau F1", "tpr_at_tau": "Detection rate at tau"}


def show_group_table(df: pd.DataFrame) -> None:
    """Set and metric pickers, a bar chart, and a table with 95% CIs. df comes from U.check_metrics_table."""
    c1, c2 = st.columns(2)
    set_name = c1.selectbox("Evaluation set", sorted(df["set"].unique()))
    sub = df[df["set"] == set_name].sort_values("group")
    metrics = [m for m in METRIC_LABELS if m in sub and sub[m].notna().any()]
    if not metrics:
        st.info("No metric values for this set.")
        return
    metric = c2.selectbox("Metric", metrics, format_func=METRIC_LABELS.get)
    st.bar_chart(sub.set_index("group")[metric])
    table = sub[["group", "n_fake", "n_real", "small", metric] + (["status"] if "status" in sub else [])].copy()
    if f"{metric}_lo" in sub and f"{metric}_hi" in sub:
        table["95% CI"] = [f"{lo:.3f} to {hi:.3f}" if pd.notna(lo) and pd.notna(hi) else "n/a"
                           for lo, hi in zip(sub[f"{metric}_lo"], sub[f"{metric}_hi"])]
    st.dataframe(table, hide_index=True)
    if sub[metric].isna().any():
        st.caption("n/a = missing or malformed value, or a metric that needs reals on a fake-only set.")
    if sub["small"].any():
        st.caption("small = fewer than 30 fakes or reals in the balanced set; read with care.")


def show_figures(fig_dir: Path) -> None:
    status, error = U.read_figure_status(fig_dir)
    if error:
        st.info(error)
        return
    stale, unknown = U.figures_out_of_date(fig_dir)
    if stale:
        st.error("OUT OF DATE: these figures no longer match their inputs (" + "; ".join(stale)
                 + "). Rerun `python -m analysis.metrics --all` and `python -m analysis.figures`.")
    elif unknown:
        st.warning(f"Could not check whether the figures are current ({unknown}).")
    if status["preliminary"].any():
        st.warning("PRELIMINARY: training is still running (queue.log has no ALL DONE), so every figure may change.")
    counts = status["status"].value_counts().to_dict()
    st.caption("Figure status: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    name = st.selectbox("Figure", status["figure"].tolist())
    row = status.set_index("figure").loc[name]
    level, text = U.figure_badge(str(row["status"]), bool(row["preliminary"]), stale=bool(stale))
    getattr(st, level)(text)
    st.caption(str(row["detail"]))
    png = fig_dir / f"{name}.png"
    if row["status"] not in ("pending", "error") and f"{name}.png" in row["files"].split() and png.is_file():
        st.image(str(png), width="stretch")
    elif row["status"] not in ("pending", "error"):
        st.error(f"{png.name} is listed but missing; rerun analysis.figures.")
    if row["missing"]:
        with st.expander(f"Missing runs, seeds, families or qualities ({len(row['missing'].split(' | '))})"):
            st.write(pd.DataFrame({"missing": row["missing"].split(" | ")}))
    if row["runs"]:
        with st.expander(f"Runs plotted ({len(row['runs'].split())})"):
            st.write(pd.DataFrame({"run": row["runs"].split()}))


def show_summary(summary_dir: Path) -> None:
    files = sorted(p for p in summary_dir.glob("*.csv")) if summary_dir.is_dir() else []
    if not files:
        st.info(f"No summary tables in {summary_dir} yet. Generate them with `python -m analysis.transfer_matrix` "
                "(step 10b of Code/README.md).")
        return
    stale, unknown = U.summary_out_of_date(summary_dir)
    if stale:
        st.error("OUT OF DATE: these tables no longer match the runs (" + "; ".join(stale)
                 + "). Rerun `python -m analysis.metrics --all` and `python -m analysis.transfer_matrix`.")
    elif unknown:
        st.warning(f"Could not check whether the tables are current ({unknown}).")
    if not U.queue_all_done():
        st.warning("PRELIMINARY: training is still running; these tables cover the queue-confirmed runs so far "
                   "(run_inventory.csv and coverage.csv list them).")
    name = st.selectbox("Summary table", [f.name for f in files])
    df, error = U.read_csv_safely(summary_dir / name)
    if error is None and U.has_mock_rows(df):
        error = "This table contains mock rows; it is not a result. Regenerate it."
    if error:
        st.error(error)
        return
    if "comparison" in df:
        pending = df["comparison"].astype(str).str.startswith("pending")
        if pending.any():
            st.caption(f"{int(pending.sum())} row(s) pending: no baseline run with a matching seed yet.")
    st.dataframe(df, hide_index=True)


def show_run(run_dir: Path | None) -> None:
    from analysis import metrics as M

    if run_dir is None:
        st.info("Select a run in the sidebar.")
        return
    U.mock_banner(run_dir)
    info = U.run_info(run_dir)
    if not info["ready"] and not U.is_mock(run_dir):
        st.warning(f"Run status: {info['status']}. Its metrics are not results until it is done in queue.log.")
    by = st.radio("Group by", ["generator", "lineage"], horizontal=True)
    out = M.analysis_dir(run_dir)
    path = out / f"per_{by}.csv"
    if not path.exists():
        st.info(f"No {path.name} for this run yet ({out}). Generate it with:")
        st.code("cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.metrics --all")
        return
    if not M.analysis_current(Path(run_dir)):
        st.error("These metrics were computed from older predictions or an older taxonomy, so they are not shown. "
                 "Rerun `python -m analysis.metrics --all`.")
        return
    df, error = U.read_csv_safely(path)
    if error is None and U.has_mock_rows(df) and not U.is_mock(run_dir):
        error = "This file contains mock rows but the run is not a mock run. Regenerate it."
    if error is None:
        df, error = U.check_metrics_table(df, path.name)
    if error:
        st.error(error)
        return
    st.caption(f"`{path}`")
    show_group_table(df)


def show_repository() -> None:
    files = sorted(paths.RESULTS_DIR.glob("*.csv"))
    if not files:
        st.info(f"No CSV summaries in {paths.RESULTS_DIR} yet.")
        return
    name = st.selectbox("Summary file", [f.name for f in files])
    df, error = U.read_csv_safely(paths.RESULTS_DIR / name)
    if error is None and U.has_mock_rows(df):
        error = "This file contains mock rows. Mock results do not belong in results/."
    if error:
        st.error(error)
        return
    st.caption(f"Committed summary: results/{name}")
    if set(U.REQUIRED_COLUMNS) <= set(df.columns):  # a per-group metrics table
        df, error = U.check_metrics_table(df, name)
        if error:
            st.error(error)
            return
        show_group_table(df)
    else:
        st.dataframe(df, hide_index=True)


st.set_page_config(page_title="Results", layout="wide")
st.title("Results")
run_dir = U.select_run()
source = st.radio("Source", ["Figures", "Summary tables", "Selected run", "Repository results/"], horizontal=True)
if source == "Figures":
    show_figures(U.analysis_root() / "figures")
elif source == "Summary tables":
    show_summary(U.analysis_root() / "summary")
elif source == "Selected run":
    show_run(run_dir)
else:
    show_repository()
