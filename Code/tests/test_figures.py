"""Checks for analysis/figures.py on a small SYNTHETIC store (no real data, no GPU, no torch).

    cd Code && python -m tests.test_figures

The store is tests.test_transfer_matrix's (queue.log, smoke / mock / failed / in-progress runs, FLUX.2 made
hard on purpose), plus protocol N / R and binary-head runs, JPEG and flip sets on two runs, informative
p_unknown_gen scores on one run, and E3.1 metadata outputs. Every figure is written with a "SYNTHETIC TEST DATA"
watermark into a temporary folder: these are pipeline checks, not results.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analysis import figures as F
from analysis import metrics as M
from analysis import run_catalog as RC
from common import paths, schemas
from tests import test_transfer_matrix as T

WATERMARK = "SYNTHETIC TEST DATA"


def _add_sets(run: Path, suffixes: dict[str, float], source: str = "core_validation") -> None:
    """Append <source>@<suffix> rows: reals unchanged, fakes' p_fake multiplied by the factor (all images for
    @jpeg*, fakes only for @fake*)."""
    t = pq.read_table(run / "preds.parquet")
    df = t.to_pandas()
    base = df[df["set"] == source]
    parts = [df]
    for suf, factor in suffixes.items():
        d = base.copy()
        d["set"] = f"{source}@{suf}"
        fake = d["label"] == 1
        d.loc[fake, "p_fake"] = (d.loc[fake, "p_fake"] * factor).clip(0, 1).astype(np.float32)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(out, schema=schemas.PREDS_SCHEMA, preserve_index=False), run / "preds.parquet")


def _set_unknown_scores(run: Path, held_out: str, index: dict) -> None:
    t = pq.read_table(run / "preds.parquet").to_pandas()
    lin = pd.concat(index.values()).set_index("row_id")["lineage"]
    rng = np.random.default_rng(3)
    hit = t["row_id"].map(lin).eq(held_out).to_numpy()
    t["p_unknown_gen"] = np.where(hit, rng.beta(5, 2, len(t)), rng.beta(2, 5, len(t))).astype(np.float32)
    pq.write_table(pa.Table.from_pandas(t, schema=schemas.PREDS_SCHEMA, preserve_index=False), run / "preds.parquet")


def _queue(root: Path, lines: list[str], drop_all_done: bool = False) -> None:
    log = root / "logs" / "runs" / "queue.log"
    old = [ln for ln in log.read_text().splitlines() if not ln.endswith("ALL DONE")]
    log.write_text("\n".join(old + lines + ([] if drop_all_done else ["Mon 09:00 ALL DONE"])) + "\n")


def _metadata(root: Path, drop: int = 0) -> Path:
    """E3.1 outputs as analysis.shortcut_baseline --evaluate-only writes them, on the baseline's test rows."""
    split = root / "splits" / "baseline" / "all_families.parquet"
    split.parent.mkdir(parents=True, exist_ok=True)
    split.write_bytes(b"stand-in split file")                   # only its hash is checked here
    preds = pq.read_table(root / "runs" / "baseline_all_families_resnet50_s0" / "preds.parquet",
                          columns=["row_id", "set", "label"]).to_pandas()
    preds = preds[(preds["set"] != "dev") & ~preds["set"].str.contains("@")]
    idx = M.read_index(root, row_ids=preds["row_id"].tolist())
    m = preds.merge(idx[["row_id", "model", "lineage"]], on="row_id")
    m["p_fake"] = np.random.default_rng(5).random(len(m))
    m["generator"] = m["model"]
    if drop:
        m = m.drop(index=m.index[m["set"] == "core_validation"][:drop])
    out = root / "analysis" / "metadata"
    out.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out / "metadata_preds.parquet", index=False)
    pd.DataFrame({"feature": ["fmt", "width"], "importance_mean": [0.2, 0.05], "importance_std": [0.01, 0.01],
                  "n_rows": 1000, "n_repeats": 5, "scoring": "roc_auc_drop"}).to_csv(out / "metadata_importance.csv",
                                                                                     index=False)
    pd.DataFrame({"feature": ["fmt", "width"], "rule": ["fmt in {PNG}", "width >= 1024"],
                  "train_balanced_acc": [0.7, 0.6], "dev_balanced_acc": [0.7, 0.6], "best": [True, False]}).to_csv(
        out / "metadata_single_feature.csv", index=False)
    files = ["metadata_preds.parquet", "metadata_importance.csv", "metadata_single_feature.csv"]
    (out / "metadata_eval_source.json").write_text(json.dumps({            # written last, as --evaluate-only does
        "mode": "evaluate-only", "tau": 0.5, "split": str(split), "split_sha256": M.sha256(split),
        "taxonomy_sha256": M.sha256(paths.TAXONOMY_CSV), "n_scored_rows": len(m),
        "outputs_sha256": {f: M.sha256(out / f) for f in files}}))
    return out


def _full_store(root: Path) -> Path:
    T._store(root)
    index = {p: df for p, df in T._write_index(root / "_idx").items()}   # same rows as the store's index
    w = lambda *a, **k: T._write_run(root, index, *a, **k)  # noqa: E731
    w("baseline_all_families_resnet50_s0_viewN", "baseline/all_families", view="N", jpeg_eq=False)
    w("baseline_all_families_resnet50_s0_viewR", "baseline/all_families", view="R")
    w("leave_one_out_without_flux2_resnet50_s0_viewN", "leave_one_out/without_flux2", view="N", jpeg_eq=False)
    w("baseline_all_families_resnet50_s0_binary", "baseline/all_families", two_heads=False)
    w("leave_one_out_without_flux2_resnet50_s0_binary", "leave_one_out/without_flux2", two_heads=False)
    runs = root / "runs"
    jpeg = {f"jpeg{q}": 1 - (100 - q) / 120 for q in F.JPEG_QUALITIES} | {"fakejpeg75": 0.7}
    _add_sets(runs / "baseline_all_families_resnet50_s0", jpeg)
    _add_sets(runs / "leave_one_out_without_flux2_resnet50_s0", jpeg)
    _set_unknown_scores(runs / "leave_one_out_without_flux2_resnet50_s0", "flux2", index)
    new = ["baseline_all_families_resnet50_s0_viewN", "baseline_all_families_resnet50_s0_viewR",
           "leave_one_out_without_flux2_resnet50_s0_viewN", "baseline_all_families_resnet50_s0_binary",
           "leave_one_out_without_flux2_resnet50_s0_binary"]
    _queue(root, [f"Mon 0{i}:00 done   {r}" for i, r in enumerate(new)]
           + ["Mon 08:00 start  leave_one_out_without_flux2_resnet50_s0 robustness",
              "Mon 08:30 done   leave_one_out_without_flux2_resnet50_s0 robustness"])
    _metadata(root)
    M.main(["--all", "--data-root", str(root), "--n-boot", "20"])
    return root


def _inputs(root: Path) -> F.Inputs:
    return F.load_inputs(root, F.argparse.Namespace(no_queue=False, allow_unlogged=False, set="core_validation",
                                                    watermark=WATERMARK, n_boot=20, metadata_dir=None))


def _edit_preds(run: Path, fn) -> None:
    df = pq.read_table(run / "preds.parquet").to_pandas()
    pq.write_table(pa.Table.from_pandas(fn(df), schema=schemas.PREDS_SCHEMA, preserve_index=False),
                   run / "preds.parquet")


def _run(root: Path, *extra) -> tuple[Path, pd.DataFrame]:
    out = root / "analysis" / "figures"
    F.main(["--data-root", str(root), "--n-boot", "20", "--watermark", WATERMARK, *extra])
    return out, pd.read_csv(out / "figures_status.csv").set_index("figure")


def test_planned_runs_mirror_the_queue_script():
    plan = F.planned_runs()
    assert len(plan) == 76 and not plan["run_id"].duplicated().any()
    assert (plan["run_id"].str.endswith(" robustness")).sum() == 8
    assert "leave_one_out_without_flux2_resnet50_s2" in set(plan["run_id"])
    assert not plan["run_id"].str.contains("resize|x0.75|x0.5").any()          # cancelled: not planned
    assert set(F.NEEDS) == set(F.FIGURES)
    assert {r for need in F.NEEDS.values() for r in need} <= set(plan["run_id"])   # every expected run is planned


def test_every_figure_from_a_synthetic_store():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        out, st = _run(root)
        assert set(st.index) == set(F.FIGURES)
        assert not (st["status"] == "error").any(), st.loc[st["status"] == "error", "detail"].to_dict()
        for name in F.FIGURES:                                       # a file exactly when there was something to draw
            assert (out / f"{name}.png").exists() == (st.loc[name, "status"] != "pending"), name
        assert st.loc["e1_transfer_auroc", "status"] == "partial"     # sd35, flux1, ... never trained here
        assert "sd35" in st.loc["e1_transfer_auroc", "detail"]
        assert st.loc["e2_loo_held_out", "status"] == "partial"
        # every variant is there, but not every planned seed: partial, with the missing combinations named
        assert st.loc["e2_flux2", "status"] == "partial"
        assert "leave_one_out_without_flux2_resnet50_s2 (incomplete" in st.loc["e2_flux2", "missing"]
        assert "baseline_all_families_resnet50_s2 (not started" in st.loc["e2_flux2", "missing"]
        assert "baseline_all_families_convnext_tiny_s1" in st.loc["e0_baseline_per_lineage", "missing"]
        assert st.loc["e0_baseline_per_lineage", "status"] == "partial"
        assert st.loc["e1_style_ablation", "status"] == "drawn" and pd.isna(st.loc["e1_style_ablation", "missing"])
        assert "leave_one_out_without_sd12_resnet50_s0 robustness (pending (robustness: not started" \
            in st.loc["e4_jpeg_robustness", "missing"]
        # the runs column is exactly the runs whose numbers are plotted
        runs = lambda f: set(st.loc[f, "runs"].split())  # noqa: E731
        assert runs("e2_loo_held_out") == {"baseline_all_families_resnet50_s0", "baseline_all_families_resnet50_s1",
                                           "leave_one_out_without_flux2_resnet50_s0",
                                           "leave_one_out_without_flux2_resnet50_s1",
                                           "leave_one_out_without_sd12_resnet50_s0"}   # not sdxl s2: no baseline s2
        assert runs("e2_flux2") == runs("e2_loo_held_out") - {"leave_one_out_without_sd12_resnet50_s0"}
        assert runs("e1_transfer_auroc") == {"single_family_sd12_resnet50_s0", "single_family_sdxl_resnet50_s0",
                                             "single_family_flux2_resnet50_s0", "baseline_all_families_resnet50_s0",
                                             "baseline_all_families_resnet50_s1"}   # no ConvNeXt, ablations or anime
        assert runs("e3_flip_tests") == {"baseline_all_families_resnet50_s0", "leave_one_out_without_flux2_resnet50_s0"}
        assert runs("e3_metadata_vs_cnn") == {"baseline_all_families_resnet50_s0", "baseline_all_families_resnet50_s1"}
        assert "baseline_all_families_resnet50_s0_viewR" in runs("e3_protocols")
        assert not any("binary" in r for r in runs("e3_protocols"))
        assert runs("e5_open_set") == {"leave_one_out_without_flux2_resnet50_s0"}   # the only run with a score
        assert st.loc["e3_flip_tests", "status"] == "partial"
        assert "size flip pending: set naming not confirmed" in st.loc["e3_flip_tests", "detail"]
        assert st.loc["e3_protocols", "status"] == "partial" and st.loc["e5_binary_vs_two_head", "status"] == "partial"
        assert st.loc["e4_jpeg_robustness", "status"] == "partial"     # only flux2 has a held-out robustness run
        assert st.loc["e5_open_set", "status"] == "exploratory"        # never reported as a result yet
        assert "protocol not confirmed" in st.loc["e5_open_set", "detail"]
        assert st.loc["e3_metadata_vs_cnn", "status"] == "partial"     # exact rows, but resnet50 s2 not trained
        assert "row ids identical" in st.loc["e3_metadata_vs_cnn", "detail"]
        assert st.loc["e3_metadata_importance", "status"] == "drawn" and st.loc["architecture", "status"] == "partial"
        used = " ".join(st["runs"].fillna(""))
        assert "MOCK" not in used and "smoke" not in used
        assert "leave_one_out_without_sd12_resnet50_s1" not in used    # still training: never drawn
        miss = pd.read_csv(out / "missing_runs.csv").set_index("run_id")
        assert miss.loc["baseline_all_families_resnet50_s0 robustness", "status"] == "done"
        assert miss.loc["single_family_sd35_resnet50_s0", "status"] == "not started (no run directory)"
        assert miss.loc["baseline_all_families_resnet50_s2_binary", "status"].startswith("failed")
        assert miss.loc["leave_one_out_without_sd12_resnet50_s1", "status"] == "in progress"
        assert not st["preliminary"].any()                             # queue.log ends with ALL DONE


def _same_selection(frames) -> int:
    """Assert the balanced samples drawn from the metadata frame and every CNN frame are the same rows."""
    checked = 0
    for (backbone, set_name), (meta_rows, cnn) in frames.items():
        for g in sorted(meta_rows.loc[meta_rows["label"] == 1, "lineage"].unique()):
            want, _ = M.balanced_set(meta_rows, g, by="lineage", seed=0)
            for run, frame in cnn.items():
                assert frame[["row_id", "label", "lineage"]].equals(meta_rows[["row_id", "label", "lineage"]])
                got, _ = M.balanced_set(frame, g, by="lineage", seed=0)
                assert list(got["row_id"]) == list(want["row_id"]), (run, set_name, g)
                checked += 1
    return checked


def test_metadata_vs_cnn_uses_identical_rows():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        out, st = _run(root, "--only", "e3_metadata_vs_cnn")
        cov = pd.read_csv(out / "metadata_vs_cnn_coverage.csv")
        assert set(cov["run_id"]) == {"baseline_all_families_resnet50_s0", "baseline_all_families_resnet50_s1",
                                      "baseline_all_families_convnext_tiny_s0"}  # E0 runs only, all checked
        assert cov["exact"].all() and (cov["cnn_only"] == 0).all() and (cov["metadata_only"] == 0).all()
        assert "dev" not in set(cov["set"])
        res = F.metadata_vs_cnn(_inputs(root))
        assert _same_selection(res["frames"]) > 0                         # the actual selected rows, not counts
        comp = pd.read_csv(out / "metadata_vs_cnn.csv")
        key = ["compare_group", "set", "group"]
        meta = comp[comp["model"] == "metadata"]
        assert not meta.duplicated(key).any()                              # one metadata result per backbone and set
        for run, g in comp[comp["model"] != "metadata"].groupby("model"):
            a = meta.set_index(key)[["n_fake", "n_real"]].loc[g.set_index(key).index]
            assert a.equals(g.set_index(key)[["n_fake", "n_real"]])
        assert (comp["rows"] == "exact (full set)").all()


def test_seeds_with_different_row_coverage_share_one_intersection():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        s1 = root / "runs" / "baseline_all_families_resnet50_s1"
        gone = pq.read_table(s1 / "preds.parquet").to_pandas().query("set == 'core_validation'")["row_id"].iloc[:5]
        _edit_preds(s1, lambda df: df[~df["row_id"].isin(gone)])          # seed 1 scored 5 rows fewer
        res = F.metadata_vs_cnn(_inputs(root))
        cov = res["coverage"].set_index(["run_id", "set"])
        assert cov.loc[("baseline_all_families_resnet50_s1", "core_validation"), "metadata_only"] == 5
        assert cov.loc[("baseline_all_families_resnet50_s0", "core_validation"), "exact"]
        meta_rows, cnn = res["frames"][("resnet50", "core_validation")]
        assert not set(gone) & set(meta_rows["row_id"])                   # dropped for the metadata model and s0 too
        assert set(cnn) == {"baseline_all_families_resnet50_s0", "baseline_all_families_resnet50_s1"}
        assert _same_selection(res["frames"]) > 0
        comp = res["comparison"]
        part = comp[(comp["compare_group"] == "resnet50") & (comp["set"] == "core_validation")]
        assert not part[part["model"] == "metadata"].duplicated("group").any()
        assert part["rows"].str.startswith("shared rows only (not the full set)").all()
        full = comp[(comp["compare_group"] == "resnet50") & (comp["set"] == "core_test")]
        assert (full["rows"] == "exact (full set)").all()                 # other sets stay exact
        _, st = _run(root, "--only", "e3_metadata_vs_cnn")
        assert st.loc["e3_metadata_vs_cnn", "status"] == "not comparable (shared rows only)"


def test_label_disagreement_is_excluded_not_rescored():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        s0 = root / "runs" / "baseline_all_families_resnet50_s0"
        flip = pq.read_table(s0 / "preds.parquet").to_pandas().query("set == 'core_test'")["row_id"].iloc[0]
        _edit_preds(s0, lambda df: df.assign(label=np.where(df["row_id"] == flip, 1 - df["label"], df["label"])
                                             .astype(np.int8)))
        res = F.metadata_vs_cnn(_inputs(root))
        r = res["coverage"].set_index(["run_id", "set"]).loc[("baseline_all_families_resnet50_s0", "core_test")]
        assert r["label_mismatch"] == 1 and not r["included"] and not r["exact"]
        assert "labels disagree" in res["problem"] and "baseline_all_families_resnet50_s0:core_test" in res["problem"]
        comp = res["comparison"]
        ct = comp[(comp["set"] == "core_test") & (comp["compare_group"] == "resnet50")]
        assert "baseline_all_families_resnet50_s0" not in set(ct["model"])     # excluded, not scored
        assert set(res["frames"][("resnet50", "core_test")][1]) == {"baseline_all_families_resnet50_s1"}
        cv = comp[(comp["set"] == "core_validation") & (comp["compare_group"] == "resnet50")]
        assert "baseline_all_families_resnet50_s0" in set(cv["model"])          # its other sets still compared


def test_stale_metadata_exports_are_never_used():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        out, _ = _run(root, "--only", "e3_metadata_vs_cnn", "e3_metadata_importance")
        assert (out / "metadata_vs_cnn.csv").exists()
        meta = root / "analysis" / "metadata"
        df = pd.read_parquet(meta / "metadata_preds.parquet")
        df.iloc[:-1].to_parquet(meta / "metadata_preds.parquet", index=False)    # not the file the evaluation wrote
        out, st = _run(root, "--only", "e3_metadata_vs_cnn", "e3_metadata_importance")
        assert st.loc["e3_metadata_vs_cnn", "status"] == "pending" and "stale" in st.loc["e3_metadata_vs_cnn", "detail"]
        assert st.loc["e3_metadata_importance", "status"] == "drawn"            # its own file is still the right one
        assert not (out / "metadata_vs_cnn.csv").exists() and (out / "metadata_vs_cnn.stale.csv").exists()
        assert not (out / "e3_metadata_vs_cnn.png").exists()
        (meta / "metadata_eval_source.json").unlink()                           # an evaluation that did not finish
        _, st = _run(root, "--only", "e3_metadata_vs_cnn", "e3_metadata_importance")
        assert (st["status"] == "pending").all() and st["detail"].str.contains("no finished metadata evaluation").all()


def test_metadata_row_mismatch_is_not_comparable():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        _metadata(root, drop=3)                                         # metadata scored 3 rows fewer
        out, st = _run(root, "--only", "e3_metadata_vs_cnn")
        assert st.loc["e3_metadata_vs_cnn", "status"] == "not comparable (shared rows only)"
        assert st.loc["e3_metadata_vs_cnn", "detail"].startswith("PROVISIONAL, not a full-set comparison")
        assert "row ids differ" in st.loc["e3_metadata_vs_cnn", "detail"]
        comp = pd.read_csv(out / "metadata_vs_cnn.csv")
        shared = comp[(comp["compare_group"] == "resnet50") & (comp["set"] == "core_validation")]
        assert shared["rows"].str.startswith("shared rows only (not the full set)").all()
        cov = pd.read_csv(out / "metadata_vs_cnn_coverage.csv").set_index(["run_id", "set"])
        r = cov.loc[("baseline_all_families_resnet50_s0", "core_validation")]
        assert r["cnn_only"] == 3 and r["metadata_only"] == 0 and not r["exact"]
        assert (shared["n_rows_compared"] == r["n_both"]).all()
        assert (out / "e3_metadata_vs_cnn.png").exists()                # drawn on shared rows, stamped PROVISIONAL

        (root / "splits" / "baseline" / "all_families.parquet").write_bytes(b"a newer split")
        _, st = _run(root, "--only", "e3_metadata_vs_cnn")
        assert "changed since the metadata evaluation" in st.loc["e3_metadata_vs_cnn", "detail"]


def test_size_flip_stays_pending_until_its_name_is_confirmed():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        _add_sets(root / "runs" / "baseline_all_families_resnet50_s0", {"fakesize50": 0.8})
        M.main(["--all", "--data-root", str(root), "--n-boot", "20"])
        _, st = _run(root, "--only", "e3_flip_tests")
        d = st.loc["e3_flip_tests", "detail"]
        assert st.loc["e3_flip_tests", "status"] == "partial" and "fakesize50" not in d.split(";")[0]
        assert "size flip pending: set naming not confirmed" in d and "not drawn: ['fakesize50']" in d
        old = F.SIZE_FLIP_PREFIX
        F.SIZE_FLIP_PREFIX = "fakesize"                                   # once the team confirms the name
        try:
            _, st = _run(root, "--only", "e3_flip_tests")
        finally:
            F.SIZE_FLIP_PREFIX = old
        d = st.loc["e3_flip_tests", "detail"]
        assert "size flip sets ['fakesize50']" in d and "naming not confirmed" not in d
        miss = st.loc["e3_flip_tests", "missing"].split(" | ")                # still partial: robustness passes
        assert st.loc["e3_flip_tests", "status"] == "partial" and len(miss) == 6, miss
        assert all(m.split(" ")[1] == "robustness" for m in miss)


def test_missing_jpeg_quality_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        run = root / "runs" / "leave_one_out_without_flux2_resnet50_s0"
        _edit_preds(run, lambda df: df[df["set"] != "core_validation@jpeg60"])     # pass done, one quality absent
        M.main(["--all", "--data-root", str(root), "--n-boot", "20"])
        _, st = _run(root, "--only", "e4_jpeg_robustness")
        assert st.loc["e4_jpeg_robustness", "status"] == "partial"
        assert "leave_one_out_without_flux2_resnet50_s0 robustness: no core_validation@jpeg60" \
            in st.loc["e4_jpeg_robustness", "missing"]


def test_nothing_confirmed_means_pending_and_old_figures_are_retired():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        out, _ = _run(root, "--only", "e2_flux2")
        assert (out / "e2_flux2.png").exists()
        (root / "logs" / "runs" / "queue.log").write_text("Mon 07:00 start  baseline_all_families_resnet50_s0\n")
        out, st = _run(root)
        runs_needed = st.drop(index="e3_metadata_importance")        # importance needs only the E3.1 outputs
        assert (runs_needed["status"] == "pending").all(), st["status"].to_dict()
        assert st["preliminary"].all()                                  # no ALL DONE line
        assert {p.name for p in out.glob("*.png") if ".stale." not in p.name} == {"e3_metadata_importance.png"}
        assert (out / "e2_flux2.stale.png").exists()                    # kept for reference, never shown as current


def test_stale_metrics_are_left_out():
    with tempfile.TemporaryDirectory() as tmp:
        root = _full_store(Path(tmp))
        run = root / "runs" / "leave_one_out_without_flux2_resnet50_s0"
        t = pq.read_table(run / "preds.parquet")
        pq.write_table(t.slice(0, t.num_rows - 1), run / "preds.parquet")   # predictions changed after metrics
        cat = RC.catalog(root)
        inp = F.load_inputs(root, F.argparse.Namespace(no_queue=False, allow_unlogged=False, set="core_validation",
                                                       watermark=WATERMARK, n_boot=20, metadata_dir=None))
        assert "leave_one_out_without_flux2_resnet50_s0" in inp.stale and cat["ready"].any()
        assert "leave_one_out_without_flux2_resnet50_s0" not in set(inp.lineage["run_id"])


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
