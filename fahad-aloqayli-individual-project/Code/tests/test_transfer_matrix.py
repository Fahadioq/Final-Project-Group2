"""Checks for analysis/run_catalog.py, the run-discovery additions to analysis/metrics.py, and
analysis/transfer_matrix.py, on a small SYNTHETIC store (no real data, no GPU, no torch).

    cd Code && python -m tests.test_transfer_matrix

The store mimics ~/of_data: index/<pool>/, runs/<run_id>/ written like train.py and evaluate.py, and
logs/runs/queue.log written like scripts/run_experiments.sh. Its scores are drawn so that a family a run did not
train on is harder to detect, and FLUX.2 hardest; the tests check that the pipeline finds that, not a finding.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from analysis import metrics as M
from analysis import run_catalog as RC
from analysis import transfer_matrix as TM
from common import paths, schemas

FAMILIES = {"sd12": ["sd-1.5", "stable-diffusion-v1-5"], "sdxl": ["sdxl", "animagine-xl-3.0"],
            "flux2": ["flux.2-dev", "flux.2-klein-4b"]}
LINEAGE = {m: lin for lin, ms in FAMILIES.items() for m in ms} | {"laion": "real", "pexels": "real",
                                                                  "krea/Krea-2-Turbo": "unknown_arch"}
POOLS = {  # pool -> fake model strings (each 60 images) and whether it has reals
    "core_train": ([m for ms in FAMILIES.values() for m in ms], True),
    "core_validation": ([m for ms in FAMILIES.values() for m in ms], True),
    "core_test": (["sdxl", "animagine-xl-3.0", "flux.2-dev", "flux.2-klein-4b"], True),
    "supplement_t2i": (["krea/Krea-2-Turbo", "flux.2-dev"], False),
}
SET_OF_POOL = {"core_train": "dev", "core_validation": "core_validation", "core_test": "core_test",
               "supplement_t2i": "supplement_t2i"}
N_FAKE, N_REAL = 60, 120


def _write_index(root: Path) -> dict[str, pd.DataFrame]:
    rows = {}
    for pool, (models, has_reals) in POOLS.items():
        recs = [("fake", m) for m in models for _ in range(N_FAKE)]
        if has_reals:
            recs += [("real", s) for s in ("laion", "pexels") for _ in range(N_REAL // 2)]
        n = len(recs)
        cols = {f.name: [None] * n for f in schemas.INDEX_SCHEMA}
        cols.update(row_id=[f"{pool}-{i:05d}" for i in range(n)], pool=[pool] * n, label=[r[0] for r in recs],
                    model=[r[1] for r in recs], lineage=[LINEAGE[r[1]] for r in recs])
        table = pa.table(cols, schema=schemas.INDEX_SCHEMA)
        path = paths.index_path(pool, "synthetic-00000", root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        rows[pool] = pd.DataFrame({k: cols[k] for k in ("row_id", "label", "model", "lineage")})
    return rows


def _scores(lineage: np.ndarray, fake: np.ndarray, trained: set[str], rng) -> np.ndarray:
    """Reals low; fakes of a trained family high; unseen families lower, FLUX.2 lowest."""
    p = rng.beta(2, 6, len(fake))
    seen = fake & np.isin(lineage, list(trained))
    p[seen] = rng.beta(7, 2, seen.sum())
    unseen = fake & ~seen
    hard = unseen & (lineage == "flux2")
    p[unseen & ~hard] = rng.beta(4, 3, (unseen & ~hard).sum())
    p[hard] = rng.beta(2, 5, hard.sum())
    return np.clip(p, 0, 1).astype(np.float32)


def _write_run(root: Path, index: dict, name: str, split: str, backbone: str = "resnet50", seed: int = 0,
               view: str = "C", jpeg_eq: bool = True, two_heads: bool = True, card_id: str | None = None,
               mock: bool = False, files=("config", "card", "metrics", "preds", "model")) -> Path:
    run = root / "runs" / name
    run.mkdir(parents=True)
    experiment, family = RC.split_parts(split)
    trained = set(FAMILIES) if experiment == "baseline" else (
        {family.replace("_with_anime", "")} if experiment == "single_family" else set(FAMILIES) - {family})
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    parts = []
    for pool, df in index.items():
        lin, fake = df["lineage"].to_numpy(), (df["label"] == "fake").to_numpy()
        parts.append(pa.table({
            "row_id": df["row_id"], "set": [SET_OF_POOL[pool]] * len(df), "label": fake.astype(np.int8),
            "p_fake": _scores(lin, fake, trained, rng), "attr_probs": [[0.5, 0.5]] * len(df),
            "p_unknown_gen": np.full(len(df), 0.5, np.float32), "p_unknown_real": np.full(len(df), 0.5, np.float32),
        }, schema=schemas.PREDS_SCHEMA))
    if "config" in files:
        cfg = {"backbone": backbone, "view": view, "two_heads": two_heads, "jpeg_equalize": jpeg_eq, "seed": seed,
               "split": f"/home/ubuntu/of_data/splits/{split}.parquet"}
        (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    if "card" in files:
        card = {"run_id": card_id or name, "backbone": backbone, "classes": ["a", "b"], "tau": 0.5, "view": view,
                "eval_crop": 224, "mock": mock}
        (run / "model_card.json").write_text(json.dumps(card))
    if "metrics" in files:
        (run / "metrics.json").write_text(json.dumps({"run_id": card_id or name, "tau": 0.5, "eval": {}}))
    if "preds" in files:
        pq.write_table(pa.concat_tables(parts), run / "preds.parquet")
    if "model" in files:
        (run / "model.pt").write_bytes(b"placeholder")
    return run


def _store(root: Path) -> Path:
    """A synthetic ~/of_data with every kind of run the pipeline must handle."""
    index = _write_index(root)
    w = lambda *a, **k: _write_run(root, index, *a, **k)  # noqa: E731
    for s in (0, 1):
        w(f"baseline_all_families_resnet50_s{s}", "baseline/all_families", seed=s)
    w("baseline_all_families_convnext_tiny_s0", "baseline/all_families", backbone="convnext_tiny")
    for f in ("sd12", "sdxl", "flux2", "sdxl_with_anime"):
        w(f"single_family_{f}_resnet50_s0", f"single_family/{f}",
          card_id=f"single_family_{f}" if f == "sd12" else None)       # renamed after training: old id in the card
    for s in (0, 1):
        w(f"leave_one_out_without_flux2_resnet50_s{s}", "leave_one_out/without_flux2", seed=s)
    w("leave_one_out_without_sd12_resnet50_s0", "leave_one_out/without_sd12")
    w("leave_one_out_without_sdxl_resnet50_s2", "leave_one_out/without_sdxl", seed=2)   # no baseline seed 2
    w("smoke_viewN", "baseline/all_families", view="N", jpeg_eq=False)
    w("MOCK-baseline", "baseline/all_families", mock=True)
    w("leave_one_out_without_sd12_resnet50_s1", "leave_one_out/without_sd12", seed=1)   # still training
    w("baseline_all_families_resnet50_s2_binary", "baseline/all_families", seed=2, two_heads=False)  # failed
    w("leave_one_out_without_flux2_resnet50_s2", "leave_one_out/without_flux2", seed=2,
      files=("config", "card", "metrics", "model"))                                      # done but no preds
    bad = root / "runs" / "baseline_all_families_resnet50_s9"
    bad.mkdir()
    (bad / "config.yaml").write_text("split: [unclosed")                                  # malformed
    done = [p.name for p in (root / "runs").iterdir()
            if p.name not in {"leave_one_out_without_sd12_resnet50_s1", "baseline_all_families_resnet50_s2_binary"}]
    log = root / "logs" / "runs" / "queue.log"
    log.parent.mkdir(parents=True)
    lines = ["19:02 start  baseline_all_families_resnet50_s0", "19:40 done   baseline_all_families_resnet50_s0"]
    lines += [f"Sun 20:{i:02d} skip   {r}" for i, r in enumerate(sorted(done)) if r != "baseline_all_families_resnet50_s0"]
    lines += ["Sun 21:00 start  leave_one_out_without_sd12_resnet50_s1",
              "Sun 21:01 start  baseline_all_families_resnet50_s2_binary",
              "Sun 21:30 FAILED baseline_all_families_resnet50_s2_binary (see x.log)",
              "Sun 21:31 start  baseline_all_families_resnet50_s0 robustness",
              "Sun 21:50 done   baseline_all_families_resnet50_s0 robustness", "Sun 21:51 ALL DONE"]
    log.write_text("\n".join(lines) + "\n")
    return root


# run_catalog

def test_parse_queue_formats():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "queue.log"
        log.write_text("19:02 start  a\n19:40 done   a\nSun 20:00 start  b\nSun 20:30 FAILED b (see b.log)\n"
                       "Mon 01:00 skip   c\nMon 01:05 start  a robustness\nMon 01:10 done   a robustness\n"
                       "Mon 01:11 ALL DONE\n")
        ev = RC.parse_queue(log)
        assert ev["a"] == {"main": "done", "robustness": "done"}
        assert ev["b"]["main"] == "FAILED" and ev["c"]["main"] == "skip" and "ALL" not in ev


def test_unlogged_and_robustness_in_progress():
    with tempfile.TemporaryDirectory() as tmp:
        root = _store(Path(tmp))
        log = root / "logs" / "runs" / "queue.log"
        lines = [ln for ln in log.read_text().splitlines() if "single_family_sdxl_resnet50_s0" not in ln]
        lines.append("Sun 22:00 start  leave_one_out_without_sd12_resnet50_s0 robustness")
        log.write_text("\n".join(lines) + "\n")
        strict = RC.catalog(root).set_index("run_id")["status"]
        assert strict["single_family_sdxl_resnet50_s0"] == "excluded: not in queue.log"
        assert strict["leave_one_out_without_sd12_resnet50_s0"].startswith("in progress (robustness")
        loose = RC.catalog(root, allow_unlogged=True).set_index("run_id")
        assert loose.loc["single_family_sdxl_resnet50_s0", "status"] == "ready (not in queue.log)"
        assert loose.loc["single_family_sdxl_resnet50_s0", "ready"]
        assert not loose.loc["leave_one_out_without_sd12_resnet50_s1", "ready"]       # still training: never
        assert not loose.loc["leave_one_out_without_sd12_resnet50_s0", "ready"]


def test_split_parts():
    assert RC.split_parts("leave_one_out/without_flux2") == ("leave_one_out", "flux2")
    assert RC.split_parts("single_family/sdxl_with_anime") == ("single_family", "sdxl_with_anime")
    assert RC.split_parts("baseline/all_families") == ("baseline", "all_families")
    assert RC.split_parts(None) == (None, None)


def test_catalog_statuses():
    with tempfile.TemporaryDirectory() as tmp:
        cat = RC.catalog(_store(Path(tmp))).set_index("run_id")
        st = cat["status"]
        assert st["smoke_viewN"].startswith("excluded: smoke")
        assert st["MOCK-baseline"].startswith("excluded: mock")
        assert st["leave_one_out_without_sd12_resnet50_s1"] == "in progress"
        assert st["baseline_all_families_resnet50_s2_binary"].startswith("failed")
        assert st["leave_one_out_without_flux2_resnet50_s2"].startswith("incomplete: missing")
        assert st["baseline_all_families_resnet50_s9"].startswith("excluded: not in queue") or \
            st["baseline_all_families_resnet50_s9"].startswith("incomplete: malformed")
        assert int(cat["ready"].sum()) == 11
        r = cat.loc["single_family_sd12_resnet50_s0"]
        assert r["card_run_id"] == "single_family_sd12" and r["name_ok"] and r["family"] == "sd12"
        b = cat.loc["baseline_all_families_resnet50_s0"]
        assert b["robustness_queue"] == "done" and b["variant"] == "baseline/all_families|resnet50|C+FE|two_heads"
        assert cat.loc["baseline_all_families_convnext_tiny_s0", "variant"] != b["variant"]
        try:
            RC.catalog(Path(tmp) / "nowhere")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing queue.log must be reported")


# metrics additions

def test_detection_rate_and_fake_only_sets():
    rate, lo, hi = M.detection_rate([0.9, 0.8, 0.2, 0.6], 0.5, n_boot=200)
    assert rate == 0.75 and lo <= rate <= hi
    assert all(math.isnan(v) for v in M.detection_rate([], 0.5))
    df = pd.DataFrame({"row_id": [f"r{i}" for i in range(6)], "set": "supplement_t2i", "label": [1] * 6,
                       "p_fake": [0.9, 0.7, 0.4, 0.8, 0.2, 0.6], "lineage": ["a"] * 3 + ["b"] * 3})
    t = M.evaluate_groups(df, 0.5, by="lineage", n_boot=20).set_index("group")
    assert t["status"].str.startswith("fake-only").all() and t["n_real"].eq(0).all()
    assert t[list(M.METRICS)].isna().all().all()                       # no misleading binary metrics
    assert math.isclose(t.loc["a", "tpr_at_tau"], 2 / 3) and math.isclose(t.loc["b", "tpr_at_tau"], 2 / 3)


def test_metrics_all_is_incremental_and_uses_dir_names():
    with tempfile.TemporaryDirectory() as tmp:
        root = _store(Path(tmp))
        args = ["--all", "--data-root", str(root), "--n-boot", "20"]
        M.main(args)
        out = M.analysis_dir(root / "runs" / "single_family_sd12_resnet50_s0")
        assert out == root / "analysis" / "single_family_sd12_resnet50_s0"
        t = pd.read_csv(out / "per_lineage.csv")
        assert set(t["run_id"]) == {"single_family_sd12_resnet50_s0"}         # not the old card id
        assert not (root / "runs" / "single_family_sd12_resnet50_s0" / "analysis").exists()  # run dir untouched
        assert not (root / "analysis" / "smoke_viewN").exists() and not (root / "analysis" / "MOCK-baseline").exists()
        stamp = (out / "per_lineage.csv").stat().st_mtime
        M.main(args)                                                           # nothing new: nothing recomputed
        assert (out / "per_lineage.csv").stat().st_mtime == stamp


def test_read_index_reads_only_requested_rows():
    with tempfile.TemporaryDirectory() as tmp:
        _write_index(Path(tmp))
        full = M.read_index(tmp)
        some = M.read_index(tmp, row_ids=["core_train-00001", "core_test-00002", "nope"])
        assert len(full) > 1000 and sorted(some["row_id"]) == ["core_test-00002", "core_train-00001"]
        assert set(some.columns) == {"row_id", "pool", "label", "model", "lineage"}


# transfer_matrix

def _summaries(root: Path) -> Path:
    M.main(["--all", "--data-root", str(root), "--n-boot", "20"])
    TM.main(["--data-root", str(root)])
    return TM.summary_dir(root)


def test_end_to_end_tables():
    with tempfile.TemporaryDirectory() as tmp:
        out = _summaries(_store(Path(tmp)))
        inv = pd.read_csv(out / "run_inventory.csv")
        assert len(inv) == 17 and int(inv["ready"].sum()) == 11
        assert not inv["status"].str.contains("\n").any()                               # one-line reasons

        tm = pd.read_csv(out / "transfer_matrix.csv")
        assert "dev" not in set(tm["set"]) and not tm["set"].str.contains("@").any()
        rn = tm[tm["backbone"] == "resnet50"]
        assert set(rn["train_family"]) == {"sd12", "sdxl", "flux2", "all_families"}     # ablation kept apart
        base = rn[(rn["train_family"] == "all_families") & (rn["set"] == "core_validation")]
        assert (base["n_seeds"] == 2).all() and (base["seeds"] == "s0 s1").all()
        cv = tm[(tm["backbone"] == "convnext_tiny")]
        assert (cv["n_seeds"] == 1).all() and len(cv) > 0                                  # never pooled with resnet
        sup = rn[rn["set"] == "supplement_t2i"]
        assert sup["auroc_mean"].isna().all() and sup["tpr_at_tau_mean"].notna().all()
        assert sup["status"].str.startswith("fake-only").all()
        own = rn[(rn["set"] == "core_validation") & (rn["train_family"] == rn["test_lineage"])]
        other = rn[(rn["set"] == "core_validation") & (rn["train_family"] != rn["test_lineage"])
                   & (rn["train_family"] != "all_families")]
        assert own["auroc_mean"].mean() > other["auroc_mean"].mean()                     # diagonal is easier
        wide = pd.read_csv(out / "transfer_auroc_resnet50_C+FE_two_heads.csv", index_col=0)
        assert {"sd12", "sdxl", "flux2"} <= set(wide.columns) and "flux2" in wide.index

        held = pd.read_csv(out / "loo_held_out.csv")
        f2 = held[(held["held_out"] == "flux2") & (held["set"] == "core_test")].iloc[0]
        assert f2["n_seeds"] == 2 and f2["comparison"] == "paired seeds" and f2["gap_auroc"] > 0
        ct = held[held["set"] == "core_test"].dropna(subset=["gap_auroc"])
        assert ct.iloc[0]["held_out"] == "flux2"                                           # largest gap, found not set
        sx = held[(held["held_out"] == "sdxl") & (held["set"] == "core_validation")].iloc[0]
        assert sx["comparison"].startswith("pending") and sx["pending_seeds"] == "s2"   # no baseline seed 2
        assert sx["n_seeds"] == 0 and math.isnan(sx["gap_auroc"]) and math.isnan(sx["auroc"])
        assert (held["held_out"] == held["test_lineage"]).all()
        gaps = pd.read_csv(out / "loo_gaps.csv")
        assert (~gaps["is_held_out"]).any()

        style = pd.read_csv(out / "style_ablation.csv")
        gen = style[style["level"] == "generator"]
        assert "animagine-xl-3.0" in set(gen["group"]) and gen.set_index("group").loc["animagine-xl-3.0", "style"].iloc[0] == "anime"
        assert set(style["level"]) == {"lineage", "generator"}

        cov = pd.read_csv(out / "coverage.csv")
        loo_f2 = cov[(cov["family"] == "flux2") & (cov["experiment"] == "leave_one_out")]
        assert loo_f2["n_seeds"].item() == 2                                               # s2 is incomplete


def test_report_held_out_is_computed():
    with tempfile.TemporaryDirectory() as tmp:
        root = _store(Path(tmp))
        M.main(["--all", "--data-root", str(root), "--n-boot", "20"])
        cat = RC.catalog(root)
        lineage, missing = TM.load_tables(cat, "lineage")
        assert not missing
        lines = TM.report_held_out(TM.held_out_rows(TM.loo_gaps(lineage)))
        hit = [ln for ln in lines if "core_test" in ln]
        assert hit and "rank 1 of" in hit[0] and "flux2 AUROC" in hit[0] and "2 matching seed(s): s0 s1" in hit[0]


def test_gaps_use_matching_seeds_only():
    base = dict(experiment="baseline", family="all_families", backbone="resnet50", protocol="C+FE", head="two_heads",
                set="core_test", group="flux2", n_fake=100, n_real=100, small=False, status="ok")
    loo = dict(base, experiment="leave_one_out", family="flux2")
    rows = [dict(base, run_id="b0", seed=0, auroc=0.95), dict(base, run_id="b1", seed=1, auroc=0.97),
            dict(loo, run_id="l0", seed=0, auroc=0.60), dict(loo, run_id="l1", seed=1, auroc=0.50),
            dict(loo, run_id="l3", seed=3, auroc=0.10)]                     # no baseline seed 3
    per = pd.DataFrame(rows)
    for m in TM.GAP_METRICS:
        per[m] = per.get(m, np.nan)
    r = TM.loo_gaps(per).iloc[0]
    assert r["n_seeds"] == 2 and r["seeds"] == "s0 s1" and r["pending_seeds"] == "s3"
    assert math.isclose(r["gap_auroc"], ((0.95 - 0.60) + (0.97 - 0.50)) / 2)   # seed 3 never enters the mean
    assert math.isclose(r["auroc"], 0.55) and r["comparison"] == "paired seeds"


def test_duplicate_seed_is_skipped_not_pooled():
    per = pd.DataFrame({"run_id": ["a", "b"], "experiment": "baseline", "family": "all_families",
                        "backbone": "resnet50", "protocol": "C+FE", "head": "two_heads", "seed": [0, 0],
                        "set": "core_validation", "group": "sd12", **{m: [0.9, 0.8] for m in TM.METRICS}})
    assert TM.seed_summary(per, ["experiment", "family", *TM.VARIANT_KEYS]).empty


def test_incremental_detects_content_changes():
    with tempfile.TemporaryDirectory() as tmp:
        root = _store(Path(tmp))
        old_tax = paths.TAXONOMY_CSV
        tax = Path(tmp) / "taxonomy.csv"
        shutil.copy(old_tax, tax)
        paths.TAXONOMY_CSV = tax
        try:
            args = ["--all", "--data-root", str(root), "--n-boot", "20"]
            M.main(args)
            run = root / "runs" / "single_family_sdxl_resnet50_s0"
            csv = M.analysis_dir(run) / "per_lineage.csv"
            stamp = csv.stat().st_mtime_ns
            preds = run / "preds.parquet"
            os.utime(preds, ns=(preds.stat().st_atime_ns, preds.stat().st_mtime_ns + 10**10))  # re-upload, same bytes
            assert M.up_to_date(run, 20, 0)
            M.main(args)
            assert csv.stat().st_mtime_ns == stamp                                # unchanged content: not recomputed
            assert not M.up_to_date(run, 1000, 0)                                 # other bootstrap settings: stale

            t = pq.read_table(preds)                                              # predictions changed
            pq.write_table(t.set_column(3, "p_fake", pa.array(np.clip(t.column("p_fake").to_numpy() * 0.9, 0, 1),
                                                              pa.float32())), preds)
            assert not M.analysis_current(run)
            lineage, missing = TM.load_tables(RC.catalog(root), "lineage")
            assert "single_family_sdxl_resnet50_s0" in missing                   # stale CSVs are never mixed in
            assert "single_family_sdxl_resnet50_s0" not in set(lineage["run_id"])
            M.main(args)
            assert M.analysis_current(run) and csv.stat().st_mtime_ns != stamp

            tax.write_text(tax.read_text() + "\nsome-new-model,some-new-model,sdxl,,,,draft,,\n")  # taxonomy changed
            assert not any(M.analysis_current(Path(d)) for d in RC.catalog(root).query("ready")["path"])
        finally:
            paths.TAXONOMY_CSV = old_tax


def test_missing_metrics_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root = _store(Path(tmp))
        cat = RC.catalog(root)
        lineage, missing = TM.load_tables(cat, "lineage")                                   # metrics not run yet
        assert lineage.empty and len(missing) == 11


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
