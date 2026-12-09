"""Checks for analysis/attribution.py on a small SYNTHETIC store (no real data, no GPU, no torch).

    cd Code && python -m tests.test_attribution

The index is tests.test_etl's synthetic store and the split files are built from it by etl.make_splits.SplitBuilder
itself, so the outlier-exposure and small-class reconstruction is checked against the real split rules. Run
directories are written like train.py / evaluate.py with attribution probabilities set by rule (known fakes right
except every 4th, which goes to unknown-generator; exposure fakes to unknown-generator; genuinely unseen fakes to a
known generator), so every expected value is known exactly. Two runs have no unknown-generator class (a
single-family SD 3.5 split: one generator, nothing held back, as on the real data) and one of them no unknown-real
class either (its split without exposure reals); their routing must be reported as unavailable, never as 0.
These are pipeline checks, not results.
"""
from __future__ import annotations

import json
import tempfile
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import roc_auc_score

from analysis import attribution as A
from common import schemas
from etl import make_splits as MS
from tests import test_etl as TE

SPLITS = ("baseline/all_families", "leave_one_out/without_flux2", "single_family/sdxl_with_anime",
          "single_family/sd35")
NO_AUX = "single_family/sd35_noaux"     # single_family/sd35 without its exposure reals: no unknown-real class


def flagged(row_id: str) -> bool:
    """Known-generator fakes sent to unknown-generator (with their own class second)."""
    return zlib.crc32(row_id.encode()) % 4 == 0


def _probs(rows: pd.DataFrame, split: pd.DataFrame, idx: pd.DataFrame, classes: list[str]) -> np.ndarray:
    tax = MS.read_taxonomy()
    exposed_set = set(_trained_unknown(split, idx))
    t = rows.merge(idx, on=["pool", "row_id"], how="left")
    canon = t["model"].map(lambda m: tax["canonical"].get(m) or m)
    known = set(classes) - {MS.UNKNOWN_GEN, MS.UNKNOWN_REAL}
    first_gen = next(c for c in classes if c not in (MS.UNKNOWN_GEN, MS.UNKNOWN_REAL, "laion", "pexels"))
    ci = {c: i for i, c in enumerate(classes)}
    ug, ur = MS.UNKNOWN_GEN in ci, MS.UNKNOWN_REAL in ci
    P = np.zeros((len(t), len(classes)))
    for i, (rid, lab, attr, c) in enumerate(zip(t["row_id"], t["label"], t["attr_class"], canon)):
        if lab == "fake" and attr != MS.UNKNOWN_GEN:
            if ug:
                P[i, ci[attr]], P[i, ci[MS.UNKNOWN_GEN]] = (0.4, 0.5) if flagged(rid) else (0.6, 0.1)
            else:
                P[i, ci[attr]] = 0.6
        elif lab == "fake":
            if c in exposed_set:
                P[i, ci[MS.UNKNOWN_GEN]] = 0.7
            elif ug:
                P[i, ci[first_gen]], P[i, ci[MS.UNKNOWN_GEN]] = 0.6, 0.3
            else:
                P[i, ci[first_gen]] = 0.6
        elif attr in known:
            P[i, ci[attr]] = 0.8
        elif ur:
            P[i, ci[MS.UNKNOWN_REAL]] = 0.7
        else:
            P[i, ci["laion"]] = 0.7
        free = P[i] == 0
        P[i, free] = (1 - P[i].sum()) / free.sum()
    return P


_CACHE: dict = {}


def _trained_unknown(split: pd.DataFrame, idx: pd.DataFrame) -> list[str]:
    key = id(split)
    if key not in _CACHE:
        tax = MS.read_taxonomy()
        fit = split[split["role"].isin(["train", "dev"]) & split["bce_mask"]].merge(idx, on=["pool", "row_id"])
        f = fit[(fit["label"] == "fake") & (fit["attr_class"] == MS.UNKNOWN_GEN)]
        _CACHE[key] = sorted(set(f["model"].map(lambda m: tax["canonical"].get(m) or m)))
    return _CACHE[key]


def _write_run(root: Path, run_id: str, split_name: str, split: pd.DataFrame, idx: pd.DataFrame, backbone: str,
               seed: int, two_heads: bool = True) -> Path:
    run = root / "runs" / run_id
    run.mkdir(parents=True)
    classes = A.class_list(split) if two_heads else []
    test = split[split["role"].str.startswith("test:")].reset_index(drop=True)
    lab = test.merge(idx, on=["pool", "row_id"], how="left")["label"]
    y = (lab == "fake").to_numpy()
    rng = np.random.default_rng(seed + (0 if two_heads else 100) + (7 if backbone == "convnext_tiny" else 0))
    p_fake = np.where(y, rng.beta(5, 2, len(y)), rng.beta(2, 5, len(y))).astype(np.float32)
    P = _probs(test, split, idx, classes).astype(np.float32) if two_heads else None
    col = lambda c: (P[:, classes.index(c)] if c in classes          # noqa: E731 -- NaN without the class,
                     else np.full(len(y), np.nan, np.float32))        # as models/runs.preds_table writes it
    table = pa.table({"row_id": test["row_id"], "set": test["role"].str.removeprefix("test:"),
                      "label": y.astype(np.int8), "p_fake": p_fake,
                      "attr_probs": [list(r) for r in P] if two_heads else [[] for _ in y],
                      "p_unknown_gen": col(MS.UNKNOWN_GEN), "p_unknown_real": col(MS.UNKNOWN_REAL)},
                     schema=schemas.PREDS_SCHEMA)
    pq.write_table(table, run / "preds.parquet")
    df = table.to_pandas()
    ev = {}
    for s, g in df.groupby("set"):
        yy = g["label"].to_numpy() == 1
        a = float(roc_auc_score(yy, g["p_fake"])) if 0 < yy.sum() < len(yy) else float("nan")
        ev[s] = {"n": len(g), "n_fake": int(yy.sum()), "auroc": a, "acc_at_tau": 0.5}
    (run / "metrics.json").write_text(json.dumps({"best_epoch": 1, "eval": ev}))
    (run / "model_card.json").write_text(json.dumps({"run_id": run_id, "backbone": backbone, "classes": classes,
                                                     "tau": 0.5, "view": "C", "eval_crop": "center"}))
    (run / "config.yaml").write_text(yaml.safe_dump({"split": str(root / "splits" / f"{split_name}.parquet"),
                                                     "backbone": backbone, "seed": seed, "view": "C",
                                                     "jpeg_equalize": True, "two_heads": two_heads}))
    (run / "model.pt").write_bytes(b"not a checkpoint")
    return run


RUNS = [  # run id, split, backbone, seed, two heads
    *[(f"baseline_all_families_resnet50_s{s}", SPLITS[0], "resnet50", s, True) for s in (0, 1, 2)],
    *[(f"baseline_all_families_resnet50_s{s}_binary", SPLITS[0], "resnet50", s, False) for s in (0, 1)],
    ("baseline_all_families_convnext_tiny_s0", SPLITS[0], "convnext_tiny", 0, True),
    ("leave_one_out_without_flux2_resnet50_s0", SPLITS[1], "resnet50", 0, True),
    ("leave_one_out_without_flux2_resnet50_s0_binary", SPLITS[1], "resnet50", 0, False),
    ("single_family_sdxl_with_anime_resnet50_s0", SPLITS[2], "resnet50", 0, True),
    ("single_family_sd35_resnet50_s0", SPLITS[3], "resnet50", 0, True),
    ("single_family_sd35_noaux_resnet50_s0", NO_AUX, "resnet50", 0, True),
]


def _store(root: Path) -> dict:
    TE._synthetic_store(root)
    cfg, ev = TE._splits_config(root)
    (root / "splits.yaml").write_text(yaml.safe_dump(cfg))
    b = MS.SplitBuilder(cfg, ev, root, log=lambda *_: None)
    idx = pd.concat(pq.read_table(p).to_pandas() for p in (root / "index").rglob("*.parquet"))
    idx = idx[["pool", "row_id", "label", "model", "lineage"]]
    out = {"builder": b, "cfg": cfg, "idx": idx, "splits": {}}
    for exp, variant, lineages, styles in MS.runs(cfg):
        name = f"{exp}/{variant}"
        if name in SPLITS:
            df = b.build(lineages, styles)
            MS.write_split(MS.to_table(df), root / "splits" / f"{name}.parquet")
            out["splits"][name] = (MS.to_table(df).to_pandas(), lineages, styles)
            if name == SPLITS[3]:
                no_aux = df[df["bce_mask"] | ~df["role"].isin(["train", "dev"])]
                MS.write_split(MS.to_table(no_aux), root / "splits" / f"{NO_AUX}.parquet")
                out["splits"][NO_AUX] = (MS.to_table(no_aux).to_pandas(), lineages, styles)
    for rid, split_name, backbone, seed, two in RUNS:
        _write_run(root, rid, split_name, out["splits"][split_name][0], idx, backbone, seed, two)
    log = root / "logs" / "runs" / "queue.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(f"Mon 0{i % 10}:00 done   {r[0]}\n" for i, r in enumerate(RUNS)) + "Mon 09:00 ALL DONE\n")
    return out


def _run(root: Path, **kw) -> int:
    return A.run(root, root / "out", cfg_path=root / "splits.yaml", log=lambda *_: None, **kw)


def _read(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(root / "out" / name)


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        st = _store(root)
        assert _run(root) == 0
        out = root / "out"
        assert {p.name for p in out.iterdir()} == set(A.OUTPUTS) | {A.SOURCE}
        src = json.loads((out / A.SOURCE).read_text())
        assert src["n_failed_checks"] == 0 and src["queue_confirmed"]
        assert all(src["outputs_sha256"][f] == A.sha256(out / f) for f in A.OUTPUTS)
        checks = _read(root, "attribution_checks.csv")
        assert (checks["status"] == "ok").all(), checks[checks["status"] != "ok"][["run_id", "set", "detail"]]
        assert len(checks) == len(RUNS) * 5                                     # five evaluation sets per split

        # groups: outlier exposure and small classes rebuilt exactly as make_splits did
        gens = _read(root, "split_generator_groups.csv")
        b = st["builder"]
        for name, (split, lineages, styles) in st["splits"].items():
            g = gens[gens["split"] == name]
            oe = set(g.loc[g["group"] == A.OE, "generator"])
            held = {x for lin in lineages for x in b.held_back(lin, frozenset(styles))}
            in_test = set(g["generator"])
            assert oe == held & in_test, (name, oe, held)
            small = set(g.loc[g["group"] == A.SMALL, "generator"])
            assert not small & held and small <= set(_trained_unknown(split, st["idx"]))
        base = gens[gens["split"] == SPLITS[0]].set_index(["set", "label", "generator"])["group"].to_dict()
        assert base[("core_test", "fake", "z-image-turbo")] == "test_only_lineage"
        assert base[("core_test", "fake", "illustrious")] == "excluded_style"   # SDXL anime, not trained
        assert base[("core_validation", "fake", "qwen-image")] == "test_only_lineage"
        assert base[("reddit_test", "fake", "reddit")] == "wild"
        assert base[("reddit_test", "real", "reddit")] == "unseen_real_source"
        assert base[("core_test", "real", "imagenet")] == "unseen_real_source"
        assert base[("core_validation", "real", "laion")] == "known_real_source"
        assert base[("supplement_edit", "real", "coco-2017")] == "real_source_exposed_as_unknown_real"
        assert base[("supplement_t2i", "fake", "flux.1-krea-dev")] == "unseen_generator_trained_family"
        loo = gens[gens["split"] == SPLITS[1]]
        assert set(loo.loc[loo["lineage"].eq("flux2") & loo["label"].eq("fake"), "group"]) == {"held_out_family"}
        anime = gens[gens["split"] == SPLITS[2]].set_index(["set", "label", "generator"])["group"].to_dict()
        assert anime[("core_test", "fake", "illustrious")] == "unseen_generator_trained_family"  # anime trained here

        # closed set: every 4th known fake goes to unknown-generator, its own class second
        split = st["splits"][SPLITS[0]][0]
        cv = split[split["role"] == "test:core_validation"].merge(st["idx"], on=["pool", "row_id"])
        kf = cv[(cv["label"] == "fake") & (cv["attr_class"] != MS.UNKNOWN_GEN)]
        expect = 1 - kf["row_id"].map(flagged).mean()
        closed = _read(root, "attribution_closed_set.csv").set_index(["run_id", "set"])
        r = closed.loc[("baseline_all_families_resnet50_s0", "core_validation")]
        assert np.isclose(r["exact_acc_all_classes"], expect) and np.isclose(r["family_acc_all_classes"], expect)
        assert r["exact_acc_known_generators_only"] == 1 and r["n_known_generator_fakes"] == len(kf)
        assert closed.loc[("baseline_all_families_resnet50_s0", "core_test"), "status"].startswith("unavailable")
        assert np.isnan(closed.loc[("baseline_all_families_resnet50_s0", "core_test"), "exact_acc_all_classes"])

        # groups and routing
        grp = _read(root, "attribution_groups.csv")
        g0 = grp[(grp["run_id"] == "baseline_all_families_resnet50_s0")].set_index(["set", "group"])
        assert g0.loc[("core_validation", "trained_as_unknown"), "share_pred_unknown_generator"] == 1
        assert g0.loc[("core_test", "genuinely_unseen"), "share_pred_unknown_generator"] == 0
        assert g0.loc[("core_validation", "known_real_source"), "share_pred_correct_class"] == 1
        assert g0.loc[("core_test", "unseen_real_source"), "share_pred_unknown_real"] == 1
        assert bool(g0.loc[("core_test", "genuinely_unseen"), "genuinely_unseen"])
        assert not bool(g0.loc[("core_validation", "trained_as_unknown"), "genuinely_unseen"])

        # open set: within-set vs cross-set, undefined kept undefined
        os_ = _read(root, "open_set_auroc.csv")
        o0 = os_[os_["run_id"] == "baseline_all_families_resnet50_s0"].set_index(["scope", "set", "positives"])
        assert o0.loc[("within_set", "core_validation", "trained_as_unknown"), "auroc_p_unknown_gen"] == 1
        assert np.isclose(o0.loc[("within_set", "core_validation", "genuinely_unseen"), "auroc_p_unknown_gen"], expect)
        ct = o0.loc[("within_set", "core_test", "genuinely_unseen")]
        assert np.isnan(ct["auroc_p_unknown_gen"]) and ct["status_p_unknown_gen"].startswith("unavailable")
        assert ("cross_set", "core_validation+core_test", "all_unknown_generator_class") in o0.index

        # the quick-check script's table 3, reproduced, and its decomposition
        rec = _read(root, "e5_check_reconciliation.csv")
        t3 = rec[(rec["table"] == "3 open-set attribution") & (rec["backbone"] == "resnet50")
                 & (rec["seeds"].astype(str) == "0")].set_index(["quantity", "independent_definition"])
        ex = t3.xs("exact generator accuracy, known-generator fakes", level=0).iloc[0]
        assert np.isclose(ex["e5_check_definition"], expect) and np.isclose(ex["independent"], expect)
        ct_split = split[split["role"] == "test:core_test"].merge(st["idx"], on=["pool", "row_id"])
        cv_unk = cv[(cv["label"] == "fake") & (cv["attr_class"] == MS.UNKNOWN_GEN)]
        ct_unk = ct_split[ct_split["label"] == "fake"]
        n_unknown = len(cv_unk) + len(ct_unk)
        tu = set(_trained_unknown(split, st["idx"]))
        canon = lambda d: d["model"].map(lambda m: MS.read_taxonomy()["canonical"].get(m) or m)  # noqa: E731
        n_tu = int(canon(cv_unk).isin(tu).sum() + canon(ct_unk).isin(tu).sum())
        rt = t3.xs("share routed to unknown-generator", level=0)
        assert np.isclose(rt["e5_check_definition"].iloc[0], n_tu / n_unknown)   # mixes exposure into "unseen"
        assert set(np.round(rt["independent"], 9)) == {0.0, 1.0}
        assert int(ex["n_known"]) == len(kf) and int(ex["n_unknown_class"]) == n_unknown
        assert {"0", "1", "2", "0 1 2"} <= set(rec.loc[rec["table"] == "3 open-set attribution", "seeds"].astype(str))
        t3all = rec[rec["table"] == "3 open-set attribution"]
        assert t3all["same_fake_population_across_runs"].astype(bool).all()
        assert t3all["fake_population_sha256"].nunique() == 1                  # both backbones, every seed

        # pooled AUROC and the head ablation: identical rows, common seeds only, seed notes
        pooled = _read(root, "pooled_auroc.csv")
        assert (pooled["metric_scope"].str.startswith("pooled")).all()
        t2i = pooled[pooled["set"] == "supplement_t2i"]
        assert t2i["pooled_auroc"].isna().all() and (t2i["status"] == "unavailable: no reals in this set").all()
        abl = _read(root, "head_ablation_pooled.csv")
        e0 = abl[(abl["experiment"] == "baseline") & (abl["set"] == "core_validation")].iloc[0]
        assert str(e0["seeds"]) == "0 1" and e0["rows_identical_between_heads"] and e0["status"] == "ok"
        p = pooled.set_index(["run_id", "set"])["pooled_auroc"]
        two = np.mean([p[(f"baseline_all_families_resnet50_s{s}", "core_validation")] for s in (0, 1)])
        assert np.isclose(e0["two_heads_mean"], two)                            # seed 2 has no binary partner
        e2 = abl[(abl["comparison"] == "held_out_family_vs_all_reals") & (abl["set"] == "core_validation")].iloc[0]
        assert e2["seed_note"] == "seed 0 only, sd unavailable" and np.isnan(e2["two_heads_sd"])
        assert e2["n_fake"] == int((cv["lineage"] == "flux2").sum())
        t1 = rec[rec["table"] == "1 E5 on E0"]
        assert np.allclose(t1["e5_check_definition"], t1["independent"])

        # summary: mean over seeds with the seed list
        summ = _read(root, "attribution_summary.csv")
        s = summ[(summ["table"] == "closed_set") & (summ["metric"] == "exact_acc_all_classes")
                 & (summ["backbone"] == "resnet50") & (summ["experiment"] == "baseline")
                 & (summ["set"] == "core_validation")].iloc[0]
        assert s["n_seeds"] == 3 and str(s["seeds"]) == "0 1 2" and np.isclose(s["mean"], expect)

        # the e5_open_set figure's numbers, next to the known-generators-only variant
        loo = _read(root, "open_set_loo.csv")
        assert list(loo["run_id"]) == ["leave_one_out_without_flux2_resnet50_s0"]
        assert {"auroc_figure_protocol", "auroc_vs_known_generators_only"} <= set(loo.columns)

        cons = _read(root, "head_consistency.csv")
        assert cons["agreement"].between(0, 1).all()


def _corrupt_and_check(edit, expect_detail: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _store(root)
        (root / "out").mkdir()
        (root / "out" / "attribution_closed_set.csv").write_text("stale\n")   # from an earlier execution
        edit(root / "runs")
        assert _run(root) == 1
        assert not (root / "out" / "attribution_closed_set.csv").exists()
        assert not (root / "out" / A.SOURCE).exists()
        checks = _read(root, "attribution_checks.csv")
        bad = checks[checks["status"] == "failed"]
        assert len(bad) and bad["detail"].str.contains(expect_detail).all(), bad[["run_id", "set", "detail"]]
        assert _run(root, keep_going=True) == 0
        pooled = _read(root, "pooled_auroc.csv")
        failed = pooled.merge(bad[["run_id", "set"]], on=["run_id", "set"])
        assert (failed["status"] == "unavailable: checks failed").all() and failed["pooled_auroc"].isna().all()
        assert json.loads((root / "out" / A.SOURCE).read_text())["n_failed_checks"] == len(bad)


def _rewrite(run: Path, fn) -> None:
    t = pq.read_table(run / "preds.parquet").to_pandas()
    pq.write_table(pa.Table.from_pandas(fn(t), schema=schemas.PREDS_SCHEMA, preserve_index=False),
                   run / "preds.parquet")


def test_missing_row_fails():
    _corrupt_and_check(lambda runs: _rewrite(runs / "baseline_all_families_resnet50_s1",
                                             lambda t: t.drop(index=t.index[t["set"] == "core_test"][:1])),
                       "n_missing=1")


def test_label_mismatch_fails():
    def flip(t):
        i = t.index[t["set"] == "core_validation"][0]
        t.loc[i, "label"] = 1 - t.loc[i, "label"]
        return t
    _corrupt_and_check(lambda runs: _rewrite(runs / "baseline_all_families_resnet50_s0_binary", flip),
                       "n_label_mismatch=1")


def test_class_order_fails():
    def permute(runs):
        card = runs / "baseline_all_families_convnext_tiny_s0" / "model_card.json"
        c = json.loads(card.read_text())
        c["classes"] = c["classes"][::-1]
        card.write_text(json.dumps(c))
    _corrupt_and_check(permute, "class_order")


def test_quickcheck_mismatch_is_a_warning():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _store(root)
        mpath = root / "runs" / "baseline_all_families_resnet50_s2" / "metrics.json"
        m = json.loads(mpath.read_text())
        m["eval"]["core_test"]["auroc"] += 0.01
        mpath.write_text(json.dumps(m))
        assert _run(root) == 0
        checks = _read(root, "attribution_checks.csv").set_index(["run_id", "set"])
        assert checks.loc[("baseline_all_families_resnet50_s2", "core_test"), "status"] == "warning"
        rec = _read(root, "e5_check_reconciliation.csv")
        t1 = rec[(rec["table"] == "1 E5 on E0") & (rec["head"] == "two_heads") & (rec["set"] == "core_test")
                 & (rec["backbone"] == "resnet50")].iloc[0]
        assert np.isclose(t1["e5_check_definition"] - t1["independent"], 0.01 / 3)


def test_missing_unknown_classes_are_unavailable():
    """Runs without an unknown-generator (or unknown-real) class: routing and mean probabilities are unavailable,
    not 0; no 'Mean of empty slice' warning; the defined metrics of those runs and every other run are kept."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _store(root)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _run(root) == 0
        assert not [w for w in caught if "empty slice" in str(w.message)], [str(w.message) for w in caught]

        sd35, noaux = "single_family_sd35_resnet50_s0", "single_family_sd35_noaux_resnet50_s0"
        cards = {r: json.loads((root / "runs" / r / "model_card.json").read_text())["classes"] for r in (sd35, noaux)}
        assert MS.UNKNOWN_GEN not in cards[sd35] and MS.UNKNOWN_REAL in cards[sd35]
        assert MS.UNKNOWN_GEN not in cards[noaux] and MS.UNKNOWN_REAL not in cards[noaux]
        assert (_read(root, "attribution_checks.csv")["status"] == "ok").all()

        grp = _read(root, "attribution_groups.csv")
        a = grp[grp["run_id"] == sd35]
        assert len(a) and a["share_pred_unknown_generator"].isna().all() and a["mean_p_unknown_gen"].isna().all()
        assert a["share_pred_unknown_real"].notna().all() and a["mean_p_unknown_real"].notna().all()
        assert (a["status"] == f"partly unavailable: {A.NO_UNKNOWN_GEN}").all()
        b = grp[grp["run_id"] == noaux]
        assert len(b) and b[["share_pred_unknown_generator", "share_pred_unknown_real", "mean_p_unknown_gen",
                             "mean_p_unknown_real"]].isna().all().all()
        assert (b["status"] == f"partly unavailable: {A.NO_UNKNOWN_GEN}; {A.NO_UNKNOWN_REAL}").all()
        assert b["share_pred_known_generator"].notna().all() and b["share_pred_known_real_source"].notna().all()
        rest = grp[~grp["run_id"].isin([sd35, noaux])]
        assert (rest["status"] == "ok").all() and rest["share_pred_unknown_generator"].notna().all()
        assert rest["mean_p_unknown_gen"].notna().all() and rest["share_pred_unknown_real"].notna().all()

        os_ = _read(root, "open_set_auroc.csv")
        o = os_[os_["run_id"].isin([sd35, noaux])]
        assert len(o) and o["auroc_p_unknown_gen"].isna().all()
        assert (o["status_p_unknown_gen"] == f"unavailable: {A.NO_UNKNOWN_GEN}").all()
        cv = o[(o["set"] == "core_validation") & (o["scope"] == "within_set")]
        assert len(cv) and (cv["status_msp"] == "ok").all() and cv["auroc_msp"].notna().all()  # still defined

        summ = _read(root, "attribution_summary.csv")
        x = summ[(summ["table"] == "e5_check_cross") & summ["variant"].str.contains("single_family/sd35")]
        routing = x[x["metric"].str.startswith("routing_")]
        assert len(routing) and routing["mean"].isna().all()
        acc = x[x["metric"] == "exact_acc"]
        assert len(acc) and acc["mean"].notna().all()                         # defined metrics are kept

        closed = _read(root, "attribution_closed_set.csv").set_index(["run_id", "set"])
        assert closed.loc[(sd35, "core_validation"), "exact_acc_all_classes"] == 1     # sd-3.5 always right
        cons = _read(root, "head_consistency.csv")
        assert cons.loc[cons["run_id"].isin([sd35, noaux]), "agreement"].notna().all()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
