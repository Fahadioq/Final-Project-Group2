"""Self-contained checks for the ETL building blocks (no pytest needed).

    cd Code && python -m tests.test_etl
"""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from common import paths, schemas
from etl import views as V
from etl.header_feats import header_features
from etl.selection import DEFAULT_KEY, Selector, Targets, bucket_of, load_taxonomy, row_hash, waterfill
from etl.shard import process_shard

RNG = np.random.default_rng(0)


def _img(w: int, h: int, mode: str = "RGB") -> Image.Image:
    arr = RNG.integers(0, 256, size=(h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    im = Image.fromarray(arr).resize((w, h), Image.BILINEAR)
    return im.convert(mode)


def _encode(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_jpeg_quality_estimate():
    for q in (50, 75, 90, 95):
        hf = header_features(_encode(_img(320, 240), "JPEG", quality=q))
        assert hf["fmt"] == "JPEG" and abs(hf["jpeg_quality"] - q) <= 2, (q, hf["jpeg_quality"])
    assert header_features(_encode(_img(320, 240), "JPEG", quality=90, subsampling=0))["jpeg_subsampling"] == "444"


def test_header_png_and_garbage():
    hf = header_features(_encode(_img(300, 200), "PNG"))
    assert hf["fmt"] == "PNG" and hf["jpeg_quality"] is None and (hf["width"], hf["height"]) == (300, 200)
    assert header_features(b"not an image")["header_ok"] is False
    assert header_features(None)["header_ok"] is False


def test_views_and_eligibility():
    big = _img(3000, 2000)                       # 6 MP -> capped to ~1 MP for C, N stored
    assert V.needs_native(*big.size)
    assert abs(np.prod(V.capped_size(*big.size)) / 1e6 - 1.0) < 0.01
    for f in (V.view_c, V.view_r, V.view_n):
        out = f(big)
        assert out.shape == (256, 256, 3) and out.dtype == np.uint8
    small = _img(1024, 1024)
    assert not V.needs_native(*small.size)
    assert np.array_equal(V.view_c(small), V.view_n(small))   # <= 2 MP: C is native pixels
    assert V.eligibility(dict(header_ok=True, width=300, height=200))[1] == "too_small"
    assert V.eligibility(dict(header_ok=True, width=20000, height=300))[1] == "too_small_after_cap"
    assert V.eligibility(dict(header_ok=True, width=512, height=512))[0]
    assert V.view_c_scaled(small, 0.5).shape == (256, 256, 3)


def test_selection_math():
    alloc = waterfill({"a": 100, "b": 5000, "c": 9000}, total_cap=3000, item_cap=2500)
    assert abs(sum(alloc.values()) - 3000) < 1 and alloc["a"] == 100 and alloc["b"] <= 2500
    assert waterfill({"a": 10, "b": 20}, 1000, 15) == {"a": 10, "b": 15}
    u = row_hash("row-1")
    assert u == row_hash("row-1") and 0 <= u < 1
    tax = {"sd-1.5": "sd12"}
    assert bucket_of("real", "laion", tax) == ("real", "real:laion")
    assert bucket_of("fake", "sd-1.5", tax) == ("sd12", "fake:sd-1.5")
    assert bucket_of("fake", "brand-new", tax) == ("unmapped", "fake:brand-new")

    t = Targets(lineage_cap=1000, string_cap=600, real_caps={"laion": 500}, real_default_cap=100,
                unmapped_cap=10, exclude_cap=5)
    s = Selector(t)
    assert s.thresholds(10) == {DEFAULT_KEY: 1.0}            # warm-up keeps everything
    s.update(dict(eligible={"fake:a": 1000, "fake:b": 50, "real:laion": 400}, kept={"fake:a": 1000, "fake:b": 50,
                  "real:laion": 400}, lineage={"fake:a": "sd12", "fake:b": "sd12", "real:laion": "real"}))
    th = s.thresholds(9)
    assert th["fake:a"] == 0.0                                # already above its string cap
    assert th["fake:b"] == 1.0                                # rare string: keep everything
    assert th["real:laion"] == 0.0 or th["real:laion"] < 0.05
    assert all(0.0 <= v <= 1.0 for v in th.values())

    # a lineage with a single model string must be able to reach the lineage cap, not the string cap
    s1 = Selector(t)
    s1.update(dict(eligible={"fake:solo": 500}, kept={"fake:solo": 500}, lineage={"fake:solo": "sd35"}))
    tgt, _ = s1.targets(horizon=10)
    assert tgt["fake:solo"] == 1000, tgt          # lineage_cap, not string_cap (600)
    assert abs(s1.thresholds(9)["fake:solo"] - 500 / 4500) < 1e-9


def test_splits_config_consistent():
    """configs/splits.yaml names only lineages and styles the taxonomy defines, and its lists don't overlap."""
    import csv
    cfg = yaml.safe_load(open(paths.CONFIG_DIR / "splits.yaml"))
    rows = list(csv.DictReader(open(paths.TAXONOMY_CSV, newline="")))
    assert all(None not in r and None not in r.values() for r in rows)   # every row has every column
    lineages = {r["lineage"] for r in rows}
    groups = [set(cfg[k]) for k in ("train_lineages", "test_only_lineages", "never_use_lineages")]
    for g in groups:
        assert g <= lineages, g - lineages
    assert sum(map(len, groups)) == len(set().union(*groups)), "a lineage is listed twice"
    styles = {r["style"] for r in rows if r["style"]}
    assert set(cfg["test_only_styles"]) <= styles
    for name, run in cfg.get("extra_runs", {}).items():
        assert set(run["train_lineages"]) <= groups[0], name           # only training families
        assert set(run.get("test_only_styles", [])) <= styles, name


def _synthetic_shard(path: Path) -> None:
    rows = [  # (label, model, bytes)
        ("real", "laion", _encode(_img(3000, 2000), "JPEG", quality=80)),     # > 2 MP: C, R, N
        ("fake", "sd-1.5", _encode(_img(1024, 1024), "PNG")),
        ("real", "laion", _encode(_img(200, 150), "JPEG", quality=75)),       # too small
        ("fake", "sd-1.5", b"\x89PNG broken"),                                # header error
        ("fake", "flux.1-dev", _encode(_img(768, 512), "WEBP", quality=90)),
        ("fake", "flux.1-dev", _encode(_img(512, 512, "RGBA"), "PNG")),
        ("real", "pexels", _encode(_img(600, 400, "L"), "JPEG", quality=95)),
    ]
    image_t = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({
        "image": pa.array([{"bytes": b, "path": None} for _, _, b in rows], type=image_t),
        "prompt": [f"prompt {i}" for i in range(len(rows))],
        "label": [r[0] for r in rows], "model": [r[1] for r in rows], "type": ["base"] * len(rows),
        "release_date": ["2024-01"] * len(rows), "row_id": [f"r{i}" for i in range(len(rows))],
        "image_sha256": [f"h{i}" for i in range(len(rows))],
    })
    pq.write_table(table, path, row_group_size=3)


def test_process_shard_end_to_end():
    cfg = yaml.safe_load(open(paths.CONFIG_DIR / "etl_core_train.yaml"))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "train-99999-of-00032-00000.parquet"
        _synthetic_shard(src)
        stats = process_shard(dict(path=str(src), shard="core/" + src.name, pool="test_pool",
                                   thresholds={DEFAULT_KEY: 1.0}, taxonomy={"sd-1.5": "sd12", "flux.1-dev": "flux1"},
                                   cfg=cfg, of_data=tmp))
        assert stats["n_rows"] == 7 and stats["n_kept"] == 5 and stats["n_native"] == 1, stats
        assert stats["skips"] == {"too_small": 1, "header_error": 1}, stats["skips"]
        idx = pq.read_table(paths.index_path("test_pool", src.stem, tmp))
        schemas.validate(idx, schemas.INDEX_SCHEMA)
        d = idx.to_pandas()
        assert sorted(d.loc[d.kept, "view_off"]) == [0, 1, 2, 3, 4]
        assert (d.loc[~d.kept, "view_off"] == -1).all()
        c = np.load(paths.view_path("C", "test_pool", src.stem, tmp), mmap_mode="r")
        r = np.load(paths.view_path("R", "test_pool", src.stem, tmp), mmap_mode="r")
        n = np.load(paths.view_path("N", "test_pool", src.stem, tmp), mmap_mode="r")
        assert c.shape == r.shape == (5, 256, 256, 3) and n.shape == (1, 256, 256, 3)
        assert not list(Path(tmp).rglob("*.tmp*"))
        del c, r, n

        # load_index reads an index under any root, with lineage from the current taxonomy CSV
        from etl.census import load_index
        li = load_index("test_pool", ["row_id", "label", "model", "lineage"], root=tmp)
        assert len(li) == 7
        assert dict(zip(li["model"], li["lineage"])) == {"laion": "real", "pexels": "real", "sd-1.5": "sd12",
                                                         "flux.1-dev": "flux1"}

        # resume check: complete outputs pass; a truncated array or a missing index fails. The pool comes
        # from the shard's stats; entries written before stats carried it default to core_train.
        from etl.stream import outputs_ok
        assert stats["pool"] == "test_pool"
        entry = {"stats": stats}
        assert outputs_ok(entry, tmp)
        assert not outputs_ok({"stats": {k: v for k, v in stats.items() if k != "pool"}}, tmp)
        cpath = paths.view_path("C", "test_pool", src.stem, tmp)
        data = cpath.read_bytes()
        cpath.write_bytes(data[: len(data) // 2])
        assert not outputs_ok(entry, tmp)
        cpath.write_bytes(data)
        assert outputs_ok(entry, tmp)
        paths.index_path("test_pool", src.stem, tmp).unlink()
        assert not outputs_ok(entry, tmp)


def test_process_shard_paired_source():
    """supplement_edit rows: each edit also indexes its source photo as a real row, kept when the edit is."""
    from etl.shard import SOURCE_SUFFIX, SOURCE_TYPE
    cfg = yaml.safe_load(open(paths.CONFIG_DIR / "etl_core_train.yaml"))
    rows = [  # (edit bytes, source bytes, source dataset); the last edit is too small, so neither is kept
        (_encode(_img(1024, 768), "PNG"), _encode(_img(640, 480), "JPEG", quality=90), "coco-2017-train"),
        (_encode(_img(512, 512), "WEBP"), _encode(_img(3000, 2000), "JPEG", quality=95), "yfcc15m"),
        (_encode(_img(768, 768), "PNG"), _encode(_img(200, 150), "JPEG", quality=80), "ffhq"),   # source too small
        (_encode(_img(200, 200), "PNG"), _encode(_img(640, 480), "JPEG", quality=90), "coco-2017-train"),
    ]
    image_t = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    n = len(rows)
    table = pa.table({
        "image": pa.array([{"bytes": e, "path": None} for e, _, _ in rows], type=image_t),
        "label": ["fake"] * n, "model": ["black-forest-labs/FLUX.2-dev"] * n, "type": ["image_edit"] * n,
        "release_date": ["2025-11-22"] * n, "row_id": [f"supplement_edit/e{i}" for i in range(n)],
        "image_sha256": [f"e{i}" for i in range(n)],
        "source_image": pa.array([{"bytes": s, "path": None} for _, s, _ in rows], type=image_t),
        "source_dataset": [d for _, _, d in rows], "source_sha256": [f"s{i}" for i in range(n)],
        "instruction": ["make it blue"] * n,
    })
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "supplement_edit-2026-11-00000.parquet"
        pq.write_table(table, src, row_group_size=3)
        stats = process_shard(dict(path=str(src), shard=src.name, pool="edit_pool", thresholds={DEFAULT_KEY: 1.0},
                                   taxonomy={"black-forest-labs/FLUX.2-dev": "flux2"}, cfg=cfg, of_data=tmp,
                                   paired_source=True))
        d = pq.read_table(paths.index_path("edit_pool", src.stem, tmp)).to_pandas().set_index("row_id")
        assert stats["n_rows"] == 8 and stats["n_kept"] == 5 and stats["n_native"] == 1, stats
        s0 = d.loc["supplement_edit/e0" + SOURCE_SUFFIX]
        assert (s0.label, s0.model, s0.type, s0.lineage, s0.image_sha256) == ("real", "coco-2017-train", SOURCE_TYPE,
                                                                             "real", "s0")
        assert s0.hash_u == d.loc["supplement_edit/e0"].hash_u and s0.kept
        assert d.loc["supplement_edit/e2"].kept and not d.loc["supplement_edit/e2" + SOURCE_SUFFIX].kept
        assert not d.loc["supplement_edit/e3"].kept and not d.loc["supplement_edit/e3" + SOURCE_SUFFIX].kept
        assert d.loc["supplement_edit/e3" + SOURCE_SUFFIX].eligible          # eligible, but its edit is not kept
        # the stored pixels of a source row are the source photo, not the edit
        c = np.load(paths.view_path("C", "edit_pool", src.stem, tmp))
        src_c = V.view_c(V.load_rgb(rows[0][1]))
        assert np.array_equal(c[d.loc["supplement_edit/e0" + SOURCE_SUFFIX].view_off], src_c)
        assert not np.array_equal(c[d.loc["supplement_edit/e0"].view_off], src_c)


def test_eval_plan():
    from etl.selection import static_thresholds
    from etl.stream import choose_files, load_eval_config, plan_from_counts
    for pool in ("core_validation", "core_test", "reddit_test", "supplement_t2i", "supplement_edit"):
        cfg = load_eval_config(pool)             # raises if views/eligibility differ from core_train's
        assert cfg["pool"] == pool and cfg["revision"] in ("v2.0", "v2.1")

    # files grouped by generator: files_per_model picks that many per generator, spread over its files
    counts = {f"f{i:02d}": {"fake:a" if i < 6 else "fake:b": 100} for i in range(10)}
    counts["f05"] = {"fake:a": 60, "fake:b": 40}
    assert choose_files(counts, None) == sorted(counts)
    assert choose_files(counts, 2) == ["f01", "f04", "f07", "f09"]
    assert choose_files(counts, 1) == ["f03", "f08"]

    # fixed thresholds: per-string caps without a lineage cap; eligibility rates raise p; .inf keeps all
    t = Targets(lineage_cap=None, string_cap=100, real_caps={"laion": 50, "reddit": float("inf")},
                real_default_cap=10, unmapped_cap=5, exclude_cap=0)
    lin = {"fake:a": "sd12", "fake:b": "sd12", "real:laion": "real", "real:reddit": "real", "fake:x": "unmapped",
           "fake:sana": "exclude"}
    th = static_thresholds({"fake:a": 1000, "fake:b": 50, "real:laion": 1000, "real:reddit": 7000, "fake:x": 100,
                            "fake:sana": 10}, lin, t, elig_rate={"real:laion": 0.5}, headroom=1.2)
    assert abs(th["fake:a"] - 0.12) < 1e-9 and th["fake:b"] == 1.0
    assert abs(th["real:laion"] - 1.2 * 50 / 500) < 1e-9 and th["real:reddit"] == 1.0
    assert abs(th["fake:x"] - 0.06) < 1e-9 and th["fake:sana"] == 0.0

    cfg = load_eval_config("supplement_edit")
    raw = {f"supplement/edit/f{i:03d}.parquet": {("fake", "black-forest-labs/FLUX.2-dev" if i < 5 else "x/y"): 1000}
           for i in range(10)}
    plan = plan_from_counts(cfg, load_taxonomy(paths.TAXONOMY_CSV), raw, {})
    assert plan["files"] == [f"supplement/edit/f{i:03d}.parquet" for i in (1, 3, 6, 8)], plan["files"]
    assert plan["rows"] == {"fake:black-forest-labs/FLUX.2-dev": 2000, "fake:x/y": 2000}
    assert plan["lineage"]["fake:black-forest-labs/FLUX.2-dev"] == "flux2"
    assert abs(plan["thresholds"]["fake:x/y"] - 1.2 * 600 / 2000) < 1e-6
    assert json.loads(json.dumps(plan)) == plan                           # saved as JSON as-is


# ---- make_splits on a synthetic index ---------------------------------------------------------------------------

def _write_index(root: Path, pool: str, rows: list[dict]) -> None:
    """Index rows (INDEX_SCHEMA) from dicts with at least row_id, label, model; every row stored unless view_off<0."""
    from etl.selection import bucket_of, load_taxonomy, row_hash
    tax = load_taxonomy(paths.TAXONOMY_CSV)
    full = []
    for i, r in enumerate(rows):
        lineage, bucket = bucket_of(r["label"], r["model"], tax)
        d = dict(row_id=r["row_id"], image_sha256=r.get("sha", "sha-" + r["row_id"]), pool=pool, shard="c0",
                 row_group=0, row_in_group=i, label=r["label"], model=r["model"], type=r.get("type", "base"),
                 release_date=None, prompt_hash=r.get("prompt"), lineage=lineage, bucket=bucket, fmt="PNG",
                 width=512, height=512, mode="RGB", file_bytes=1000, jpeg_quality=None, jpeg_subsampling=None,
                 progressive=False, has_exif=False, has_icc=False, n_frames=1, header_ok=True, eligible=True,
                 skip_reason="", hash_u=row_hash(r["row_id"]), p_keep=1.0, kept=r.get("view_off", 0) >= 0,
                 decode_ok=r.get("view_off", 0) >= 0, view_off=r.get("view_off", i), n_off=-1)
        full.append(d)
    table = pa.Table.from_pylist(full, schema=schemas.INDEX_SCHEMA)
    schemas.validate(table, schemas.INDEX_SCHEMA)
    out = paths.index_path(pool, "c0", root)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)


def _synthetic_store(root: Path) -> None:
    from etl.shard import SOURCE_SUFFIX, SOURCE_TYPE
    train_fakes = {  # model string -> rows; lineages from the real taxonomy
        "sd-1.5": 150, "sd-2.1": 80, "sd-turbo": 25, "sdxl": 140, "sdxl-turbo": 60, "realvisxl_v4.0": 15,
        "animagine-xl-3.0": 60, "pony": 20, "sd-3.5": 250, "flux.1-dev": 150, "flux.1-schnell": 100,
        "flux.2-dev": 120, "flux.2-klein-4b": 100, "dalle-3": 130, "gpt-image-1": 100, "mystic": 20,
        "wan-video-2.2": 150, "hunyuan-video": 90, "kling-video-v2.5-turbo": 12, "qwen-image": 100,
        "tiny-random-sana": 10, "amateur-photography-v6": 10,
    }
    rows = [dict(row_id=f"t-{m}-{i}", label="fake", model=m, prompt=f"p{(i * 7 + len(m)) % 500}")
            for m, n in train_fakes.items() for i in range(n)]
    rows += [dict(row_id=f"t-{s}-{i}", label="real", model=s, prompt=f"p{i % 500}" if s == "laion" else None)
             for s in ("laion", "pexels") for i in range(1500)]
    rows += [dict(row_id=f"t-unstored-{i}", label="fake", model="sd-1.5", view_off=-1) for i in range(50)]
    _write_index(root, "core_train", rows)

    val = [dict(row_id=f"v-{m}-{i}", label="fake", model=m) for m in train_fakes for i in range(30)]
    val += [dict(row_id=f"v-{s}-{i}", label="real", model=s) for s in ("laion", "pexels") for i in range(100)]
    from etl.selection import row_hash
    first_laion = min((r["row_id"] for r in rows if r["model"] == "laion"), key=row_hash)   # in every run's reals
    val.append(dict(row_id="v-leak", label="real", model="laion", sha="sha-" + first_laion))
    _write_index(root, "core_validation", val)
    _write_index(root, "core_test", [dict(row_id=f"ct-{m}-{i}", label=lab, model=m) for lab, m, n in (
        ("fake", "z-image-turbo", 40), ("fake", "illustrious", 30), ("fake", "lumina-17-2-25", 10),
        ("real", "imagenet", 100), ("real", "docci", 50)) for i in range(n)])
    _write_index(root, "reddit_test", [dict(row_id=f"r-{lab}-{i}", label=lab, model="reddit")
                                       for lab, n in (("fake", 120), ("real", 60)) for i in range(n)])
    _write_index(root, "supplement_t2i", [dict(row_id=f"s-{m}-{i}", label="fake", model=m) for m, n in (
        ("krea/Krea-2-Turbo", 50), ("black-forest-labs/FLUX.1-Krea-dev", 20)) for i in range(n)])
    edit = []
    datasets = ("coco-2017-train", "ffhq", "relaion2B-en-research-safe", "yfcc15m")
    for m in ("black-forest-labs/FLUX.2-dev", "meituan-longcat/LongCat-Image-Edit"):
        for i in range(80):
            rid = f"supplement_edit/{m.split('/')[1]}-{i}"
            edit.append(dict(row_id=rid, label="fake", model=m, type="image_edit"))
            # sources shared by both editors (same photo, same sha); every 9th photo was not stored
            edit.append(dict(row_id=rid + SOURCE_SUFFIX, label="real", model=datasets[i % 4], type=SOURCE_TYPE,
                             sha=f"photo-{i}", view_off=-1 if i % 9 == 0 else 0))
    _write_index(root, "supplement_edit", edit)


def _splits_config(root: Path):
    cfg = yaml.safe_load(open(paths.CONFIG_DIR / "splits.yaml"))
    cfg.update(fakes_per_lineage=200, min_class_images=20, aux_reals_max=1000)
    ev = yaml.safe_load(open(paths.CONFIG_DIR / "etl_eval.yaml"))
    small = dict(core_validation=(20, {"laion": 200, "pexels": 200}), core_test=(30, {"imagenet": 40, "docci": 40}),
                 reddit_test=(60, {"reddit": float("inf")}), supplement_t2i=(15, {}), supplement_edit=(70, {}))
    for pool, (cap, real) in small.items():
        ev["pools"][pool]["targets"].update(string_cap=cap, unmapped_cap=cap, real_caps=real)
    return cfg, ev


def test_make_splits_synthetic():
    from etl import make_splits as MS
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _synthetic_store(root)
        cfg, ev = _splits_config(root)
        b = MS.SplitBuilder(cfg, ev, root, log=lambda *_: None)
        tax = MS.read_taxonomy()
        lineage_of = {m: tax.loc[m, "lineage"] for m in tax.index}
        style_of = {m: tax.loc[m, "style"] for m in tax.index}
        canon = {m: tax.loc[m, "canonical"] for m in tax.index}
        idx = pd.concat(pq.read_table(p).to_pandas() for p in (root / "index").rglob("*.parquet"))
        info = idx.set_index(["pool", "row_id"])
        splits = {}
        for exp, variant, lineages, styles in MS.runs(cfg):
            splits[f"{exp}/{variant}"] = b.build(lineages, styles)
        assert len(splits) == 1 + 7 + 7 + 1

        for name, s in splits.items():
            s = MS.to_table(s).to_pandas()                                          # only what the file holds
            s = s.join(info[["label", "model", "image_sha256", "prompt_hash", "view_off"]], on=["pool", "row_id"])
            assert not s.duplicated(["pool", "row_id"]).any() and (s["view_off"] >= 0).all(), name
            fit = s[s["role"].isin(["train", "dev"]) & s["bce_mask"]]
            fakes = fit[fit["label"] == "fake"]
            lins = {lineage_of[m] for m in fakes["model"]}
            assert lins <= set(cfg["train_lineages"]), (name, lins)
            assert (fakes.groupby(fakes["model"].map(lineage_of)).size() <= 200).all(), name
            assert (fit["label"] == "real").sum() == len(fakes), name                 # balanced
            assert set(fit.loc[fit["label"] == "real", "model"]) <= {"laion", "pexels"}
            if name != "single_family/sdxl_with_anime":
                assert not fakes["model"].map(style_of).isin(["anime", "illustration"]).any(), name
            # dev grouped by prompt: a prompt is never on both sides
            ph = fit.dropna(subset=["prompt_hash"]).groupby("prompt_hash")["role"].nunique()
            assert (ph == 1).all(), name
            # unknown-generator exposure only from the run's own lineages
            unk = fakes[fakes["attr_class"] == MS.UNKNOWN_GEN]
            assert {lineage_of[m] for m in unk["model"]} <= set(lins), name
            known = set(fit["attr_class"]) - {MS.UNKNOWN_GEN}
            # aux reals: train only, bce masked, unknown-real, never LAION
            aux = s[~s["bce_mask"]]
            assert len(aux) and (aux["role"] == "train").all() and (aux["attr_class"] == MS.UNKNOWN_REAL).all()
            assert set(aux["model"]) <= set(cfg["aux_real_sources"]) and aux["image_sha256"].is_unique
            # test sets
            test = s[s["role"].str.startswith("test:")]
            assert set(test["role"]) == {f"test:{p}" for p in cfg["eval_pools"]}, name
            assert not set(test["image_sha256"]) & set(fit["image_sha256"]), name    # no training bytes in test
            assert "v-leak" not in set(test["row_id"])                               # dropped: training bytes
            assert not test["model"].isin(["lumina-17-2-25"]).any()                  # never-use lineage dropped
            exp_attr = np.where(test["model"].map(canon).isin(known), test["model"].map(canon),
                                np.where(test["label"] == "fake", MS.UNKNOWN_GEN, MS.UNKNOWN_REAL))
            assert (test["attr_class"].to_numpy() == exp_attr).all(), name
            per = test.groupby(["role", "model"]).size()
            cv = per["test:core_validation"]
            assert cv.drop(["laion", "pexels"]).max() <= 20 and cv["laion"] == 100 and cv["pexels"] == 100
            assert per["test:core_test"]["imagenet"] == 40
            assert per["test:reddit_test"].to_dict() == {"reddit": 60 + 60}          # 60 fakes + every real
            edit = test[test["role"] == "test:supplement_edit"]
            photos = edit[edit["label"] == "real"]
            assert len(photos) and photos["image_sha256"].is_unique
            assert not set(photos["image_sha256"]) & set(aux["image_sha256"]), name  # halves are disjoint
            assert (edit[edit["label"] == "fake"].groupby("model").size() <= 70).all()

        sdxl_only = splits["single_family/sdxl"]
        reals = {k: set(v.loc[v["role"].isin(["train", "dev"]) & v["bce_mask"] & v["pool"].eq("core_train")
                              & v["row_id"].str.contains("-laion-|-pexels-"), "row_id"]) for k, v in splits.items()}
        # nested real pool; the style ablation has exactly its pair's reals
        assert reals["single_family/sd12"] <= reals["leave_one_out/without_sd12"] <= reals["baseline/all_families"]
        assert reals["single_family/sdxl"] == reals["single_family/sdxl_with_anime"]
        anime = splits["single_family/sdxl_with_anime"]
        MS.check_pair("single_family/sdxl_with_anime", anime, "single_family/sdxl", sdxl_only)
        first_real = sdxl_only.loc[(sdxl_only["role"] == "train") & (sdxl_only["label"] == "real"), "row_id"].head(1)
        short = sdxl_only[~sdxl_only["row_id"].isin(first_real)]
        try:                                                                          # a missing real is caught
            MS.check_pair("single_family/sdxl_with_anime", anime, "single_family/sdxl", short)
            raise AssertionError("check_pair accepted different reals")
        except SystemExit:
            pass
        fit_ids = {k: v.loc[v["role"].isin(["train", "dev"]), "row_id"] for k, v in (("a", anime), ("s", sdxl_only))}
        assert fit_ids["a"].str.contains("animagine|pony").any()
        assert not fit_ids["s"].str.contains("animagine|pony").any()
        # held back: smallest generators near 15%; never in a one-generator lineage
        assert b.held_back("sd35", frozenset(cfg["test_only_styles"])) == []
        assert MS.holdback(pd.Series({"a": 50, "b": 50, "c": 50}), 0.15) == []        # 33% is further than 0%
        assert MS.holdback(pd.Series({"a": 10, "b": 5, "big": 85}), 0.15) == ["b", "a"]
        sd35 = splits["single_family/sd35"]
        assert not (sd35["role"].isin(["train", "dev"]) & (sd35["attr_class"] == MS.UNKNOWN_GEN)).any()
        # leave one out: the held-out family is only in test, as unknown-generator
        h = splits["leave_one_out/without_flux1"]
        hv = h[(h["role"] == "test:core_validation") & h["row_id"].str.startswith("v-flux.1")]
        assert len(hv) and (hv["attr_class"] == MS.UNKNOWN_GEN).all()
        assert not h.loc[h["role"].isin(["train", "dev"]), "row_id"].str.contains("flux.1").any()

        # the command line writes every split and the summary
        out = root / "splits"
        assert "v-leak" in set(b.tests["core_validation"]["row_id"])                 # it was there before the drop
        (root / "splits.yaml").write_text(yaml.safe_dump(cfg))
        (root / "etl_eval.yaml").write_text(yaml.safe_dump(ev))
        assert MS.main(["--root", tmp, "--summary", str(root / "summary.csv"), "--config", str(root / "splits.yaml"),
                        "--eval-config", str(root / "etl_eval.yaml")]) == 0
        assert len(list(out.rglob("*.parquet"))) == 16
        summary = pd.read_csv(root / "summary.csv")
        assert set(summary["split"]) == set(splits)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
