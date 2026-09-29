"""Dataset adapters (COCO / YOLO), collection loader, image folders and upload ingestion.

The bundled demo collections are checked against their *source files* (COCO JSON / YOLO label text parsed
independently here) and, for the benign defects, against the scenario answer key (tests may read it; the
analysis code may not).
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import shutil
import struct
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvia.config import LOCAL_LIMITS
from cvia.core.canonical import canonical_json, normalize_floats
from cvia.core.schemas import SEVERITY_ORDER
from cvia.datasets import (
    DatasetUploadError,
    detect_format,
    ingest_image_zip,
    ingest_zip,
    load_collection,
    load_image_folder,
)
from cvia.datasets import loader as loader_mod
from cvia.datasets.common import (
    MAX_BATCH_CHARS,
    FileIndex,
    clean_batch,
    clean_contributor,
    finite_number,
    id_key,
    normalize_class_name,
    normalize_rel_path,
    parse_yolo_names,
    parse_yolo_names_map,
)
from cvia.datasets.loader import manifest_digest

CLASSES4 = ["vehicle", "aircraft", "building", "storage_tank"]


# ============================================================================================ helpers


def img_bytes(w: int = 40, h: int = 30, seed: int = 0, fmt: str = "JPEG") -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def png_header_only(w: int, h: int) -> bytes:
    """A PNG whose IHDR declares ``w x h`` pixels but whose file is tiny (decompression-bomb header)."""
    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 64)) + chunk(b"IEND", b"")


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    return path


def coco_sub(root: Path, images: list, annotations: list, categories: list, files: dict[str, bytes] | None = None,
             info: dict | None = None, submission: dict | None = None, ann_name: str = "annotations.json") -> Path:
    for rel, data in (files or {}).items():
        write(root / rel, data)
    doc: dict = {"images": images, "annotations": annotations, "categories": categories}
    if info is not None:
        doc["info"] = info
    write(root / ann_name, json.dumps(doc))
    if submission is not None:
        write(root / "submission.json", json.dumps(submission))
    return root


def yolo_sub(root: Path, names: tuple[str, str] | None, images: dict[str, bytes], labels: dict[str, str],
             submission: dict | None = None) -> Path:
    if names is not None:
        write(root / names[0], names[1])
    for rel, data in images.items():
        write(root / rel, data)
    for rel, text in labels.items():
        write(root / rel, text)
    if submission is not None:
        write(root / "submission.json", json.dumps(submission))
    return root


def taxonomy(root: Path, classes: list[str], aliases: dict | None = None) -> None:
    doc: dict = {"classes": classes}
    if aliases:
        doc["aliases"] = aliases
    write(root / "taxonomy.json", json.dumps(doc))


def codes(ds) -> Counter:
    return Counter(i.code for i in ds.issues)


def issues_of(ds, code: str) -> list:
    return [i for i in ds.issues if i.code == code]


def check_invariants(ds) -> None:
    """Contract every consumer relies on."""
    ids = [r.image_id for r in ds.images]
    assert len(ids) == len(set(ids)), "image ids must be unique"
    ann_ids = [a.ann_id for r in ds.images for a in r.annotations]
    assert len(ann_ids) == len(set(ann_ids)), "annotation ids must be unique"
    cats = set(ds.categories)
    for r in ds.images:
        assert "\\" not in r.image_id and "\\" not in r.file_name
        assert r.image_id.startswith(r.contributor + "/")
        assert r.file_name == r.file_name.strip("/")
        for a in r.annotations:
            assert a.image_id == r.image_id
            assert a.label in cats, f"label {a.label} missing from categories"
            assert len(a.bbox) == 4 and all(np.isfinite(a.bbox))
        if r.path is not None:
            assert r.path.is_file()
            assert str(r.path).startswith(str(ds.root)), "files are only ever read inside the dataset root"
    for i in ds.issues:
        assert i.severity in SEVERITY_ORDER


CATS2 = [{"id": 1, "name": "vehicle"}, {"id": 2, "name": "aircraft"}]


# ============================================================================================ bundled demo


@pytest.fixture(scope="module")
def demo(assets_dir):
    return {n: load_collection(assets_dir / "scenarios" / n) for n in ("demo-clean", "demo-attack")}


@pytest.mark.parametrize("which", ["demo-clean", "demo-attack"])
def test_demo_collection_structure(demo, which):
    ds = demo[which]
    check_invariants(ds)
    assert ds.categories == CLASSES4
    assert len(ds.submissions) == 5
    assert Counter(s.format for s in ds.submissions) == {"coco": 3, "yolo": 2}
    assert len(ds.contributors) == 5
    assert len(ds.images) >= 5 * 64
    assert all(r.readable and r.width == 160 and r.height == 160 for r in ds.images)
    assert all(len(r.extra["sha256"]) == 64 for r in ds.images)
    for s in ds.submissions:
        assert s.n_images == sum(1 for r in ds.images if r.contributor == s.contributor)
        assert len(s.batches) == 2
        assert set(s.category_map.values()) == set(CLASSES4)
    assert ds.n_annotations > 3 * len(ds.images) // 2


@pytest.mark.parametrize("which", ["demo-clean", "demo-attack"])
def test_demo_classes_mapped_by_name_not_by_id(demo, assets_dir, which):
    """Contributors use different COCO category ids / YOLO index orders; mapping must go through names."""
    ds = demo[which]
    raw_vehicle_ids = set()
    for sd in sorted((assets_dir / "scenarios" / which / "contributions").iterdir()):
        meta = json.loads((sd / "submission.json").read_text())
        sub = next(s for s in ds.submissions if s.contributor == meta["contributor"])
        if meta["format"] == "coco":
            cats = json.loads((sd / "annotations.json").read_text())["categories"]
            expected = {str(c["id"]): c["name"] for c in cats}
        else:
            lines = (sd / "data.yaml").read_text().splitlines()
            idx = lines.index("names:")
            expected = {ln.split(":")[0].strip(): ln.split(":")[1].strip() for ln in lines[idx + 1:] if ln.startswith("  ")}
        assert sub.category_map == expected
        raw_vehicle_ids.add((meta["format"], next(k for k, v in expected.items() if v == "vehicle")))
    assert len(raw_vehicle_ids) >= 3, "fixture should exercise differing raw ids for the same class"


@pytest.mark.parametrize("which", ["demo-clean", "demo-attack"])
def test_demo_annotations_rederived_from_source_files(demo, assets_dir, which):
    ds = demo[which]
    by_id = ds.by_id()
    n_checked = 0
    for sd in sorted((assets_dir / "scenarios" / which / "contributions").iterdir()):
        meta = json.loads((sd / "submission.json").read_text())
        c = meta["contributor"]
        if meta["format"] == "coco":
            doc = json.loads((sd / "annotations.json").read_text())
            names = {cat["id"]: cat["name"] for cat in doc["categories"]}
            per_image = defaultdict(list)
            for a in doc["annotations"]:
                per_image[a["image_id"]].append((names[a["category_id"]], tuple(round(float(v), 3) for v in a["bbox"])))
            for im in doc["images"]:
                rec = by_id[f"{c}/{im['file_name']}"]
                got = sorted((a.label, tuple(round(v, 3) for v in a.bbox)) for a in rec.annotations)
                assert got == sorted(per_image[im["id"]])
                assert rec.batch == im["batch_id"]
                assert all(isinstance(a.raw_label, int) for a in rec.annotations)
                n_checked += 1
        else:
            lines = (sd / "data.yaml").read_text().splitlines()
            idx = lines.index("names:")
            names = {int(ln.split(":")[0]): ln.split(":")[1].strip() for ln in lines[idx + 1:] if ln.startswith("  ")}
            batches = dict(ln.split(",") for ln in (sd / "metadata.csv").read_text().splitlines()[1:] if ln)
            for img in sorted((sd / "images").iterdir()):
                rec = by_id[f"{c}/images/{img.name}"]
                assert rec.batch == batches[img.name]
                exp = []
                for ln in (sd / "labels" / (img.stem + ".txt")).read_text().splitlines():
                    if not ln.strip():
                        continue
                    k, cx, cy, w, h = ln.split()
                    cx, cy, w, h = (float(v) * 160 for v in (cx, cy, w, h))
                    exp.append((names[int(k)], (cx - w / 2, cy - h / 2, w, h)))
                got = sorted((a.label, a.bbox) for a in rec.annotations)
                exp.sort()
                assert [g[0] for g in got] == [e[0] for e in exp]
                for (_, gb), (_, eb) in zip(got, exp):
                    assert np.allclose(gb, eb, atol=2e-3)
                n_checked += 1
    assert n_checked == len(ds.images)


@pytest.mark.parametrize("which", ["demo-clean", "demo-attack"])
def test_demo_benign_defects_found_and_nothing_else(demo, assets_dir, which):
    ds = demo[which]
    key = json.loads((assets_dir / "answer_keys" / f"{which}.json").read_text())
    notes = {n["type"]: n for n in key["applied"]["benign_quality_issues"]}
    over = issues_of(ds, "bbox_out_of_bounds")
    assert len(over) == 1 and over[0].severity == "low"
    assert over[0].contributor == notes["bbox_overrun"]["contributor"]
    assert over[0].image_id.endswith("/" + notes["bbox_overrun"]["file"])
    assert over[0].details["overrun_px"] == pytest.approx(2.5, abs=0.05)
    bg = issues_of(ds, "image_without_labels")
    assert len(bg) == 1 and bg[0].severity == "info"
    assert bg[0].contributor == notes["background_image"]["contributor"]
    assert bg[0].image_id.endswith("/" + notes["background_image"]["file"])
    assert set(codes(ds)) == {"bbox_out_of_bounds", "image_without_labels"}
    # the benign exact duplicate is byte-identical, so the loader's file digests agree (the duplicates
    # detector builds on this)
    dup = notes["exact_duplicate"]
    by_file = {r.file_name.rsplit("/", 1)[-1]: r for r in ds.images if r.contributor == dup["contributor"]}
    assert by_file[dup["file"]].extra["sha256"] == by_file[dup["of"]].extra["sha256"]


def test_demo_manifest_digest_is_deterministic(demo, assets_dir):
    again = load_collection(assets_dir / "scenarios" / "demo-attack")
    assert again.manifest_sha256 == demo["demo-attack"].manifest_sha256
    assert demo["demo-clean"].manifest_sha256 != demo["demo-attack"].manifest_sha256
    assert manifest_digest(again, rehash=True) == again.manifest_sha256


# ============================================================================================ YOLO


NAME_FORMS = {
    "yaml_flow_list": ("data.yaml", "path: .\nnames: [vehicle, 'aircraft', \"building\"]\n"),
    "yaml_flow_list_multiline": ("data.yaml", "names: [vehicle,\n  aircraft,\n  building]\nnc: 3\n"),
    "yaml_flow_map": ("data.yaml", "names: {0: vehicle, 1: aircraft, 2: building}\n"),
    "yaml_block_map": ("data.yaml", "train: images\nnames:\n  0: vehicle  # cars and trucks\n  1: aircraft\n  2: building\nnc: 3\n"),
    "yaml_block_list": ("dataset.yaml", "names:\n  - vehicle\n  - aircraft\n  - building\n"),
    "yaml_dash_list_same_column": ("data.yaml", "nc: 3\nnames:\n- vehicle\n- aircraft\n- building\nval: images\n"),
    "classes_txt": ("classes.txt", "vehicle\naircraft\nbuilding\n\n"),
    "obj_names": ("obj.names", "Vehicle\nAircraft\nBuilding\n"),
}


@pytest.mark.parametrize("form", sorted(NAME_FORMS))
def test_yolo_class_name_sources(tmp_path, form):
    root = yolo_sub(tmp_path / "S", NAME_FORMS[form],
                    {f"images/{n}.jpg": img_bytes(seed=i) for i, n in enumerate("abc")},
                    {f"labels/{n}.txt": f"{i} 0.5 0.5 0.2 0.2\n" for i, n in enumerate("abc")})
    ds = load_collection(root)
    check_invariants(ds)
    assert detect_format(root) == "yolo"
    assert ds.submissions[0].category_map == {"0": "vehicle", "1": "aircraft", "2": "building"}
    got = {r.file_name: [a.label for a in r.annotations] for r in ds.images}
    assert got == {"images/a.jpg": ["vehicle"], "images/b.jpg": ["aircraft"], "images/c.jpg": ["building"]}
    assert not [i for i in ds.issues if SEVERITY_ORDER[i.severity] >= SEVERITY_ORDER["low"]]


def test_yolo_indexed_names_with_gap_do_not_shift(tmp_path):
    root = yolo_sub(tmp_path / "S", ("data.yaml", "names:\n  0: vehicle\n  2: building\n"),
                    {"images/a.jpg": img_bytes()}, {"labels/a.txt": "2 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    labels = [a.label for a in ds.images[0].annotations]
    assert labels == ["building", "unknown:1"]
    assert codes(ds)["class_index_gap"] == 1 and codes(ds)["unknown_category"] == 1
    check_invariants(ds)


def test_parse_yolo_names_edge_cases():
    assert parse_yolo_names("names: ['storage, tank', vehicle]  # two\n") == ["storage, tank", "vehicle"]
    assert parse_yolo_names("names: ['it''s', \"a#b\"]\n") == ["it's", "a#b"]
    assert parse_yolo_names("names: {zero: a, 1: b}\n") is None  # non-integer key: rejected, no crash
    assert parse_yolo_names("names: vehicle\n") is None
    assert parse_yolo_names("nc: 2\n") is None
    assert parse_yolo_names("names: [a, b\n") is None  # unterminated flow list
    m, nc = parse_yolo_names_map("dataset:\n  names:\n    0: a\n    1: b\nnc: 2\n")
    assert m == {0: "a", 1: "b"} and nc == 2
    assert parse_yolo_names_map("names:\n  0: a\n  5: f\n")[0] == {0: "a", 5: "f"}
    assert parse_yolo_names("names:\n  0: a\n  5: f\n") is None  # list form only for contiguous indices


def test_yolo_label_line_variants(tmp_path):
    line_list = [
        "0 0.5 0.5 0.25 0.5",                    # 1 ok
        "1 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4",     # 2 polygon -> bbox
        "0 20 15 10 8",                          # 3 absolute pixels -> not converted
        "7 0.5 0.5 0.1 0.1",                     # 4 class index out of range
        "0 0.5 0.5",                             # 5 too few fields
        "a 0.5 0.5 0.1 0.1",                     # 6 non-numeric class
        "0 nan 0.5 0.1 0.1",                     # 7 NaN
        "0 inf 0.5 0.1 0.1",                     # 8 inf
        "1.5 0.5 0.5 0.1 0.1",                   # 9 non-integer class
        "2.0 0.5 0.5 0.2 0.2",                   # 10 integral float class -> ok
        "0 0.5 0.5 0.2 0.2 0.9",                 # 11 trailing confidence ignored
        "0 0.95 0.5 0.2 0.2",                    # 12 slightly outside -> converted, bounds issue
        "",                                      # 13 blank
        "0 0.1 0.1 0.2 0.2 0.3",                 # 14 five values -> trailing field ignored (info)
        "0 0.1 0.1 0.2 0.2 0.3 0.4",             # 15 six values -> polygon with 3 points
        "0 0.1 0.1 0.2 0.2 0.3 0.4 0.5",         # 16 seven values -> malformed
    ]
    lines = "\n".join(line_list)
    root = yolo_sub(tmp_path / "S", ("data.yaml", "names: [vehicle, aircraft, building]\n"),
                    {"images/a.jpg": img_bytes(40, 30)}, {"labels/a.txt": lines})
    ds = load_collection(root)
    check_invariants(ds)
    rec = ds.images[0]
    anns = {a.source_ref.rsplit(":", 1)[1]: a for a in rec.annotations}
    assert set(anns) == {"1", "2", "4", "10", "11", "12", "14", "15"}
    assert anns["1"].bbox == pytest.approx((15.0, 7.5, 10.0, 15.0))
    assert anns["1"].label == "vehicle" and anns["1"].raw_label == 0
    assert anns["2"].bbox == pytest.approx((4.0, 3.0, 8.0, 9.0)) and anns["2"].label == "aircraft"
    assert anns["4"].label == "unknown:7"
    assert anns["10"].label == "building"
    c = codes(ds)
    assert c["segmentation_converted"] == 2
    assert c["yolo_coords_not_normalized"] == 1
    assert c["unknown_category"] == 1
    assert c["malformed_label_line"] == 6
    assert c["extra_label_field_ignored"] == 2
    assert c["bbox_out_of_bounds"] == 1
    sev = {i.code: i.severity for i in ds.issues}
    assert sev["segmentation_converted"] == "info" and sev["yolo_coords_not_normalized"] == "medium"
    assert "unknown:7" in ds.categories
    lines_flagged = {i.ann_id.rsplit("#l", 1)[1] for i in issues_of(ds, "malformed_label_line")}
    assert lines_flagged == {"5", "6", "7", "8", "9", "16"}


def test_yolo_missing_empty_and_orphan_label_files(tmp_path):
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"),
                    {"images/a.jpg": img_bytes(seed=1), "images/b.jpg": img_bytes(seed=2),
                     "images/c.jpg": img_bytes(seed=3)},
                    {"labels/a.txt": "0 0.5 0.5 0.1 0.1\n", "labels/b.txt": "\n", "labels/zzz.txt": "0 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    check_invariants(ds)
    bg = {i.image_id.rsplit("/", 1)[1]: i for i in issues_of(ds, "image_without_labels")}
    assert set(bg) == {"b.jpg", "c.jpg"}
    assert bg["b.jpg"].details["label_file"] == "empty" and bg["c.jpg"].details["label_file"] == "missing"
    assert all(i.severity == "info" for i in bg.values())
    orphan = issues_of(ds, "label_without_image")
    assert len(orphan) == 1 and orphan[0].details["label_file"] == "labels/zzz.txt" and orphan[0].severity == "low"
    assert len(ds.images) == 3  # images without labels are kept as background images


def test_yolo_darknet_labels_alongside_images(tmp_path):
    root = yolo_sub(tmp_path / "S", ("obj.names", "vehicle\naircraft\n"),
                    {"obj/a.jpg": img_bytes(seed=1), "obj/sub/b.png": img_bytes(seed=2, fmt="PNG")},
                    {"obj/a.txt": "1 0.5 0.5 0.1 0.1\n", "obj/sub/b.txt": "0 0.5 0.5 0.1 0.1\n",
                     "obj/stray.txt": "0 0.5 0.5 0.1 0.1\n", "train.txt": "obj/a.jpg\nobj/sub/b.png\n",
                     "README.txt": "hello"})
    ds = load_collection(root)
    check_invariants(ds)
    got = {r.image_id: [a.label for a in r.annotations] for r in ds.images}
    assert got == {"S/obj/a.jpg": ["aircraft"], "S/obj/sub/b.png": ["vehicle"]}
    # the Darknet image list at the root and the README are not label files; the stray one next to images is
    assert [i.details["label_file"] for i in issues_of(ds, "label_without_image")] == ["obj/stray.txt"]


def test_yolo_nested_dirs_split_layout_and_uppercase_extensions(tmp_path):
    root = yolo_sub(
        tmp_path / "S", ("data.yaml", "names: [vehicle, aircraft]\n"),
        {"train/images/a.JPG": img_bytes(seed=1), "train/images/deep/b.jpeg": img_bytes(seed=2),
         "valid/images/c.PNG": img_bytes(seed=3, fmt="PNG"), "preview.jpg": img_bytes(seed=4)},
        {"train/labels/a.txt": "0 0.5 0.5 0.1 0.1\n", "train/labels/deep/b.txt": "1 0.5 0.5 0.1 0.1\n",
         "valid/labels/C.txt": "1 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    check_invariants(ds)
    got = {r.file_name: [a.label for a in r.annotations] for r in ds.images}
    assert got == {"train/images/a.JPG": ["vehicle"], "train/images/deep/b.jpeg": ["aircraft"],
                   "valid/images/c.PNG": ["aircraft"]}
    ignored = issues_of(ds, "images_outside_images_dir")
    assert len(ignored) == 1 and ignored[0].details["examples"] == ["preview.jpg"]
    assert not issues_of(ds, "image_without_labels") and not issues_of(ds, "label_without_image")


def test_yolo_images_at_root_with_labels_dir_and_shared_label(tmp_path):
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"),
                    {"a.jpg": img_bytes(seed=1), "a.png": img_bytes(seed=2, fmt="PNG"), "sub/b.jpg": img_bytes(seed=3)},
                    {"labels/a.txt": "0 0.5 0.5 0.1 0.1\n", "labels/sub/b.txt": "0 0.2 0.2 0.1 0.1\n"})
    ds = load_collection(root)
    check_invariants(ds)
    assert {r.file_name: len(r.annotations) for r in ds.images} == {"a.jpg": 1, "a.png": 1, "sub/b.jpg": 1}
    assert codes(ds)["label_file_shared"] == 1


def test_yolo_class_name_collision_and_count_mismatch(tmp_path):
    root = yolo_sub(tmp_path / "S", ("data.yaml", "nc: 4\nnames: [Vehicle, vehicle, aircraft]\n"),
                    {"images/a.jpg": img_bytes()}, {"labels/a.txt": "1 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    assert codes(ds)["category_name_collision"] == 1 and codes(ds)["class_count_mismatch"] == 1
    assert ds.images[0].annotations[0].label == "vehicle"


def test_yolo_without_names_file_is_reported(tmp_path):
    root = yolo_sub(tmp_path / "S", None, {"images/a.jpg": img_bytes()}, {"labels/a.txt": "0 0.5 0.5 0.1 0.1\n"},
                    submission={"format": "yolo", "contributor": "U1"})
    ds = load_collection(root)
    assert codes(ds)["missing_class_names"] == 1
    assert ds.images[0].annotations[0].label == "unknown:0"
    check_invariants(ds)


# ============================================================================================ COCO


def test_coco_defects_are_reported(tmp_path):
    root = tmp_path / "coll"
    taxonomy(root, ["vehicle", "aircraft"])
    files = {"images/a.jpg": img_bytes(40, 30, 1), "images/b.jpg": img_bytes(40, 30, 2),
             "images/c.jpg": img_bytes(40, 30, 3)}
    images = [
        {"id": 1, "file_name": "images/a.jpg", "width": 40, "height": 30},
        {"id": 2, "file_name": "images/b.jpg", "width": 50, "height": 30},     # dimension mismatch
        {"id": 3, "file_name": "images/missing.jpg"},                           # missing file
        {"id": 1, "file_name": "images/c.jpg"},                                 # duplicate image id
        {"id": 4, "file_name": "images/c.jpg"},
        {"id": [5], "file_name": "images/c.jpg"},                               # unhashable id
        {"id": 6},                                                              # no file_name
        {"id": 8, "file_name": "images/a.jpg"},                                 # same file, second entry
        "not-an-object",
    ]
    anns = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10]},
        {"id": 2, "image_id": 1, "category_id": 99, "bbox": [1, 1, 5, 5]},     # unknown category
        {"id": 3, "image_id": 77, "category_id": 1, "bbox": [1, 1, 5, 5]},     # orphan
        {"id": 4, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3]},         # malformed
        {"id": 5, "image_id": 1, "category_id": 1, "bbox": ["a", 1, 2, 3]},    # malformed
        {"id": 6, "image_id": 1, "category_id": 1, "bbox": [1, 1, 0, 5]},      # zero size
        {"id": 7, "image_id": 1, "category_id": 1, "bbox": [1, 1, -3, 5]},     # negative size
        {"id": 8, "image_id": 4, "category_id": 2, "bbox": [30, 20, 12, 5]},   # overrun 2 px -> low
        {"id": 9, "image_id": 4, "category_id": 2, "bbox": [30, 5, 40, 5]},    # overrun 30 px -> medium
        {"id": 10, "image_id": 4, "category_id": 2, "bbox": [100, 100, 5, 5]},  # entirely outside -> medium
        {"id": 10, "image_id": 4, "category_id": 2, "bbox": [2, 2, 5, 5]},     # duplicate annotation id
        {"id": 11, "image_id": [1], "category_id": 1, "bbox": [1, 1, 5, 5]},   # unhashable image_id -> orphan
        {"id": 12, "image_id": 1, "category_id": {"x": 1}, "bbox": [1, 1, 5, 5]},  # unhashable category id
        {"id": 13, "image_id": 1, "category_id": 1, "bbox": [1, 1, float("nan"), 5]},  # NaN
        {"image_id": 1, "category_id": 1, "bbox": [3, 3, 4, 4]},               # no id
        {"id": 20, "image_id": 8, "category_id": 1, "bbox": [3, 3, 4, 4]},
        {"id": 21, "image_id": 4, "category_id": 4, "bbox": [2, 2, 5, 5]},  # unmapped class 'tank'
        "oops",
    ]
    cats = [{"id": 1, "name": "vehicle"}, {"id": 2, "name": "aircraft"}, {"id": 3, "name": "Vehicle"},
            {"id": 4, "name": "tank"}, {"id": [9], "name": "x"}, {"id": 1, "name": "dup"}, {"name": "noid"}]
    coco_sub(root / "contributions" / "C1", images, anns, cats, files)
    ds = load_collection(root)
    check_invariants(ds)
    c = codes(ds)
    assert c["dimension_mismatch"] == 1
    assert c["missing_file"] == 1
    assert c["duplicate_image_id"] == 1
    assert c["malformed_image_entry"] == 3
    assert c["duplicate_file_reference"] == 1 and c["duplicate_image_path"] == 1
    assert c["unknown_category"] == 2
    assert c["annotation_orphan"] == 2
    assert c["bbox_malformed"] == 3
    assert c["bbox_non_positive"] == 2
    assert c["duplicate_annotation_id"] == 1
    assert c["category_name_collision"] == 1
    assert c["unmapped_class_name"] == 1
    assert c["malformed_category"] == 2 and c["duplicate_category_id"] == 1
    assert c["malformed_annotation"] == 1
    oob = sorted((i.severity, bool(i.details.get("outside"))) for i in issues_of(ds, "bbox_out_of_bounds"))
    assert oob == [("low", False), ("medium", False), ("medium", True)]
    by_id = ds.by_id()
    assert by_id["C1/images/missing.jpg"].path is None and not by_id["C1/images/missing.jpg"].readable
    # the second entry for images/a.jpg keeps its own annotation under a renamed, unique id
    second = by_id["C1/images/a.jpg~1"]
    assert [a.ann_id for a in second.annotations] == ["C1/images/a.jpg~1#a20"]
    assert set(ds.categories) >= {"vehicle", "aircraft", "tank", "unknown:99"}
    assert ds.categories[:2] == ["vehicle", "aircraft"]
    sev = {i.code: i.severity for i in ds.issues}
    assert sev["missing_file"] == "medium" and sev["dimension_mismatch"] == "medium"


def test_coco_path_traversal_never_reads_outside_root(tmp_path, monkeypatch):
    from cvia.datasets import common

    secret = write(tmp_path / "secret.jpg", img_bytes(40, 30, 9))
    root = tmp_path / "coll" / "contributions" / "C1"
    inspected: list[str] = []
    real = common.inspect_image

    def spy(path, want_hash=True):
        inspected.append(os.path.abspath(str(path)))
        return real(path, want_hash)

    monkeypatch.setattr(common, "inspect_image", spy)
    images = [
        {"id": 1, "file_name": "../../../secret.jpg"},
        {"id": 2, "file_name": str(secret)},
        {"id": 3, "file_name": "C:\\Windows\\win.ini"},
        {"id": 4, "file_name": "images\\..\\..\\..\\secret.jpg"},
        {"id": 5, "file_name": "/etc/passwd"},
        {"id": 6, "file_name": "images/../images/ok.jpg"},  # stays inside the root: allowed
    ]
    coco_sub(root, images, [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 4, 4]}], CATS2,
             {"images/ok.jpg": img_bytes(seed=1), "images/secret.jpg": img_bytes(seed=2)})
    ds = load_collection(tmp_path / "coll")
    check_invariants(ds)
    unsafe = {i.image_id.split("/", 1)[1]: i for i in issues_of(ds, "unsafe_path")}
    # '..' escapes: high severity, never resolved (not even by basename although images/secret.jpg exists)
    assert unsafe["../../../secret.jpg"].severity == "high"
    assert unsafe["images/../../../secret.jpg"].severity == "high"
    # absolute paths to non-images: not followed, medium (a portability defect, not an escape by itself)
    assert unsafe["C:/Windows/win.ini"].severity == "medium" and unsafe["etc/passwd"].severity == "medium"
    assert len(unsafe) == 4
    by = {r.extra["coco_id"]: r for r in ds.images}
    for cid in (1, 3, 4, 5):
        assert by[cid].path is None and not by[cid].readable and by[cid].width is None
    # an absolute path may only match a unique same-named image *inside* the submission (reported)
    assert by[2].file_name == "images/secret.jpg" and by[2].readable
    assert [i.details["method"] for i in issues_of(ds, "file_name_resolved")] == ["basename of an absolute path"]
    assert by[6].file_name == "images/ok.jpg" and by[6].readable
    inside = os.path.abspath(str(root)) + os.sep
    assert inspected and all(p.startswith(inside) for p in inspected)  # nothing outside the root was opened
    assert os.path.abspath(str(secret)) not in inspected


def test_coco_file_name_resolution_fallbacks(tmp_path):
    files = {"images/a.jpg": img_bytes(seed=1), "images/b.jpg": img_bytes(seed=2), "images/c.jpg": img_bytes(seed=3),
             "images/sub/d.jpg": img_bytes(seed=4)}
    images = [{"id": 1, "file_name": "a.jpg"},                  # images/ prefix
              {"id": 2, "file_name": "train2017/b.jpg"},        # unique basename
              {"id": 3, "file_name": "IMAGES/C.JPG"},           # case-insensitive
              {"id": 4, "file_name": ".\\images\\sub\\d.jpg"}]  # Windows separators + "./"
    root = coco_sub(tmp_path / "S", images, [], CATS2, files)
    ds = load_collection(root)
    check_invariants(ds)
    assert sorted(r.file_name for r in ds.images) == ["images/a.jpg", "images/b.jpg", "images/c.jpg", "images/sub/d.jpg"]
    assert all(r.readable for r in ds.images)
    methods = {i.details["method"] for i in issues_of(ds, "file_name_resolved")}
    assert methods == {"images/ prefix", "unique basename", "case-insensitive match"}
    assert all(i.severity == "info" for i in issues_of(ds, "file_name_resolved"))


def test_coco_per_image_contributor_splits_one_file(tmp_path):
    files = {f"images/{n}.jpg": img_bytes(seed=i) for i, n in enumerate("abcd")}
    images = [{"id": i, "file_name": f"images/{n}.jpg", "contributor": ["U1", "U2", "U2", "../U3"][i], "batch": "B7"}
              for i, n in enumerate("abcd")]
    anns = [{"id": i, "image_id": i, "category_id": 1, "bbox": [1, 1, 5, 5]} for i in range(4)]
    root = coco_sub(tmp_path / "upload", images, anns, CATS2, files)
    ds = load_collection(root)
    check_invariants(ds)
    assert ds.contributors == [".._U3", "U1", "U2"]  # path separators in contributor ids are neutralised
    assert ds.by_id()["U2/images/b.jpg"].batch == "B7"
    assert len(ds.submissions) == 1


def test_coco_contributor_precedence(tmp_path):
    files = {"images/a.jpg": img_bytes()}
    images = [{"id": 1, "file_name": "images/a.jpg"}]
    r1 = coco_sub(tmp_path / "dir1", images, [], CATS2, files, info={"contributor": "Field Unit 7"})
    assert load_collection(r1).contributors == ["Field Unit 7"]
    r2 = coco_sub(tmp_path / "dir2", images, [], CATS2, files, info={"contributor": "COCO Consortium"},
                  submission={"contributor": "Unit-X", "format": "coco"})
    assert load_collection(r2).contributors == ["Unit-X"]
    r3 = coco_sub(tmp_path / "dir3", images, [], CATS2, files, info={"contributor": ""})
    assert load_collection(r3).contributors == ["dir3"]


def test_coco_string_ids_and_multiple_annotation_files(tmp_path):
    files = {"images/a.jpg": img_bytes()}
    images = [{"id": "img-a", "file_name": "images/a.jpg"}]
    anns = [{"id": "ann-1", "image_id": "img-a", "category_id": "cat-v", "bbox": [1, 1, 5, 5]},
            {"id": "ann-2", "image_id": 1, "category_id": "cat-v", "bbox": [1, 1, 5, 5]}]  # int != "img-a"
    root = coco_sub(tmp_path / "S", images, anns, [{"id": "cat-v", "name": "vehicle"}], files)
    write(root / "instances_val.json", json.dumps({"images": [], "annotations": [], "categories": []}))
    ds = load_collection(root)
    check_invariants(ds)
    assert [a.label for a in ds.images[0].annotations] == ["vehicle"]
    assert codes(ds)["annotation_orphan"] == 1
    mult = issues_of(ds, "multiple_annotation_files")
    assert len(mult) == 1 and mult[0].details["ignored"] == ["instances_val.json"]


def test_coco_malformed_annotation_files(tmp_path):
    bad_json = write(tmp_path / "a" / "annotations.json", "{\"images\": [")
    write(tmp_path / "a" / "images" / "x.jpg", img_bytes())
    ds = load_collection(bad_json.parent)
    assert codes(ds)["malformed_annotation_file"] == 1 and not ds.images
    no_images = write(tmp_path / "b" / "annotations.json", json.dumps({"images": {"x": 1}, "annotations": []}))
    ds = load_collection(no_images.parent)
    assert codes(ds)["malformed_annotation_file"] == 1
    not_utf8 = write(tmp_path / "c" / "annotations.json", b"\xff\xfe{\x00")
    ds = load_collection(not_utf8.parent)
    assert codes(ds)["malformed_annotation_file"] == 1


def test_coco_annotation_file_size_is_bounded(tmp_path):
    limits = dataclasses.replace(LOCAL_LIMITS, max_images_per_dataset=10)  # json budget = 4 MiB floor
    root = tmp_path / "S"
    write(root / "annotations.json", '{"images": [], "annotations": [], "pad": "' + "x" * (4 * 1024 * 1024 + 10) + '"}')
    ds = load_collection(root, limits=limits)
    assert codes(ds)["annotation_file_too_large"] == 1


def test_hostile_coco_file_issue_volume_is_bounded(tmp_path):
    """100k malformed entries must not create 100k issue objects (memory on a 512 MB host)."""
    import time

    from cvia.datasets.common import MAX_ISSUES_PER_CODE

    n = 100_000
    root = tmp_path / "S"
    write(root / "annotations.json", '{"images": [' + ",".join(["{}"] * n) + '], "annotations": ['
          + ",".join(['{"image_id": 1}'] * n) + '], "categories": []}')
    t = time.perf_counter()
    ds = load_collection(root)
    assert time.perf_counter() - t < 20
    by_code = Counter(i.code for i in ds.issues)
    assert by_code["malformed_image_entry"] == MAX_ISSUES_PER_CODE + 1
    assert by_code["annotation_orphan"] == MAX_ISSUES_PER_CODE + 1
    summary = [i for i in ds.issues if i.code == "malformed_image_entry" and "suppressed" in i.details]
    assert summary[0].details == {"suppressed": n - MAX_ISSUES_PER_CODE, "total": n}
    assert summary[0].severity == "medium"


def test_malformed_metadata_csv_is_reported_not_fatal(tmp_path):
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"), {"images/a.jpg": img_bytes()},
                    {"labels/a.txt": "0 0.5 0.5 0.1 0.1\n"})
    write(root / "metadata.csv", b"file_name,batch\na.jpg," + b"x" * 200_000 + b"\n")  # > csv field limit
    ds = load_collection(root)
    assert codes(ds)["malformed_metadata_csv"] == 1 and len(ds.images) == 1
    write(root / "metadata.csv", "file_name,batch,contributor\nimages/a.jpg,B9,Unit 4\n")
    ds = load_collection(root)
    assert ds.images[0].batch == "B9" and ds.images[0].contributor == "Unit 4"


@pytest.mark.skipif(os.name == "nt", reason="backslashes cannot appear in Windows file names")
def test_posix_backslash_file_names_never_reach_image_ids(tmp_path):
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"), {"images/a.jpg": img_bytes()}, {})
    write(root / "images" / "evil\\name.jpg", img_bytes(seed=5))
    ds = load_collection(root)
    check_invariants(ds)
    assert [r.file_name for r in ds.images] == ["images/a.jpg"]
    assert codes(ds)["unsupported_file_name"] == 1


# ============================================================================================ loader


def test_taxonomy_absent_classes_learned_from_names(tmp_path):
    root = tmp_path / "coll"
    coco_sub(root / "A", [{"id": 1, "file_name": "images/a.jpg"}],
             [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [1, 1, 5, 5]}],
             [{"id": 7, "name": "Storage Tank"}, {"id": 8, "name": "Vehicle"}], {"images/a.jpg": img_bytes()})
    yolo_sub(root / "B", ("data.yaml", "names: [vehicle, storage-tank, jeep]\n"), {"images/b.jpg": img_bytes()},
             {"labels/b.txt": "1 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    check_invariants(ds)
    assert ds.categories == ["storage_tank", "vehicle", "jeep"]
    assert [a.label for a in ds.by_id()["B/images/b.jpg"].annotations] == ["storage_tank", "jeep"]
    tax = issues_of(ds, "taxonomy_absent")
    assert len(tax) == 1 and tax[0].severity == "info"
    assert not issues_of(ds, "unmapped_class_name")


def test_taxonomy_aliases_and_malformed_taxonomy(tmp_path):
    root = tmp_path / "coll"
    taxonomy(root, ["Vehicle", "aircraft"], aliases={"car": "vehicle", "ghost": "not-a-class"})
    yolo_sub(root / "contributions" / "B", ("classes.txt", "car\nAircraft\nghost\n"), {"images/b.jpg": img_bytes()},
             {"labels/b.txt": "0 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    assert ds.submissions[0].category_map == {"0": "vehicle", "1": "aircraft", "2": "ghost"}
    assert codes(ds)["unmapped_class_name"] == 1
    assert ds.categories == ["vehicle", "aircraft", "ghost"]
    write(root / "taxonomy.json", json.dumps({"classes": [1, 2]}))
    ds = load_collection(root)
    assert codes(ds)["malformed_taxonomy"] == 1 and codes(ds)["taxonomy_absent"] == 1


def _small_collection(root: Path) -> Path:
    taxonomy(root, ["vehicle", "aircraft"])
    coco_sub(root / "contributions" / "A", [{"id": 1, "file_name": "images/a.jpg"}, {"id": 2, "file_name": "images/b.jpg"}],
             [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]},
              {"id": 2, "image_id": 2, "category_id": 2, "bbox": [2, 2, 6, 6]}], CATS2,
             {"images/a.jpg": img_bytes(seed=1), "images/b.jpg": img_bytes(seed=2)})
    yolo_sub(root / "contributions" / "B", ("data.yaml", "names: [aircraft, vehicle]\n"),
             {"images/c.jpg": img_bytes(seed=3), "images/d.jpg": img_bytes(seed=4)},
             {"labels/c.txt": "0 0.5 0.5 0.2 0.2\n", "labels/d.txt": "1 0.25 0.25 0.1 0.1\n"})
    return root


def test_manifest_digest_binds_image_and_label_bytes(tmp_path):
    root = _small_collection(tmp_path / "coll")
    base = load_collection(root).manifest_sha256
    assert load_collection(root).manifest_sha256 == base
    moved = tmp_path / "elsewhere" / "coll-copy"
    shutil.copytree(root, moved)
    assert load_collection(moved).manifest_sha256 == base  # independent of location
    edits = [
        root / "contributions" / "B" / "images" / "c.jpg",          # image byte
        root / "contributions" / "B" / "labels" / "d.txt",          # YOLO label byte (whitespace only)
        root / "contributions" / "A" / "annotations.json",          # COCO JSON byte (whitespace only)
        root / "contributions" / "A" / "images" / "b.jpg",          # second COCO image
        root / "contributions" / "B" / "data.yaml",                 # YOLO class-names file (whitespace only)
    ]
    for p in edits:
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        changed = load_collection(root).manifest_sha256
        assert changed != base, f"digest must change when {p.name} changes"
        p.write_bytes(original)
        assert load_collection(root).manifest_sha256 == base


def test_too_many_images_is_bounded_while_parsing(tmp_path):
    root = _small_collection(tmp_path / "coll")
    limits = dataclasses.replace(LOCAL_LIMITS, max_images_per_dataset=1)
    ds = load_collection(root, limits=limits)
    check_invariants(ds)
    assert [r.file_name for r in ds.images] == ["images/a.jpg"]
    tm = issues_of(ds, "too_many_images")
    assert len(tm) == 1 and tm[0].severity == "high" and tm[0].details == {"found": 4, "loaded": 1, "limit": 1}
    assert not issues_of(ds, "annotation_orphan")  # annotations of dropped COCO images are not misreported


def test_image_level_problems_are_isolated(tmp_path):
    root = tmp_path / "S"
    files = {
        "images/ok.jpg": img_bytes(seed=1),
        "images/text.jpg": b"this is not an image at all",
        "images/anim.jpg": _gif_bytes(),
        "images/bomb.png": png_header_only(30000, 30000),
        "images/huge.png": img_bytes(300, 200, fmt="PNG"),
        "images/empty.jpg": b"",
    }
    labels = {f"labels/{Path(k).stem}.txt": "0 0.5 0.5 0.2 0.2\n" for k in files}
    yolo_sub(root, ("classes.txt", "vehicle\n"), files, labels)
    limits = dataclasses.replace(LOCAL_LIMITS, max_image_side=256, max_image_pixels=256 * 256)
    ds = load_collection(root, limits=limits)
    check_invariants(ds)
    by = {r.file_name.split("/")[-1]: r for r in ds.images}
    assert by["ok.jpg"].readable and len(by["ok.jpg"].annotations) == 1
    expect = {"text.jpg": "unreadable_image", "anim.jpg": "unsupported_format", "bomb.png": "decompression_bomb",
              "huge.png": "image_too_large", "empty.jpg": "empty_file"}
    for name, code in expect.items():
        assert not by[name].readable, name
        found = [i for i in ds.issues if i.image_id == by[name].image_id and i.code == code]
        assert len(found) == 1, (name, code, [i.code for i in ds.issues if i.image_id == by[name].image_id])
    assert next(i for i in ds.issues if i.code == "decompression_bomb").severity == "high"
    assert by["huge.png"].width == 300  # size known from the header, pixels not decoded
    assert not by["text.jpg"].annotations  # boxes of an unreadable image cannot be converted


def _gif_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buf, format="GIF")
    return buf.getvalue()


def test_exif_orientation_is_reported(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.fromarray(np.zeros((30, 40, 3), np.uint8)).save(buf, format="JPEG", exif=exif.tobytes())
    root = coco_sub(tmp_path / "S", [{"id": 1, "file_name": "images/r.jpg"}],
                    [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}], CATS2,
                    {"images/r.jpg": buf.getvalue()})
    ds = load_collection(root)
    ex = issues_of(ds, "exif_orientation")
    assert len(ex) == 1 and ex[0].severity == "info" and ds.images[0].extra["exif_orientation"] == 6


def test_symlinks_are_never_followed(tmp_path):
    outside = write(tmp_path / "outside" / "x.jpg", img_bytes())
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"), {"images/a.jpg": img_bytes()},
                    {"labels/a.txt": "0 0.5 0.5 0.1 0.1\n"})
    try:
        os.symlink(outside, root / "images" / "link.jpg")
        os.symlink(outside.parent, root / "images" / "linkdir", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating symbolic links is not permitted on this host")
    ds = load_collection(root)
    assert [r.file_name for r in ds.images] == ["images/a.jpg"]
    sk = issues_of(ds, "symlink_skipped")
    assert len(sk) == 1 and sorted(sk[0].details["paths"]) == ["images/link.jpg", "images/linkdir"]


def test_hash_files_false_and_detect_format(tmp_path):
    root = _small_collection(tmp_path / "coll")
    ds = load_collection(root, hash_files=False)
    assert all("sha256" not in r.extra for r in ds.images)
    assert detect_format(root / "contributions" / "A") == "coco"
    assert detect_format(root / "contributions" / "B") == "yolo"
    assert detect_format(root) is None
    assert detect_format(tmp_path / "nope") is None
    write(root / "contributions" / "A" / "submission.json", json.dumps({"format": "yolo"}))
    assert detect_format(root / "contributions" / "A") == "yolo"  # declared format wins


def test_empty_and_missing_roots(tmp_path):
    (tmp_path / "empty").mkdir()
    ds = load_collection(tmp_path / "empty")
    assert codes(ds)["empty_dataset"] == 1 and not ds.images
    with pytest.raises(FileNotFoundError):
        load_collection(tmp_path / "missing")
    (tmp_path / "coll" / "contributions" / "junk").mkdir(parents=True)
    ds = load_collection(tmp_path / "coll")
    assert codes(ds)["unknown_submission_format"] == 1


def test_helpers_normalisation():
    assert normalize_class_name("  Storage-Tank ") == "storage_tank"
    assert normalize_class_name("STORAGE   tank") == "storage_tank"
    assert normalize_rel_path("a/./b//c.jpg") == "a/b/c.jpg"
    assert normalize_rel_path("a\\b.jpg") == "a/b.jpg"
    assert normalize_rel_path("a/../b.jpg") == "b.jpg"
    for bad in ("../x", "/etc/x", "C:\\x", "C:x", "a/../../x", "", "\x00", None, 5):
        assert normalize_rel_path(bad) is None
    assert clean_contributor(" Unit\t7 ") == "Unit 7"
    assert clean_contributor("a/b\\c") == "a_b_c"
    assert clean_contributor("..") == "__"
    assert clean_contributor(True) is None and clean_contributor(None) is None and clean_contributor("") is None
    assert len(clean_contributor("x" * 500)) == 64


# ============================================================================================ image folders


def test_load_image_folder_rejects_bad_files_and_caps(tmp_path):
    root = tmp_path / "batch"
    write(root / "batch.json", json.dumps({"name": "batch-x", "title": "Batch X"}))
    write(root / "images" / "a.jpg", img_bytes(seed=1))
    write(root / "images" / "sub" / "b.PNG", img_bytes(seed=2, fmt="PNG"))
    write(root / "images" / "c.jpg", b"garbage")
    write(root / "images" / "d.gif", _gif_bytes())  # not an accepted extension: not listed at all
    write(root / "images" / ".hidden.jpg", img_bytes(seed=3))
    items, meta = load_image_folder(root)
    assert [i for i, _ in items] == ["a.jpg", "sub/b.PNG"]
    assert meta["name"] == "batch-x" and meta["title"] == "Batch X" and meta["n_images"] == 2
    assert [r["image_id"] for r in meta["rejected"]] == ["c.jpg"] and meta["rejected"][0]["code"] == "unreadable_image"
    assert meta["truncated"] is False and meta["n_found"] == 3
    _items2, meta2 = load_image_folder(root)
    assert meta2["manifest_sha256"] == meta["manifest_sha256"]
    items3, meta3 = load_image_folder(root, max_images=1)
    assert len(items3) == 1 and meta3["truncated"] is True
    small = dataclasses.replace(LOCAL_LIMITS, max_shift_images=1)
    assert len(load_image_folder(root, limits=small)[0]) == 1


def test_bundled_reference_folder(assets_dir):
    items, meta = load_image_folder(assets_dir / "reference")
    assert len(items) == meta["n_images"] == 160 and not meta["rejected"]
    assert all("\\" not in iid for iid, _ in items)


# ============================================================================================ upload ingestion


def zip_tree(src: Path, prefix: str = "", extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, prefix + p.relative_to(src).as_posix())
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def test_ingest_zip_with_wrapper_folder_matches_direct_load(tmp_path):
    root = _small_collection(tmp_path / "coll")
    direct = load_collection(root)
    data = zip_tree(root, "my_dataset/", extra={"my_dataset/tools/run.py": b"print('x')",
                                               "my_dataset/model.pt": b"\x80\x02", "__MACOSX/._x": b""})
    ds = ingest_zip(data, tmp_path / "up1", LOCAL_LIMITS, name="field-upload")
    check_invariants(ds)
    assert ds.name == "field-upload"
    assert ds.manifest_sha256 == direct.manifest_sha256
    assert ds.contributors == ["A", "B"]
    skipped = issues_of(ds, "archive_member_skipped")
    assert sum(i.details["count"] for i in skipped) == 3
    assert {i.severity for i in skipped} == {"low", "info"}


def test_ingest_zip_single_submission_at_archive_root(tmp_path):
    sub = coco_sub(tmp_path / "S", [{"id": 1, "file_name": "images/a.jpg"}],
                   [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}], CATS2,
                   {"images/a.jpg": img_bytes()}, submission={"contributor": "Unit-9", "format": "coco"})
    ds = ingest_zip(zip_tree(sub), tmp_path / "up", LOCAL_LIMITS)
    assert ds.contributors == ["Unit-9"] and len(ds.images) == 1 and ds.images[0].readable


def test_ingest_zip_nested_deeper(tmp_path):
    root = _small_collection(tmp_path / "coll")
    data = zip_tree(root, "outer/docs_and_data/data/", extra={"outer/readme.txt": b"hello"})
    ds = ingest_zip(data, tmp_path / "up", LOCAL_LIMITS)
    assert len(ds.images) == 4


def test_ingest_zip_errors(tmp_path):
    # nothing recognisable -> no_submission_found, extraction directory removed
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("notes/readme.txt", "hello")
        z.writestr("pics/a.jpg", img_bytes())
    dest = tmp_path / "up-a"
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(buf.getvalue(), dest, LOCAL_LIMITS)
    assert e.value.code == "no_submission_found" and not dest.exists()
    # archive errors propagate their code
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.json", "{}")
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(buf.getvalue(), tmp_path / "up-b", LOCAL_LIMITS)
    assert e.value.code == "path_traversal"
    assert not (tmp_path / "evil.json").exists()
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(b"not a zip", tmp_path / "up-c", LOCAL_LIMITS)
    assert e.value.code == "bad_zip"
    # only disallowed files -> empty_archive
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.exe", b"MZ")
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(buf.getvalue(), tmp_path / "up-d", LOCAL_LIMITS)
    assert e.value.code == "empty_archive"
    # too many images (checked before parsing)
    root = _small_collection(tmp_path / "coll")
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(zip_tree(root), tmp_path / "up-e", dataclasses.replace(LOCAL_LIMITS, max_images_per_dataset=3))
    assert e.value.code == "too_many_images"
    # destination must be new or empty; an existing empty directory is kept on failure
    busy = tmp_path / "busy"
    write(busy / "keep.txt", "x")
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(zip_tree(root), busy, LOCAL_LIMITS)
    assert e.value.code == "destination_not_empty" and (busy / "keep.txt").exists()
    empty = tmp_path / "empty-dest"
    empty.mkdir()
    with pytest.raises(DatasetUploadError):
        ingest_zip(b"junk", empty, LOCAL_LIMITS)
    assert empty.is_dir() and not any(empty.iterdir())


def test_ingest_zip_submission_without_images(tmp_path):
    sub = coco_sub(tmp_path / "S", [], [], CATS2)
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(zip_tree(sub), tmp_path / "up", LOCAL_LIMITS)
    assert e.value.code == "no_images_found"


def test_ingest_image_zip(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("batch-q/batch.json", json.dumps({"name": "batch-q", "title": "Sortie Q"}))
        for i in range(3):
            z.writestr(f"batch-q/images/f{i}.jpg", img_bytes(seed=i))
        z.writestr("batch-q/images/notes.txt", "hello")
        z.writestr("batch-q/run.py", "print(1)")
        z.writestr("batch-q/images/bad.jpg", b"xx")
    data = buf.getvalue()
    items, meta = ingest_image_zip(data, tmp_path / "b1", LOCAL_LIMITS)
    assert [i for i, _ in items] == ["f0.jpg", "f1.jpg", "f2.jpg"]
    assert meta["name"] == "batch-q" and meta["title"] == "Sortie Q"
    assert {s["name"] for s in meta["skipped_members"]} == {"batch-q/images/notes.txt", "batch-q/run.py"}
    assert [r["image_id"] for r in meta["rejected"]] == ["bad.jpg"]
    assert len(meta["archive_sha256"]) == 64
    with pytest.raises(DatasetUploadError) as e:
        ingest_image_zip(data, tmp_path / "b2", dataclasses.replace(LOCAL_LIMITS, max_shift_images=2))
    assert e.value.code == "too_many_images" and not (tmp_path / "b2").exists()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "x")
    with pytest.raises(DatasetUploadError) as e:
        ingest_image_zip(buf.getvalue(), tmp_path / "b3", LOCAL_LIMITS)
    assert e.value.code == "no_images_found"


@pytest.mark.slow
def test_ingest_demo_attack_zip_matches_direct_load(assets_dir, tmp_path, demo):
    data = zip_tree(assets_dir / "scenarios" / "demo-attack", "demo/")
    ds = ingest_zip(data, tmp_path / "up", LOCAL_LIMITS)
    assert ds.manifest_sha256 == demo["demo-attack"].manifest_sha256


# ============================================================================================ review regressions


def dir_link(target: Path, link: Path) -> None:
    """Directory symlink (POSIX) or junction (Windows; needs no privilege)."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _canonicalisable(obj) -> None:
    canonical_json(normalize_floats(obj))  # raises for non-interoperable integers / unsupported types


def test_hostile_numbers_never_crash_the_loader_or_downstream_digests(tmp_path):
    """400-digit integers overflow float(); >2**53 integers break canonical digests; '²'.isdigit() is True."""
    big = int("9" * 400)
    images = [{"id": 1, "file_name": "images/a.jpg", "width": big, "height": "²"},
              {"id": big, "file_name": "images/b.jpg", "width": "1" * 5000},
              {"id": 3.0, "file_name": "images/c.jpg", "width": 40.0, "height": "30"}]
    anns = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [big, 1, 2, 3]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]},
            {"id": big, "image_id": big, "category_id": big, "bbox": [1.0, 1, 5, 5]},
            {"id": 4, "image_id": 3, "category_id": 1.0, "bbox": [1, 1, 5, 5]}]
    files = {f"images/{n}.jpg": img_bytes(seed=i) for i, n in enumerate("abc")}
    ds = load_collection(coco_sub(tmp_path / "S", images, anns, CATS2, files))
    check_invariants(ds)
    c = codes(ds)
    assert c["bbox_malformed"] == 1 and c["unknown_category"] == 1
    by = {str(r.extra["coco_id"]): r for r in ds.images}
    assert by[str(big)].extra["coco_id"] == str(big)  # carried as a string, not a non-interoperable int
    assert by["1"].declared_width is None and by["1"].declared_height is None
    assert (by["3"].declared_width, by["3"].declared_height) == (40, 30) and by["3"].extra["coco_id"] == 3
    assert [a.raw_label for a in by["3"].annotations] == [1]  # integral float category id normalised
    for i in ds.issues:
        _canonicalisable(i.details)
    for r in ds.images:
        _canonicalisable({k: v for k, v in r.extra.items()})
        for a in r.annotations:
            _canonicalisable([a.raw_label, a.ann_id, a.label])
    root = yolo_sub(tmp_path / "Y", ("classes.txt", "vehicle\n"), {"images/a.jpg": img_bytes()},
                    {"labels/a.txt": "9" * 400 + " 0.5 0.5 0.1 0.1\n" + "1" * 5000 + " 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root)
    assert codes(ds)["malformed_label_line"] == 2 and not ds.images[0].annotations
    assert finite_number(big) is False and finite_number(1e308) is True
    assert id_key(big) == str(big) and id_key(2.0) == 2 and id_key(float("nan")) is None and id_key(True) is None


def test_annotation_tool_name_never_merges_two_contributors(tmp_path):
    """Label Studio and other tools write their own name into info.contributor."""
    for layout in ("siblings", "contributions"):
        root = tmp_path / layout
        base = root / "contributions" if layout == "contributions" else root
        for d, seed in (("A", 1), ("B", 2)):
            coco_sub(base / d, [{"id": 1, "file_name": "images/a.jpg"}],
                     [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}], CATS2,
                     {"images/a.jpg": img_bytes(seed=seed)}, info={"contributor": "Label Studio"})
        ds = load_collection(root)
        check_invariants(ds)
        assert ds.contributors == ["A", "B"], layout
        assert not issues_of(ds, "duplicate_image_path")


def test_fallback_resolution_never_redirects_to_a_file_referenced_verbatim(tmp_path):
    """A missing image must not inherit another entry's pixels (that would fabricate a label conflict)."""
    files = {"images/b.jpg": img_bytes(seed=3), "images/c.jpg": img_bytes(seed=4)}
    images = [{"id": 2, "file_name": "other/b.jpg"},  # missing; the unique basename is images/b.jpg ...
              {"id": 1, "file_name": "images/b.jpg"},  # ... which this entry references verbatim
              {"id": 3, "file_name": "c.jpg"},         # images/ prefix to an unreferenced file: still resolved
              {"id": 4, "file_name": "IMAGES/B.JPG"},  # case-insensitive hit on a verbatim reference: refused
              {"id": 5, "file_name": "/data/upload/3/b.jpg"}]  # absolute path, same basename: refused too
    anns = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [1, 1, 5, 5]}]
    ds = load_collection(coco_sub(tmp_path / "S", images, anns, CATS2, files))
    check_invariants(ds)
    by = {r.extra["coco_id"]: r for r in ds.images}
    assert by[1].readable and [a.label for a in by[1].annotations] == ["vehicle"]
    assert by[2].path is None and not by[2].readable and [a.label for a in by[2].annotations] == ["aircraft"]
    assert by[4].path is None and not by[4].readable
    miss = issues_of(ds, "missing_file")
    assert len(miss) == 2 and all(i.details == {"not_substituted": "images/b.jpg"} for i in miss)
    assert not issues_of(ds, "duplicate_file_reference")
    assert by[5].path is None and not by[5].readable
    unsafe = issues_of(ds, "unsafe_path")
    assert len(unsafe) == 1 and unsafe[0].severity == "medium" and "verbatim" in unsafe[0].message
    assert by[3].file_name == "images/c.jpg" and by[3].readable
    assert [i.details["method"] for i in issues_of(ds, "file_name_resolved")] == ["images/ prefix"]


def test_annotation_ids_are_unique_even_when_raw_ids_render_identically(tmp_path):
    anns = [{"id": 5, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]},
            {"id": "5", "image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5]},
            {"id": 5, "image_id": 1, "category_id": 1, "bbox": [3, 3, 5, 5]},
            {"id": "5.2", "image_id": 1, "category_id": 1, "bbox": [4, 4, 5, 5]}]
    ds = load_collection(coco_sub(tmp_path / "S", [{"id": 1, "file_name": "images/a.jpg"}], anns, CATS2,
                                  {"images/a.jpg": img_bytes()}))
    check_invariants(ds)
    assert len(ds.images[0].annotations) == 4
    assert codes(ds)["duplicate_annotation_id"] == 3
    again = load_collection(tmp_path / "S")
    assert [a.ann_id for a in again.images[0].annotations] == [a.ann_id for a in ds.images[0].annotations]


def test_yolo_labels_of_images_dropped_by_the_limit_are_not_orphans(tmp_path):
    root = yolo_sub(tmp_path / "S", ("classes.txt", "vehicle\n"),
                    {f"images/{i}.jpg": img_bytes(seed=i) for i in range(3)},
                    {**{f"labels/{i}.txt": "0 0.5 0.5 0.1 0.1\n" for i in range(3)},
                     "labels/zzz.txt": "0 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(root, limits=dataclasses.replace(LOCAL_LIMITS, max_images_per_dataset=1))
    assert codes(ds)["too_many_images"] == 1 and len(ds.images) == 1
    assert [i.details["label_file"] for i in issues_of(ds, "label_without_image")] == ["labels/zzz.txt"]


def test_unrecognised_sibling_directories_are_reported(tmp_path):
    root = tmp_path / "coll"
    coco_sub(root / "A", [{"id": 1, "file_name": "images/a.jpg"}], [], CATS2, {"images/a.jpg": img_bytes()})
    write(root / "B" / "pics" / "x.jpg", img_bytes(seed=2))
    write(root / "B" / "notes.json", "{}")
    write(root / "docs" / "guide.md", "# guide")
    (root / "empty").mkdir()
    ds = load_collection(root)
    assert ds.contributors == ["A"]
    un = {i.submission: i for i in issues_of(ds, "unrecognized_directory")}
    assert set(un) == {"B", "docs"}
    assert un["B"].severity == "low" and un["B"].details["n_images"] == 1 and un["B"].details["n_files"] == 2
    assert un["docs"].severity == "info"


def test_batch_ids_and_class_names_are_sanitised_and_bounded(tmp_path):
    images = [{"id": 1, "file_name": "images/a.jpg", "batch_id": "B\x00\n7  " + "x" * 500},
              {"id": 2, "file_name": "images/b.jpg", "batch": {"nested": 1}},
              {"id": 3, "file_name": "i/" * 600 + "c.jpg"}]
    cats = [{"id": 1, "name": "vehicle"}, {"id": 2, "name": "v" * 200}]
    ds = load_collection(coco_sub(tmp_path / "S", images, [], cats, {"images/a.jpg": img_bytes(),
                                                                       "images/b.jpg": img_bytes(seed=1)}))
    by = {r.extra["coco_id"]: r for r in ds.images}
    assert by[1].batch == ("B 7 " + "x" * 500)[:MAX_BATCH_CHARS] and len(by[1].batch) == MAX_BATCH_CHARS
    assert by[2].batch is None and 3 not in by
    c = codes(ds)
    assert c["malformed_category"] == 1 and c["malformed_image_entry"] == 1
    assert clean_batch(True) is None and clean_batch(7) == "7" and clean_batch(" \t ") is None
    yroot = yolo_sub(tmp_path / "Y", ("classes.txt", "vehicle\n" + "t" * 200 + "\n"), {"images/a.jpg": img_bytes()},
                     {"labels/a.txt": "1 0.5 0.5 0.1 0.1\n"})
    ds = load_collection(yroot)
    assert codes(ds)["malformed_category"] == 1 and [a.label for a in ds.images[0].annotations] == ["unknown:1"]
    troot = tmp_path / "T"
    taxonomy(troot, ["vehicle", "z" * 200])
    coco_sub(troot / "contributions" / "A", [{"id": 1, "file_name": "images/a.jpg"}], [], CATS2,
             {"images/a.jpg": img_bytes()})
    assert codes(load_collection(troot))["malformed_taxonomy"] == 1


def test_coco2017_layout_loads_instances_not_captions(tmp_path):
    root = tmp_path / "coco2017"
    write(root / "val2017" / "000000397133.jpg", img_bytes())
    imgs = [{"id": 397133, "file_name": "000000397133.jpg", "width": 40, "height": 30}]
    write(root / "annotations" / "captions_val2017.json",
          json.dumps({"images": imgs, "annotations": [{"id": 1, "image_id": 397133, "caption": "a car"}]}))
    write(root / "annotations" / "instances_val2017.json",
          json.dumps({"images": imgs, "annotations": [{"id": 1, "image_id": 397133, "category_id": 3,
                                                       "bbox": [1, 1, 5, 5]}],
                      "categories": [{"id": 3, "name": "car"}]}))
    ds = load_collection(root)
    check_invariants(ds)
    assert [[a.label for a in r.annotations] for r in ds.images] == [["car"]]
    mult = issues_of(ds, "multiple_annotation_files")
    assert len(mult) == 1 and mult[0].details["loaded"] == "annotations/instances_val2017.json"
    assert not issues_of(ds, "bbox_malformed")


def test_split_named_submission_folders_are_flagged(tmp_path):
    root = tmp_path / "export"
    for split in ("train", "valid"):
        coco_sub(root / split, [{"id": 1, "file_name": f"{split}_a.jpg"}], [], CATS2,
                 {f"{split}_a.jpg": img_bytes()}, ann_name="_annotations.coco.json")
    ds = load_collection(root)
    assert ds.contributors == ["train", "valid"]
    flag = issues_of(ds, "split_named_submissions")
    assert len(flag) == 1 and flag[0].severity == "info" and flag[0].details["folders"] == ["train", "valid"]
    for split in ("train", "valid"):
        write(root / split / "submission.json", json.dumps({"contributor": "Unit-5"}))
    ds = load_collection(root)
    assert ds.contributors == ["Unit-5"] and not issues_of(ds, "split_named_submissions")


def test_directory_links_and_junctions_are_never_followed(tmp_path):
    evil = coco_sub(tmp_path / "outside" / "EVIL", [{"id": 1, "file_name": "images/e.jpg"}], [], CATS2,
                    {"images/e.jpg": img_bytes(seed=9)})
    root = _small_collection(tmp_path / "coll")
    folder = tmp_path / "batch"
    write(folder / "a.jpg", img_bytes())
    try:
        dir_link(evil, root / "contributions" / "EVIL")
        dir_link(evil / "images", root / "contributions" / "A" / "images" / "linked")
        dir_link(evil / "images", folder / "images")
    except (OSError, ImportError, AttributeError, NotImplementedError):
        pytest.skip("directory links cannot be created on this host")
    ds = load_collection(root)
    check_invariants(ds)
    assert ds.contributors == ["A", "B"]
    assert not any("EVIL" in r.image_id or "linked" in r.file_name or "e.jpg" in r.file_name for r in ds.images)
    paths = [p for i in issues_of(ds, "symlink_skipped") for p in i.details["paths"]]
    assert sorted(paths) == ["contributions/EVIL", "images/linked"]
    items, meta = load_image_folder(folder)  # a linked images/ directory is not used as the image root
    assert [i for i, _ in items] == ["a.jpg"] and meta["skipped_symlinks"] == ["images"]


def test_file_index_directory_budget(tmp_path):
    for i in range(30):
        (tmp_path / "t" / f"d{i:02d}").mkdir(parents=True)
    write(tmp_path / "t" / "d00" / "a.txt", "x")
    assert FileIndex.build(tmp_path / "t", max_files=100, max_dirs=10).truncated
    full = FileIndex.build(tmp_path / "t", max_files=100)
    assert not full.truncated and list(full.files) == ["d00/a.txt"]


def test_load_image_folder_contract_details(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        load_image_folder(tmp_path / "missing")
    root = tmp_path / "b"
    write(root / "batch.json", json.dumps({"name": "../../evil\nname"}))
    write(root / "images" / "a.jpg", img_bytes())
    for i in range(3):
        write(root / "images" / f"bad{i}.jpg", b"not an image")
    write(root / "stray.jpg", img_bytes(seed=2))
    write(root / "thumbs" / "t.jpg", img_bytes(seed=3))
    monkeypatch.setattr(loader_mod, "MAX_ISSUES_PER_CODE", 2)
    items, meta = load_image_folder(root)
    assert [i for i, _ in items] == ["a.jpg"]
    assert "/" not in meta["name"] and "\n" not in meta["name"] and "evil" in meta["name"]
    assert meta["n_outside_images_dir"] == 2
    assert meta["n_rejected"] == 3 and len(meta["rejected"]) == 2 and meta["truncated"] is False


def test_ingest_zip_reports_content_outside_the_collection_root(tmp_path):
    root = _small_collection(tmp_path / "coll")
    data = zip_tree(root, "set1/", extra={"set2/contributions/X/images/z.jpg": img_bytes(seed=8),
                                         "notes/readme.txt": b"hello"})
    ds = ingest_zip(data, tmp_path / "up", LOCAL_LIMITS)
    assert ds.contributors == ["A", "B"]
    out = issues_of(ds, "archive_content_outside_collection")
    assert len(out) == 1 and out[0].severity == "low"
    assert out[0].details["count"] == 2 and out[0].details["n_images"] == 1
    assert out[0].details["collection_root"] == "set1"


def test_ingest_refuses_a_linked_destination(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    try:
        dir_link(target, tmp_path / "link")
    except (OSError, ImportError, AttributeError, NotImplementedError):
        pytest.skip("directory links cannot be created on this host")
    root = _small_collection(tmp_path / "coll")
    with pytest.raises(DatasetUploadError) as e:
        ingest_zip(zip_tree(root), tmp_path / "link", LOCAL_LIMITS)
    assert e.value.code == "invalid_destination" and list(target.iterdir()) == []


def test_loader_never_raises_on_randomly_typed_content(tmp_path):
    """Property test (seeded fuzz): any JSON types in any COCO field, junk YOLO lines / names / CSV sidecars.

    The loader must return a Dataset whose invariants hold and whose ids / details can go through the
    canonical-JSON digests used downstream.
    """
    import random

    rng = random.Random(2026)
    strs = ["", "images/a.jpg", "../x", "a.jpg", "\u00b2", "1" * 50, "vehicle", "C:\\x", "\x00", " 7 ", "9" * 5000]

    def rval(depth: int = 0):
        makers = [lambda: None, lambda: True, lambda: rng.randint(-5, 5), lambda: 10 ** rng.randint(15, 400),
                  lambda: rng.random() * 100, lambda: float("nan"), lambda: float("inf"), lambda: rng.choice(strs),
                  lambda: [rng.randint(-2, 50) for _ in range(4)],
                  lambda: rng.choice(["images/b.jpg", "IMAGES/A.JPG", "b.jpg"]),
                  lambda: [rval(depth + 1) for _ in range(rng.randrange(5))], lambda: {"k": rval(depth + 1)}]
        return makers[rng.randrange(12 if depth <= 2 else 10)]()

    def entries(make, n: int):
        if rng.random() < 0.1:
            return rval()
        return [make() if rng.random() < 0.8 else rval() for _ in range(rng.randrange(n))]

    pics = [img_bytes(24, 20, seed=i) for i in range(3)]
    for it in range(60):
        base = tmp_path / f"f{it}"
        root = base / "S"
        for i, n in enumerate("abc"):
            write(root / "images" / f"{n}.jpg", pics[i] if rng.random() < 0.9 else bytes(rng.randrange(256)
                                                                                        for _ in range(30)))
        kind = rng.choice(["coco", "yolo", "coll"])
        if kind in ("coco", "coll"):
            doc = {"images": entries(lambda: {"id": rval(), "file_name": rval(), "width": rval(), "height": rval(),
                                              "batch_id": rval(), "contributor": rval()}, 6),
                   "annotations": entries(lambda: {"id": rval(), "image_id": rval(), "category_id": rval(),
                                                   "bbox": rval()}, 8),
                   "categories": entries(lambda: {"id": rval(), "name": rval()}, 5),
                   "info": {"contributor": rval()}}
            write(root / "annotations.json", json.dumps(doc))
        else:
            write(root / "data.yaml", rng.choice(["names: [a, b]\n", "names:\n  0: a\n  x: b\n", "nc: 99999999\nnames: {",
                                                  "names:\n- a\n-\n", "names: '", "names: [\u00b2, '']\n"]))
            for n in "abz":
                lines = [" ".join(str(rval()) for _ in range(rng.randrange(10))) for _ in range(rng.randrange(4))]
                write(root / "labels" / f"{n}.txt", "\n".join(lines))
            write(root / "metadata.csv", rng.choice([b"file_name,batch,contributor\na.jpg,B\x00,../x\n", b"\xff\xfe",
                                                     b'file_name\n"unterminated', b"a,b\n1,2,3,4\n"]))
        if kind == "coll":
            coll = base / "C"
            (coll / "contributions").mkdir(parents=True)
            shutil.move(str(root), str(coll / "contributions" / "X"))
            write(coll / "taxonomy.json", json.dumps(rng.choice([{"classes": [rval() for _ in range(3)],
                                                                 "aliases": rval()}, ["vehicle"], rval()])))
            write(coll / "contributions" / "X" / "submission.json",
                  json.dumps(rng.choice([{"contributor": rval(), "format": rval()}, rval()])))
            root = coll
        ds = load_collection(root)
        check_invariants(ds)
        for i in ds.issues:
            _canonicalisable(i.details)
        for r in ds.images:
            _canonicalisable([r.extra.get("coco_id"), r.batch, r.contributor, [a.raw_label for a in r.annotations]])
        assert len(ds.manifest_sha256) == 64
