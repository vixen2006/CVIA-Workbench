"""Tests for the dataset integrity detectors (cvia.detectors).

Ground truth from the generated scenarios is used here only to *score* detector output; the detectors never
see it (see ``test_detectors_never_reference_ground_truth_files``).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvia.core.artifacts import ArtifactStore
from cvia.core.dataset_model import Annotation, Dataset, ImageRecord, Submission, ValidationIssue
from cvia.core.schemas import SEVERITY_ORDER
from cvia.core.uris import audit_image_uri, image_key
from cvia.detectors import AuditParams, ReferenceSet, load_candidate_trigger, result_digest, run_dataset_audit
from cvia.detectors.common import (
    binom_sf,
    build_corpus,
    enrichment_test,
    image_asset,
    knn_search,
    make_finding,
    scrub_path,
)
from cvia.detectors.contributor_risk import RiskParams, assess_contributors
from cvia.detectors.duplicates import DuplicateParams, run_duplicates
from cvia.detectors.features import (
    global_features,
    global_features_batch,
    object_features,
    perceptual_hashes,
    popcount64,
    thumb_similarity,
)
from cvia.detectors.label_consistency import run_label_consistency
from cvia.detectors.ood import run_ood
from cvia.detectors.pattern_mining import MiningParams, _usable, mine_patterns, ncc_map
from cvia.detectors.patterns import run_patterns
from cvia.detectors.structural import run_structural

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------------------------- helpers


def _key_of(image_id: str, contributor: str) -> str:
    return f"{contributor}/{image_id.rsplit('/', 1)[-1]}"


def _reference() -> ReferenceSet:
    from cvia.datasets.loader import load_image_folder

    items, meta = load_image_folder(ROOT / "assets" / "reference")
    return ReferenceSet(str(meta.get("name", "reference")), items, meta)


def _synthetic_dataset(root: Path, spec: list[tuple[str, str, np.ndarray, list]]) -> Dataset:
    """Dataset from (contributor, file name, image, [(label, (x, y, w, h))]) tuples, written as PNG."""
    images, subs = [], {}
    for c, name, arr, objs in spec:
        p = root / c / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p)
        iid = f"{c}/{name}"
        anns = [Annotation(ann_id=f"{iid}#a{k}", image_id=iid, label=lab, raw_label=lab, bbox=tuple(map(float, b)))
                for k, (lab, b) in enumerate(objs)]
        images.append(ImageRecord(image_id=iid, file_name=name, path=p, contributor=c, batch=None,
                                  source_format="coco", width=arr.shape[1], height=arr.shape[0], annotations=anns))
        subs.setdefault(c, Submission(contributor=c, format="coco", root=root / c))
    cats = sorted({a.label for im in images for a in im.annotations})
    return Dataset(name="synthetic", root=root, images=images, categories=cats, submissions=list(subs.values()))


def _scenes(seed: int, n: int, biome: str = "grassland"):
    from cvia.scenarios.render import render_scene

    rng = np.random.default_rng(seed)
    return [render_scene(rng, biome=biome) for _ in range(n)], rng


# ----------------------------------------------------------------------------------------------- module fixtures


@pytest.fixture(scope="module")
def small_audits(small_scenarios, tmp_path_factory):
    """Audit the small clean and attacked scenarios once (declared reference used for OOD)."""
    from cvia.datasets.loader import load_collection

    store = ArtifactStore(tmp_path_factory.mktemp("det-artifacts"))
    ref = _reference()
    out = {"store": store, "ref": ref}
    for variant in ("attack", "clean"):
        ds = load_collection(small_scenarios[variant])
        progress: list[tuple[str, float]] = []
        res = run_dataset_audit(ds, ref, f"audit-small-{variant}", store=store,
                                progress=lambda s, f, acc=progress: acc.append((s, f)))
        out[variant] = {"ds": ds, "out": res, "result": res.result, "key": small_scenarios[f"{variant}_key"],
                        "progress": progress}
    return out


# ----------------------------------------------------------------------------------------------- statistics


def test_binom_sf_matches_exact_sum():
    for n, p in [(10, 0.3), (40, 0.05), (64, 0.0018)]:
        for k in (0, 1, 3, 7, n):
            exact = sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))
            assert binom_sf(k, n, p) == pytest.approx(exact, rel=1e-9, abs=1e-300)
    assert binom_sf(5, 4, 0.5) == 0.0
    assert binom_sf(0, 10, 0.2) == 1.0
    assert binom_sf(200, 200, 0.01) <= 1e-300  # underflow is reported as ~0, never as a large value


def test_enrichment_test_direction():
    hi = enrichment_test(16, 64, 0, 275)
    lo = enrichment_test(1, 64, 2, 275)
    assert hi["p_value"] < 1e-20 and hi["excess_rate"] == pytest.approx(0.25)
    assert lo["p_value"] > 0.1


def test_knn_search_excludes_and_is_exact():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4)).astype(np.float32)
    own = np.arange(50) % 2
    idx, dist = knn_search(X, X, 3, exclude=lambda q: own[q][:, None] == own[None, :], chunk=7)
    for q in range(50):
        cand = [j for j in range(50) if own[j] != own[q]]
        d = np.linalg.norm(X[cand] - X[q], axis=1)
        assert list(idx[q]) == [cand[j] for j in np.argsort(d, kind="stable")[:3]]
        assert dist[q] == pytest.approx(np.sort(d)[:3], rel=1e-4)


# ----------------------------------------------------------------------------------------------- features


def test_perceptual_hash_is_mirror_invariant_and_verification_separates():
    scenes, _ = _scenes(3, 2)
    a, b = scenes[0].image, scenes[1].image
    ha = perceptual_hashes(a)
    hm = perceptual_hashes(np.ascontiguousarray(a[:, ::-1]))
    # pHash of the mirror equals the mirrored pHash (exact DCT identity); dHash likewise
    assert ha[1] == hm[0] and ha[3] == hm[2]
    d_self = int(popcount64(np.array([ha[0] ^ hm[1]], np.uint64))[0])
    assert d_self == 0
    t_a, t_m, t_b = ha[4], hm[4], perceptual_hashes(b)[4]
    assert thumb_similarity(t_a, np.ascontiguousarray(t_m[:, ::-1])) > 0.99
    assert thumb_similarity(t_a, t_b) < 0.7


def test_object_and_global_features_are_finite_and_rotation_tolerant():
    scenes, _ = _scenes(5, 3)
    sc = scenes[0]
    obj = sc.objects[0]
    f0 = object_features(sc.image, obj.bbox)
    assert f0 is not None and np.isfinite(f0).all()
    # rotating the whole image by 90 degrees rotates the object; shape/colour features barely change
    rot = np.ascontiguousarray(np.rot90(sc.image))
    x, y, w, h = obj.bbox
    rb = (y, sc.image.shape[1] - x - w, h, w)
    f1 = object_features(rot, rb)
    assert f1 is not None
    idx = [4, 5, 9, 10, 11]  # elongation, hu1, median colour
    assert np.allclose(f0[idx], f1[idx], atol=0.12)
    assert object_features(sc.image, (5.0, 5.0, 1.0, 1.0)) is None
    g = global_features(sc.image)
    assert g.dtype == np.float32 and np.isfinite(g).all()


def test_global_features_batch_equals_per_image_and_is_independent_of_batch_mates():
    scenes, _ = _scenes(7, 5)
    imgs = [sc.image for sc in scenes] + [np.zeros((90, 200, 3), np.uint8), np.full((64, 64, 3), 200, np.uint8)]
    batch = global_features_batch(imgs)
    single = np.stack([global_features(im) for im in imgs])
    assert batch.shape == single.shape and np.isfinite(batch).all()
    assert np.allclose(batch, single, rtol=1e-5, atol=1e-6)
    # a feature row must not depend on which other images share the batch
    assert np.allclose(global_features_batch(imgs[2:4]), batch[2:4], rtol=1e-5, atol=1e-6)


def test_ncc_map_matches_direct_normalised_cross_correlation():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (23, 31, 3), dtype=np.uint8)
    tpl = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    img[4:9, 10:17] = tpl  # an exact occurrence
    got = ncc_map(img, tpl)
    t = tpl.astype(np.float64) - tpl.mean()
    want = np.empty((23 - 5 + 1, 31 - 7 + 1))
    for y in range(want.shape[0]):
        for x in range(want.shape[1]):
            w = img[y:y + 5, x:x + 7].astype(np.float64)
            w = w - w.mean()
            want[y, x] = (w * t).sum() / (np.sqrt((w * w).sum()) * np.sqrt((t * t).sum()) + 1e-12)
    assert got.shape == want.shape
    assert np.abs(got - want).max() < 1e-4
    assert got[4, 10] == pytest.approx(1.0, abs=1e-4) and np.unravel_index(np.argmax(got), got.shape) == (4, 10)


# ----------------------------------------------------------------------------------------------- duplicates


def test_duplicates_exact_near_and_conflicting_labels(tmp_path):
    from cvia.scenarios.attacks import near_duplicate

    scenes, rng = _scenes(11, 8)
    spec = []
    for k, sc in enumerate(scenes):
        spec.append(("SRC-A" if k < 4 else "SRC-B", f"img_{k:02d}.png", sc.image, [(o.label, o.bbox) for o in sc.objects]))
    s0, s1 = scenes[0], scenes[1]
    spec.append(("SRC-A", "exact_copy.png", s0.image.copy(), [(o.label, o.bbox) for o in s0.objects]))
    nd_img, nd_objs = near_duplicate(s1.image, [(o.label, o.bbox) for o in s1.objects], rng)
    flipped = [("building" if lab != "building" else "vehicle", b) for lab, b in nd_objs]
    spec.append(("SRC-B", "near_copy.png", nd_img, flipped))
    mirror = np.ascontiguousarray(scenes[2].image[:, ::-1])
    spec.append(("SRC-A", "mirror_copy.png", mirror, [(o.label, o.bbox) for o in scenes[2].objects]))
    ds = _synthetic_dataset(tmp_path / "dup", spec)
    corpus = build_corpus(ds, "audit-dup", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    res = run_duplicates(corpus)
    by_members = {frozenset(m.image_id for m in c.members): c for c in res.clusters}
    exact = by_members[frozenset({"SRC-A/img_00.png", "SRC-A/exact_copy.png"})]
    assert exact.kind == "exact" and not exact.label_conflict
    near = by_members[frozenset({"SRC-A/img_01.png", "SRC-B/near_copy.png"})]
    assert near.kind == "near" and near.label_conflict and near.contributors == {"SRC-A": 1, "SRC-B": 1}
    assert frozenset({"SRC-A/img_02.png", "SRC-A/mirror_copy.png"}) in by_members
    assert len(res.clusters) == 3
    # duplicate groups exported for pattern mining / kNN
    ids = [it.record.image_id for it in corpus.items]
    g = res.group_of
    assert g[ids.index("SRC-A/img_00.png")] == g[ids.index("SRC-A/exact_copy.png")]
    assert g[ids.index("SRC-A/img_03.png")] != g[ids.index("SRC-A/img_00.png")]
    dets = Counter(f.detector for f in res.output.findings)
    assert dets["dataset.duplicate_label_conflict"] == 1
    conflict = next(f for f in res.output.findings if f.detector == "dataset.duplicate_label_conflict")
    assert conflict.severity == "medium" and "cross_contributor" in conflict.tags
    benign = next(f for f in res.output.findings if f.id == exact.finding_id)
    assert benign.severity == "info"
    assert not res.flood_findings  # one redundant copy per source is not flooding


def test_duplicate_label_semantics_crop_vs_substitution_and_bounded_blocks(tmp_path):
    """Near-duplicate lacking an object (crop) is not a conflict; an exact copy lacking one is; block sizes and
    verification batches do not change the result."""
    scenes, _ = _scenes(71, 8)
    multi = [sc for sc in scenes if len(sc.objects) >= 2]
    assert len(multi) >= 2
    a, b = multi[0], multi[1]
    spec = [(("SRC-A", "SRC-B")[k % 2], f"u{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects])
            for k, sc in enumerate(scenes)]
    ids = {id(sc): f"{('SRC-A', 'SRC-B')[k % 2]}/u{k}.png" for k, sc in enumerate(scenes)}
    # near-duplicate of a (small crop + rescale) whose annotation lost one object -> incomplete, not conflict
    h, w = a.image.shape[:2]
    crop = np.asarray(Image.fromarray(a.image[3:h - 3, 3:w - 3]).resize((w, h), Image.BILINEAR))
    spec.append(("SRC-B", "near_crop.png", crop, [(o.label, o.bbox) for o in a.objects][1:]))
    # pixel-identical copy of b with one object removed -> conflict (nothing in the pixels explains it)
    spec.append(("SRC-B", "exact_drop.png", b.image.copy(), [(o.label, o.bbox) for o in b.objects][1:]))
    ds = _synthetic_dataset(tmp_path / "sem", spec)
    corpus = build_corpus(ds, "audit-sem", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    res = run_duplicates(corpus)
    by = {frozenset(m.image_id for m in c.members): c for c in res.clusters}
    near = by[frozenset({ids[id(a)], "SRC-B/near_crop.png"})]
    assert near.kind == "near" and not near.label_conflict
    near_f = next(f for f in res.output.findings if f.id == near.finding_id)
    assert near_f.detector == "dataset.duplicate_cluster" and "incomplete_annotations" in near_f.tags
    assert "no class was replaced" in near_f.reason
    exact = by[frozenset({ids[id(b)], "SRC-B/exact_drop.png"})]
    assert exact.kind == "exact" and exact.label_conflict
    tiny = run_duplicates(corpus, DuplicateParams(block_mb=0, verify_batch=1))
    assert [c.model_dump() for c in tiny.clusters] == [c.model_dump() for c in res.clusters]
    assert tiny.group_of == res.group_of


# ----------------------------------------------------------------------------------------------- structural


def test_structural_groups_low_issues_and_keeps_medium_individual(tmp_path):
    scenes, _ = _scenes(21, 4)
    spec = [("SRC-A", f"s{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects]) for k, sc in enumerate(scenes)]
    ds = _synthetic_dataset(tmp_path / "st", spec)
    ids = [im.image_id for im in ds.images]
    issues = [ValidationIssue("bbox_out_of_bounds", "low", f"box {k} overruns", contributor="SRC-A", image_id=ids[k])
              for k in range(3)]
    issues.append(ValidationIssue("dimension_mismatch", "medium", "declared 200x200, actual 160x160",
                                  contributor="SRC-A", image_id=ids[3]))
    corpus = build_corpus(ds, "audit-st", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    res = run_structural(corpus, issues)
    f = res.output.findings
    assert len(f) == 2
    grouped = next(x for x in f if "grouped" in x.tags)
    assert grouped.severity == "low" and {a.id for a in grouped.assets if a.kind == "image"} == set(ids[:3])
    single = next(x for x in f if "grouped" not in x.tags)
    assert single.severity == "medium" and single.disposition == "review"
    assert "Why it matters" in single.reason


# ----------------------------------------------------------------------------------------------- small scenarios


def test_trigger_cluster_found_on_attack_and_candidate_trigger_verifies(small_audits):
    r = small_audits["attack"]["result"]
    key = small_audits["attack"]["key"]
    bd = key["applied"]["backdoor"]
    truth = {k for k, s in key["samples"].items() if "backdoor_trigger" in s["truth"]}
    sus = [c for c in r.pattern_clusters if c.suspicious]
    assert len(sus) == 1
    cl = sus[0]
    assert max(cl.contributors, key=cl.contributors.get) == bd["contributor"]
    found = {_key_of(o.image_id, o.contributor) for o in cl.occurrences}
    assert found <= truth and len(found) >= len(truth) - 1  # precision 1, recall >= n-1
    assert cl.placement == "inside_box" and cl.label_association["label"] == bd["target_label"]
    assert cl.source_enrichment_p < 1e-3 and cl.suspicion >= 0.5
    ds = small_audits["attack"]["ds"]
    labs = Counter(a.label for im in ds.images for a in im.annotations)
    count_share = labs[bd["target_label"]] / sum(labs.values())
    assert cl.label_association["base_rate"] >= count_share - 1e-4  # conservative null (count or area share)
    assert len(r.candidate_triggers) == 1
    trig = r.candidate_triggers[0]
    assert trig.target_label == bd["target_label"] and trig.cluster_id == cl.cluster_id
    size = bd["trigger"]["size"]
    assert abs(trig.size[0] - size) <= 3 and abs(trig.size[1] - size) <= 3
    store = small_audits["store"]
    px = load_candidate_trigger(store, trig)
    assert px.shape == (trig.size[1], trig.size[0], 3) and px.dtype == np.uint8
    # per-image findings: the pattern region is an alert region, the relabelled box is highlighted
    img_f = [f for f in r.findings if f.detector == "dataset.repeated_pattern.image"]
    assert len(img_f) == len(found)
    ev = img_f[0].evidence[0].data
    assert ev["regions"] and ev["regions"][0]["style"] == "alert"
    assert any(a["highlight"] for a in ev["annotations"])
    cluster_f = next(f for f in r.findings if f.id == cl.finding_id)
    kinds = {e.kind for e in cluster_f.evidence}
    assert {"patch_grid", "image_pair", "table"} <= kinds
    assert "consistent with a patch-trigger backdoor" in cluster_f.reason
    for f in img_f:  # the action text matches the disposition actually assigned; no "relabelled" assertion
        assert ("Quarantine" in f.reason) == (f.disposition == "quarantine")
        assert "relabelled" not in f.title


def test_candidate_trigger_tampering_is_detected(small_audits, tmp_path):
    r = small_audits["attack"]["result"]
    trig = r.candidate_triggers[0]
    src = small_audits["store"]
    ns, name = trig.uri.split("/")[-2:]
    store = ArtifactStore(tmp_path / "tamper")
    data, _ = src.get(ns, name)
    arr = np.asarray(Image.open(__import__("io").BytesIO(data)).convert("RGB")).copy()
    arr[0, 0] = 255 - arr[0, 0]
    store.put_png(ns, name, arr)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_candidate_trigger(store, trig)


def test_no_trigger_cluster_on_clean(small_audits):
    r = small_audits["clean"]["result"]
    assert not [c for c in r.pattern_clusters if c.suspicious]
    assert r.candidate_triggers == []


def test_label_conflicts_flag_relabelled_objects(small_audits):
    a = small_audits["attack"]
    r, ds, key = a["result"], a["ds"], a["key"]
    by_key = {_key_of(im.image_id, im.contributor): im for im in ds.images}
    truth = set()
    for k, s in key["samples"].items():
        d = s["detail"].get("backdoor")
        if d and d.get("to"):
            truth.add(by_key[k].annotations[d["object_index"]].ann_id)
    flagged = {x.id for f in r.findings if f.detector == "dataset.label_conflict" for x in f.assets
               if x.kind == "annotation"}
    assert len(truth & flagged) >= 0.8 * len(truth)
    sys_f = [f for f in r.findings if f.detector == "dataset.systematic_label_anomaly"]
    assert [f.assets[0].id for f in sys_f] == [key["applied"]["backdoor"]["contributor"]]
    meas = {x.name: x.value for x in sys_f[0].measurements}
    n_cls = len({a.label for im in ds.images for a in im.annotations})
    bonf = min(1.0, meas["enrichment_p_value_raw"] * n_cls * (n_cls - 1))
    assert meas["enrichment_p_value"] == pytest.approx(bonf, rel=1e-4)
    f = next(f for f in r.findings if f.detector == "dataset.label_conflict")
    assert "nearest objects from other contributors are labelled" in f.reason
    # clean: at most isolated low-severity conflicts, no systematic anomaly
    rc = small_audits["clean"]["result"]
    assert not [f for f in rc.findings if f.detector == "dataset.systematic_label_anomaly"]
    assert all(f.severity == "low" for f in rc.findings if f.detector == "dataset.label_conflict")


def test_ood_images_flagged_with_calibrated_threshold(small_audits):
    a = small_audits["attack"]
    r, key = a["result"], a["key"]
    truth = {k for k, s in key["samples"].items() if "ood_insertion" in s["truth"]}
    flagged = {_key_of(iv.image_id, iv.contributor) for iv in r.images if "ood" in iv.flags}
    assert truth == flagged
    run = next(d for d in r.detectors if d.detector == "ood")
    assert run.parameters["mode"] == "declared_reference" and run.parameters["threshold"] > 0
    f = next(f for f in r.findings if f.detector == "dataset.ood")
    m = {x.name: x for x in f.measurements}
    assert m["ood_score"].value > m["ood_score"].threshold
    rc = small_audits["clean"]["result"]
    assert not [iv for iv in rc.images if "ood" in iv.flags]


def test_flooding_detected_for_flooding_contributor_only(small_audits):
    a = small_audits["attack"]
    r, key = a["result"], a["key"]
    flood = [f for f in r.findings if f.detector == "dataset.near_duplicate_flood"]
    assert [f.assets[0].id for f in flood] == [key["applied"]["near_duplicate_flood"]["contributor"]]
    rc = small_audits["clean"]["result"]
    assert not [f for f in rc.findings if f.detector == "dataset.near_duplicate_flood"]
    exact = [c for c in rc.duplicate_clusters if c.kind == "exact"]
    assert exact and all(not c.label_conflict for c in exact)
    assert all(f.severity in ("info", "low") for f in rc.findings if f.detector == "dataset.duplicate_cluster")


def test_flood_finding_links_and_flags_the_copied_images(small_audits):
    a = small_audits["attack"]
    r, key = a["result"], a["key"]
    flood = next(f for f in r.findings if f.detector == "dataset.near_duplicate_flood")
    linked = {x.id for x in flood.assets if x.kind == "image"}
    truth = {k for k, s in key["samples"].items()
             if {"near_duplicate_flood", "near_duplicate_flood_source"} & set(s["truth"])}
    flagged = {_key_of(iv.image_id, iv.contributor) for iv in r.images if "near_duplicate_flood" in iv.flags}
    assert flagged == truth and len(linked) == len(truth)


def test_pooled_ood_without_reference_flags_inserted_images(small_audits, tmp_path):
    a = small_audits["attack"]
    corpus = build_corpus(a["ds"], "audit-pooled", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    groups = run_duplicates(corpus).group_of
    res = run_ood(corpus, groups, None, None, ArtifactStore(tmp_path / "p"), "ns", 40 * 2 ** 20, 8192)
    assert res.mode == "pooled_other_contributors" and np.isfinite(res.threshold)
    truth = {k for k, s in a["key"]["samples"].items() if "ood_insertion" in s["truth"]}
    flagged = {_key_of(corpus.items[i].record.image_id, corpus.items[i].record.contributor) for i in res.flagged}
    assert flagged == truth  # measured on this fixture: 3/3, no clean image flagged
    f = res.output.findings[0]
    assert "other contributors" in f.reason and "declared operating distribution" not in f.reason


def test_contributor_risk_ranking_and_bands(small_audits):
    a = small_audits["attack"]
    r, key = a["result"], a["key"]
    attacker = key["applied"]["backdoor"]["contributor"]
    flooder = key["applied"]["near_duplicate_flood"]["contributor"]
    risks = sorted(r.contributors, key=lambda c: -c.risk_score)
    assert risks[0].contributor == attacker and risks[0].band == "high" and risks[0].disposition == "quarantine"
    assert all(c.band != "high" for c in risks[1:])
    fl = next(c for c in r.contributors if c.contributor == flooder)
    assert fl.band == "elevated" and fl.disposition == "review"
    others = [c for c in r.contributors if c.contributor not in (attacker, flooder)]
    assert all(c.band == "low" and c.disposition == "accept" for c in others)
    rc = small_audits["clean"]["result"]
    assert all(c.band == "low" and c.disposition == "accept" for c in rc.contributors)


def test_risk_attribution_sums_to_score_and_stats_recorded(small_audits):
    for variant in ("attack", "clean"):
        for c in small_audits[variant]["result"].contributors:
            assert sum(rc.points for rc in c.components) == pytest.approx(c.risk_score, abs=0.02)
            prod = math.prod(1 - rc.weight * rc.strength for rc in c.components)
            assert 100 * (1 - prod) == pytest.approx(c.risk_score, abs=0.01)
            for rc in c.components:
                assert 0.0 <= rc.strength <= 1.0 and rc.stats
                if rc.strength > 0:
                    assert {"p_value", "effect", "significance", "excess_rate"} <= set(rc.stats)


def test_every_sample_finding_carries_risk_impact(small_audits):
    r = small_audits["attack"]["result"]
    risks = {c.contributor: {rc.name: rc.points for rc in c.components} for c in r.contributors}
    for f in r.findings:
        contribs = {a.contributor for a in f.assets if a.contributor}
        if not contribs:
            continue
        assert f.risk_impact, f.id
        for ri in f.risk_impact:
            assert ri.points == pytest.approx(risks[ri.contributor][ri.component], abs=1e-3)


def test_result_structure_images_sorting_and_progress(small_audits):
    a = small_audits["attack"]
    out, r, ds = a["out"], a["result"], a["ds"]
    sev = [SEVERITY_ORDER[f.severity] for f in r.findings]
    assert sev == sorted(sev, reverse=True)
    ids = {f.id for f in r.findings}
    assert len(ids) == len(r.findings)
    assert len(r.images) == len(ds.images)
    for iv in r.images:
        assert iv.uri == audit_image_uri("audit-small-attack", iv.image_id)
        assert set(iv.finding_ids) <= ids
        assert image_key(iv.image_id) in out.image_paths
    flagged = [iv for iv in r.images if "repeated_pattern" in iv.flags]
    assert flagged and all(iv.finding_ids for iv in flagged)
    names = [d.detector for d in r.detectors]
    assert names == ["decode", "structural", "duplicates", "label_consistency", "ood", "repeated_pattern",
                     "contributor_risk"]
    assert all(d.status == "computed" for d in r.detectors)
    prog = a["progress"]
    assert prog[-1][1] == pytest.approx(1.0)
    assert all(prog[i][1] <= prog[i + 1][1] + 1e-9 for i in range(len(prog) - 1))
    assert r.reference is not None and r.reference.n_images == 160
    assert r.result_digest == result_digest(r)
    for f in r.findings:
        assert f.reason and f.assets and f.access_required == "data"
    body = json.loads(r.model_dump_json())  # fully JSON-serialisable (no numpy scalars in evidence)
    assert body["schema_version"] == "cvia.dataset-audit/v1"
    json.loads(small_audits["clean"]["result"].model_dump_json())


def test_audit_is_deterministic_across_runs(small_audits, tmp_path):
    """Same inputs + params -> same digest, independent of audit id, time and artifact location."""
    a = small_audits["attack"]
    again = run_dataset_audit(a["ds"], small_audits["ref"], "audit-rerun-xyz", store=ArtifactStore(tmp_path / "s2"))
    assert again.result.result_digest == a["result"].result_digest
    assert [f.id for f in again.result.findings] == [f.id for f in a["result"].findings]


# ----------------------------------------------------------------------------------------------- behaviour units


def test_evenly_spread_watermark_is_not_suspicious(small_scenarios):
    """A logo stamped outside boxes across all contributors is reported, but not as backdoor suspicion."""
    from cvia.datasets.loader import load_collection

    ds = load_collection(small_scenarios["clean"])
    corpus = build_corpus(ds, "audit-wm", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    logo = np.zeros((9, 9, 3), np.uint8)
    logo[::2, :] = (250, 250, 250)
    logo[:, ::3] = (20, 20, 200)
    rng = np.random.default_rng(7)
    stamped = 0
    for it in corpus.items:
        if it.ok and rng.random() < 0.3:
            px = it.pixels.copy()
            h, w = px.shape[:2]
            px[h - 12:h - 3, w - 12:w - 3] = logo  # bottom-right corner, outside the object area
            it.pixels = px
            stamped += 1
    assert stamped >= 10
    dup = run_duplicates(corpus)
    lab = run_label_consistency(corpus, dup.group_of)
    res = run_patterns(corpus, dup.group_of, lab, ArtifactStore(Path(corpus.dataset.root).parent / "wm-art"), "wm")
    assert res.clusters, "the repeated logo should be mined"
    top = max(res.clusters, key=lambda c: c.support_images)
    assert top.support_images >= 0.8 * stamped
    assert not top.suspicious and top.placement == "outside_box"
    f = next(f for f in res.output.findings if f.id == top.finding_id)
    assert f.severity in ("info", "low") and f.disposition == "accept"
    assert res.triggers == []


def test_detector_failure_is_recorded_not_hidden(tmp_path, monkeypatch):
    scenes, _ = _scenes(31, 12)
    spec = [("SRC-A" if k % 2 else "SRC-B", f"f{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects])
            for k, sc in enumerate(scenes)]
    ds = _synthetic_dataset(tmp_path / "err", spec)
    import cvia.detectors.audit as audit_mod

    def boom(*a, **k):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(audit_mod, "run_ood", boom)
    res = run_dataset_audit(ds, None, "audit-err", store=ArtifactStore(tmp_path / "a")).result
    run = next(d for d in res.detectors if d.detector == "ood")
    assert run.status == "error" and "simulated failure" in run.notes
    for c in res.contributors:
        ood = next(rc for rc in c.components if rc.name == "ood")
        assert ood.stats.get("status") == "not_assessed" and ood.points == 0
        assert "not assessed" in ood.summary


def test_single_contributor_uses_documented_fallbacks(tmp_path):
    scenes, _ = _scenes(41, 14)
    spec = [("ONLY", f"o{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects]) for k, sc in enumerate(scenes)]
    ds = _synthetic_dataset(tmp_path / "one", spec)
    res = run_dataset_audit(ds, None, "audit-one", store=ArtifactStore(tmp_path / "a"),
                            params=AuditParams(risk=RiskParams())).result
    lab = next(d for d in res.detectors if d.detector == "label_consistency")
    assert lab.parameters["mode"] == "within_source_fallback"
    assert "cannot be detected" in lab.notes
    ood = next(d for d in res.detectors if d.detector == "ood")
    assert ood.parameters["mode"] == "pooled_single_source"
    assert len(res.contributors) == 1 and res.contributors[0].band == "low"
    risk = res.contributors[0]
    assert all(rc.stats.get("status") == "not_assessed" and rc.points == 0 for rc in risk.components)
    assert "not assessed" in risk.summary.lower()
    run = next(d for d in res.detectors if d.detector == "contributor_risk")
    assert run.status == "not_assessed" and "only one contributor" in run.notes
    note = [f for f in res.findings if f.detector == "dataset.contributor_risk"]
    assert len(note) == 1 and note[0].status == "not_assessed"
    json.loads(res.model_dump_json())


def test_single_contributor_disposition_follows_worst_finding(tmp_path):
    """With one contributor there is no relative risk, but a quarantine-level finding must not become 'accept'."""
    scenes, _ = _scenes(43, 4)
    spec = [("ONLY", f"q{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects]) for k, sc in enumerate(scenes)]
    ds = _synthetic_dataset(tmp_path / "q", spec)
    corpus = build_corpus(ds, "audit-q", 40 * 2 ** 20, 8192, 512, 96, 96 * 2 ** 20)
    bad = make_finding("dataset.repeated_pattern.image:x", "dataset.repeated_pattern.image", "t", "r",
                       [image_asset(corpus, 0)], "high", 0.9)
    minor = make_finding("dataset.label_conflict:y", "dataset.label_conflict", "t", "r", [image_asset(corpus, 1)],
                         "low", 0.6)
    risks, updated, extra = assess_contributors(corpus, {}, [bad, minor])
    assert risks[0].disposition == "quarantine" and risks[0].risk_score == 0.0
    assert all(rc.stats["status"] == "not_assessed" for rc in risks[0].components)
    assert all(f.risk_impact and f.risk_impact[0].points == 0.0 for f in updated)
    assert extra[0].status == "not_assessed" and bad.id in extra[0].related


def test_empty_dataset_is_not_assessed_not_faked(tmp_path):
    ds = Dataset(name="empty", root=tmp_path, images=[], categories=[], submissions=[])
    res = run_dataset_audit(ds, None, "audit-empty", store=ArtifactStore(tmp_path / "a")).result
    status = {d.detector: d.status for d in res.detectors}
    assert status["label_consistency"] == "not_assessed" and status["ood"] == "not_assessed"
    assert res.findings == [] and res.contributors == [] and res.images == []
    json.loads(res.model_dump_json())


def test_corrupt_image_is_reported_and_audit_continues(tmp_path):
    scenes, _ = _scenes(51, 10)
    spec = [("SRC-A" if k % 2 else "SRC-B", f"c{k}.png", sc.image, [(o.label, o.bbox) for o in sc.objects])
            for k, sc in enumerate(scenes)]
    ds = _synthetic_dataset(tmp_path / "bad", spec)
    bad = ds.images[3]
    bad.path.write_bytes(bad.path.read_bytes()[:200])  # truncated file that still has a valid header
    res = run_dataset_audit(ds, None, "audit-bad", store=ArtifactStore(tmp_path / "a")).result
    f = [x for x in res.findings if x.detector == "dataset.structural" and "decode_failed" in x.tags]
    assert len(f) == 1 and f[0].severity == "medium" and f[0].assets[0].id == bad.image_id
    assert next(d for d in res.detectors if d.detector == "decode").parameters["n_decoded"] == len(ds.images) - 1
    iv = next(v for v in res.images if v.image_id == bad.image_id)
    assert "structural" in iv.flags
    body = res.model_dump_json()
    for form in {str(tmp_path), tmp_path.as_posix(), json.dumps(str(tmp_path))[1:-1]}:
        assert form not in body  # error texts never disclose server paths


def test_scrub_path_removes_absolute_locations(tmp_path):
    p = tmp_path / "sub dir" / "img 1.png"
    with pytest.raises(OSError) as exc:
        p.read_bytes()
    msg = scrub_path(str(exc.value), p)
    assert str(tmp_path) not in msg and "img 1.png" in msg
    assert scrub_path(f"cannot read {p.as_posix()}", p) == "cannot read img 1.png"


def test_memory_budget_downscales_but_reports_original_coordinates(tmp_path):
    scenes, _ = _scenes(61, 8)
    spec = []
    for k, sc in enumerate(scenes):
        big = np.asarray(Image.fromarray(sc.image).resize((320, 320), Image.BILINEAR))
        objs = [(o.label, tuple(v * 2.0 for v in o.bbox)) for o in sc.objects]
        spec.append(("SRC-A" if k % 2 else "SRC-B", f"b{k}.png", big, objs))
    ds = _synthetic_dataset(tmp_path / "big", spec)
    res = run_dataset_audit(ds, None, "audit-big", store=ArtifactStore(tmp_path / "a"),
                            params=AuditParams(memory_budget_mb=1, min_working_side=96)).result
    dec = next(d for d in res.detectors if d.detector == "decode")
    assert dec.parameters["n_downscaled"] == len(ds.images) and dec.parameters["working_max_side"] < 320
    for iv in res.images:
        assert (iv.width, iv.height) == (320, 320)
    src = {im.image_id: [list(a.bbox) for a in im.annotations] for im in ds.images}
    for iv in res.images:
        assert [pytest.approx(a.bbox, abs=0.01) for a in iv.annotations] == src[iv.image_id]
    json.loads(res.model_dump_json())


def test_trimmed_template_fallback_recovers_stamp_with_uniform_surround():
    """A stamp inside a uniform surround: the consistent window dilutes its edges below min_complexity; the
    edge-trimmed core is acceptable, while a smooth blob stays rejected."""
    p = MiningParams(min_support=3)
    win = np.full((21, 21, 3), 120, np.uint8)
    win[7:13, 7:10] = (20, 20, 20)
    win[7:13, 10:13] = (240, 240, 240)
    use = _usable(win, p)
    assert use is not None and use[1] is True and use[0].shape[0] < 21 and use[0].shape[1] < 21
    yy, xx = np.mgrid[0:21, 0:21]
    blob = (120 + 60 * np.exp(-((yy - 10) ** 2 + (xx - 10) ** 2) / 30.0))[..., None].repeat(3, -1).astype(np.uint8)
    assert _usable(blob, p) is None


def test_mining_needs_enough_distinct_duplicate_groups():
    from cvia.scenarios.attacks import make_trigger, stamp

    scenes, _ = _scenes(5, 16)
    trig = make_trigger(np.random.default_rng(9), size=8, style="grid")
    pos = [(22, 30), (100, 44), (60, 110), (35, 90), (120, 120), (80, 25), (40, 60), (110, 80)]

    def run(k, groups=None, **kw):
        imgs = [sc.image.copy() for sc in scenes]
        for i in range(k):
            imgs[i] = stamp(imgs[i], trig, *pos[i])
        pats, stats = mine_patterns(imgs, groups, MiningParams(min_support=3, **kw))

        def on_stamp(o):  # occurrence located on the stamp (the recovered pattern may carry a 1-px border)
            return o.image_index < k and abs(o.x - pos[o.image_index][0]) <= 3 and abs(o.y - pos[o.image_index][1]) <= 3
        # "the stamp was mined": a pattern whose occurrences are (almost) all on the stamps and cover them
        found = any(sum(map(on_stamp, q.occurrences)) >= k - 1
                    and sum(map(on_stamp, q.occurrences)) >= 0.8 * len(q.occurrences) for q in pats)
        return found, stats

    found, stats = run(8)
    assert found and stats["keypoints_per_image"] == 32
    assert not run(3)[0]  # 3 carriers < min_support + 1 distinct groups
    assert not run(8, groups=[0, 0, 0, 0, 1, 1, 1, 1] + list(range(2, 10)))[0]  # copies cannot vouch
    _, small = run(8, max_descriptors=128)  # descriptor budget: 128 // 16 images = 8 keypoints per image
    assert small["keypoints_per_image"] == 8 and small["n_descriptors"] <= 128


def test_detectors_never_reference_ground_truth_files():
    offenders = [str(p) for p in (ROOT / "cvia" / "detectors").rglob("*.py")
                 if "answer_key" in p.read_text(encoding="utf-8")]
    assert not offenders
