"""Out-of-distribution (OOD) image screening against a declared clean reference or the pooled data.

Method
------
Each image is summarised by interpretable global features (:data:`cvia.detectors.features.GLOBAL_FEATURE_NAMES`:
colour moments, luminance percentiles/histogram, hue and saturation histograms, colourfulness, gradient /
edge statistics, high-frequency energy ratio, dark channel, coarse layout contrast), robustly standardised.

* **With a declared reference set** (preferred): features are standardised with the reference's median /
  MAD; an image's OOD score is its mean distance to the ``k`` nearest reference images. The threshold is
  *calibrated on the reference itself*: the leave-one-out ``k``-NN distance of every reference image is
  computed and ``threshold = quantile(q) x margin`` (defaults: 99th percentile x 1.25). With a clean,
  representative reference this bounds the false-alarm rate near ``1 - q`` before the margin.
* **Without a reference**: the pooled contributed data is the comparison set, but an image is compared only
  with images of *other* contributors (and other duplicate groups) so that a source cannot make its own
  content look typical. Because the pool may be contaminated, the threshold is robust: on the log-distance
  scale, ``median + z x 1.4826 x MAD`` of all images' scores.

The finding reports the score, the calibrated threshold and the features that deviate most from the
reference, and shows the nearest reference image. OOD means *unlike the declared operating distribution*
(e.g. cloud cover, sea surface, test patterns, night imagery, indoor scenes); it is a data-suitability and
contamination signal, not by itself evidence of an attack. Limitations: global statistics miss small local
anomalies (those are the pattern detector's job) and a reference that does not cover legitimate operating
conditions (new terrain, season) will cause expected-but-flagged images.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from cvia.core.artifacts import ArtifactStore
from cvia.core.findings import finding_id
from cvia.core.imageio import ImageLoadError, load_rgb
from cvia.core.schemas import AssetRef, Evidence, Finding
from cvia.core.uris import image_key
from cvia.detectors.common import (
    Corpus,
    DetectorOutput,
    ProgressFn,
    enrichment_test,
    image_asset,
    image_data,
    knn_search,
    m,
    make_finding,
    robust_center_scale,
    scrub_path,
    standardize,
)
from cvia.detectors.features import (
    GLOBAL_BATCH,
    GLOBAL_FEATURE_GROUPS,
    GLOBAL_FEATURE_NAMES,
    analysis_thumbnail,
    global_features_batch,
)

NAME = "ood"


@dataclass(frozen=True)
class OODParams:
    k: int = 5  # neighbours averaged for the OOD score
    z_clip: float = 8.0  # robust z-scores clipped to ±z_clip (bounds any single feature's influence)
    reference_quantile: float = 0.99  # calibration quantile of leave-one-out reference distances
    reference_margin: float = 1.25  # threshold = quantile x margin
    pooled_log_mad_z: float = 5.0  # no reference: threshold = median + z * 1.4826 * MAD of log scores
    min_reference: int = 20  # fewer usable reference images -> fall back to pooled mode
    max_findings: int = 200

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class OODAnalysis:
    output: DetectorOutput
    scores: np.ndarray  # per corpus image (nan if undecodable)
    threshold: float
    flagged: dict[int, str]  # corpus index -> finding id
    contributor_stats: dict[str, dict]
    mode: str
    reference_used: int = 0
    reference_errors: list[str] = field(default_factory=list)


def _reference_features(items: Sequence[tuple[str, Path]], max_pixels: int, max_side: int
                        ) -> tuple[list[str], np.ndarray, list[str]]:
    """Stream the reference set: decode, keep only the 128x128 analysis thumbnail, featurise in batches."""
    ids: list[str] = []
    errors: list[str] = []
    feats: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    for iid, path in items:
        try:
            pending.append(analysis_thumbnail(load_rgb(path, max_pixels=max_pixels, max_side=max_side)))
        except ImageLoadError as e:
            errors.append(f"{iid}: {e.code}: {scrub_path(str(e), path)}")
            continue
        except OSError as e:
            errors.append(f"{iid}: io_error: {scrub_path(str(e), path)}")
            continue
        ids.append(iid)
        if len(pending) >= GLOBAL_BATCH:
            feats.append(global_features_batch(pending))
            pending = []
    if pending:
        feats.append(global_features_batch(pending))
    F = np.concatenate(feats) if feats else np.zeros((0, len(GLOBAL_FEATURE_NAMES)), np.float32)
    return ids, F, errors


def run_ood(corpus: Corpus, group_of: list[int], reference: Sequence[tuple[str, Path]] | None,
            reference_name: str | None, store: ArtifactStore, namespace: str, max_pixels: int, max_side: int,
            params: OODParams | None = None, progress: ProgressFn | None = None) -> OODAnalysis:
    p = params or OODParams()
    ok = [i for i in range(corpus.n) if corpus.items[i].ok]
    F = np.zeros((corpus.n, len(GLOBAL_FEATURE_NAMES)), np.float32)
    for j in range(0, len(ok), GLOBAL_BATCH):
        blk = ok[j:j + GLOBAL_BATCH]
        F[blk] = global_features_batch([corpus.items[i].pixels for i in blk])  # type: ignore[misc]
        if progress is not None:
            progress("ood.features", min(j + GLOBAL_BATCH, len(ok)) / max(len(ok), 1))
    ok_arr = np.asarray(ok, np.int64)
    scores = np.full(corpus.n, np.nan, np.float32)
    nn_ref: dict[int, int] = {}
    ref_ids: list[str] = []
    ref_errors: list[str] = []
    mode = "pooled_other_contributors"
    calib: dict = {}
    center = scale = None
    Fr = None
    if reference:
        ref_ids, Fr, ref_errors = _reference_features(reference, max_pixels, max_side)
        if len(ref_ids) >= p.min_reference:
            mode = "declared_reference"
    if mode == "declared_reference" and Fr is not None:
        center, scale = robust_center_scale(Fr)
        Zr = standardize(Fr, center, scale, p.z_clip)
        k = min(p.k, len(Zr) - 1)
        eye = np.arange(len(Zr))
        _, dloo = knn_search(Zr, Zr, k, exclude=lambda q: q[:, None] == eye[None, :])
        loo = dloo.mean(1)
        qv = float(np.quantile(loo, p.reference_quantile))
        threshold = qv * p.reference_margin
        Zd = standardize(F[ok_arr], center, scale, p.z_clip)
        ii, dd = knn_search(Zd, Zr, k)
        scores[ok_arr] = dd.mean(1)
        for a, i in enumerate(ok):
            nn_ref[i] = int(ii[a, 0])
        calib = {"method": "leave-one-out kNN distance within the declared reference",
                 "reference_images": len(ref_ids), "k": k, "quantile": p.reference_quantile,
                 "quantile_value": qv, "margin": p.reference_margin, "threshold": threshold,
                 "reference_loo_median": float(np.median(loo)), "reference_loo_max": float(loo.max())}
    else:
        if len(ok) <= p.k:
            out = DetectorOutput(NAME, [], {"n_images": len(ok)}, p.as_dict(), status="not_assessed",
                                 notes=f"only {len(ok)} decodable images and no usable declared reference; "
                                       f"at least {p.k + 1} images are needed")
            empty = {c: enrichment_test(0, 0, 0, 0) for c in corpus.contributors}
            return OODAnalysis(out, scores, float("nan"), {}, empty, "not_assessed", 0, ref_errors)
        center, scale = robust_center_scale(F[ok_arr])
        Zd = standardize(F[ok_arr], center, scale, p.z_clip)
        own = np.asarray([corpus.items[i].record.contributor for i in ok], dtype=object)
        grp = np.asarray([group_of[i] for i in ok], np.int64)
        multi = len(set(own.tolist())) >= 2
        if multi:
            def excl(q: np.ndarray) -> np.ndarray:
                return (own[q][:, None] == own[None, :]) | (grp[q][:, None] == grp[None, :])
        else:
            def excl(q: np.ndarray) -> np.ndarray:
                return grp[q][:, None] == grp[None, :]
        k = min(p.k, len(ok) - 1)
        ii, dd = knn_search(Zd, Zd, k, exclude=excl)
        sc = np.where(np.isfinite(dd), dd, np.nan)
        s = np.nanmean(sc, axis=1)
        scores[ok_arr] = s
        ls = np.log(np.maximum(s[np.isfinite(s)], 1e-6))
        med = float(np.median(ls))
        mad = float(np.median(np.abs(ls - med))) * 1.4826
        threshold = float(np.exp(med + p.pooled_log_mad_z * max(mad, 0.05)))
        mode = "pooled_other_contributors" if multi else "pooled_single_source"
        calib = {"method": "robust (median + z*MAD) on log kNN distance to other contributors' images"
                 if multi else "robust (median + z*MAD) on log kNN distance to other images (single source)",
                 "k": k, "log_median": med, "log_mad": mad, "z": p.pooled_log_mad_z, "threshold": threshold,
                 "reference_declared": bool(reference), "reference_usable": len(ref_ids)}

    flagged_idx = [i for i in ok if np.isfinite(scores[i]) and scores[i] > threshold]
    flagged_idx.sort(key=lambda i: (-float(scores[i]), corpus.items[i].record.image_id))
    findings: list[Finding] = []
    flagged: dict[int, str] = {}
    for i in flagged_idx[: p.max_findings]:
        f = _finding(corpus, i, F[i], float(scores[i]), threshold, center, scale, mode, calib, nn_ref.get(i),
                     reference, ref_ids, reference_name, store, namespace, max_pixels, max_side, p)
        findings.append(f)
        flagged[i] = f.id
    counts = corpus.image_counts()
    fl_c = Counter(corpus.items[i].record.contributor for i in flagged_idx)
    tot_n, tot_f = sum(counts.values()), len(flagged_idx)
    cstats = {c: enrichment_test(fl_c[c], counts[c], tot_f - fl_c[c], tot_n - counts[c]) for c in corpus.contributors}
    stats = {"mode": mode, "calibration": calib, "n_scored": len(ok), "n_flagged": len(flagged_idx),
             "flagged_per_contributor": {c: int(fl_c[c]) for c in corpus.contributors},
             "score_quantiles": {q: float(np.nanquantile(scores, float(q))) for q in ("0.5", "0.9", "0.99")}
             if np.isfinite(scores).any() else {}, "reference_errors": ref_errors[:20]}
    notes = (f"kNN (k={calib.get('k')}) distance in robust-standardised global-feature space; threshold "
             f"{threshold:.3f} ({calib.get('method')})")
    if reference and mode != "declared_reference":
        notes += (f"; the declared reference was not used: only {len(ref_ids)} of {len(reference)} reference images "
                  f"were decodable (at least {p.min_reference} needed), so the pooled contributed data was used")
    out = DetectorOutput(NAME, findings, stats, {**p.as_dict(), "mode": mode, "threshold": threshold}, notes=notes)
    return OODAnalysis(out, scores, float(threshold), flagged, cstats, mode, len(ref_ids), ref_errors)


def _finding(corpus: Corpus, i: int, f: np.ndarray, score: float, threshold: float, center: np.ndarray | None,
             scale: np.ndarray | None, mode: str, calib: dict, nn: int | None,
             reference: Sequence[tuple[str, Path]] | None, ref_ids: list[str], reference_name: str | None,
             store: ArtifactStore, namespace: str, max_pixels: int, max_side: int, p: OODParams) -> Finding:
    rec = corpus.items[i].record
    z = (f - center) / scale if center is not None and scale is not None else np.zeros_like(f)
    zc = np.clip(z, -p.z_clip, p.z_clip)  # the contribution each feature can make to the score is capped
    top = np.lexsort((np.arange(len(zc)), -np.abs(z), -np.abs(zc)))[:4]
    ref_word = "reference median" if mode == "declared_reference" else "pooled median"
    dev = [f"{GLOBAL_FEATURE_NAMES[t]} ({GLOBAL_FEATURE_GROUPS[GLOBAL_FEATURE_NAMES[t]]}) {float(f[t]):.3f} vs "
           f"{ref_word} {float(center[t]) if center is not None else float('nan'):.3f}" for t in top]
    ratio = score / threshold if threshold > 0 else float("inf")
    if mode == "declared_reference":
        comp = f"the declared reference '{reference_name or 'reference'}'"
        unlike = "the declared operating distribution"
    elif mode == "pooled_other_contributors":
        comp = "images from the other contributors"
        unlike = ("the images supplied by the other contributors (no usable declared reference, so the pooled "
                  "data stands in for the operating distribution)")
    else:
        comp = "the other images of this single source"
        unlike = "the rest of the collection (single source, no usable declared reference)"
    reason = (f"Mean distance to the {calib.get('k')} nearest images of {comp} is {score:.2f}, above the calibrated "
              f"threshold {threshold:.2f} ({ratio:.1f}x). Threshold: {calib.get('method')}. Most deviating features: "
              f"{'; '.join(dev)}. The image does not resemble {unlike} (possible wrong theatre/sensor, corrupted "
              "capture or inserted foreign content); training on it can degrade or bias the model. This is a "
              "suitability signal, not proof of an attack.")
    ev: list[Evidence] = [Evidence(kind="image", title="Out-of-distribution image", assets=[image_asset(corpus, i)],
                                   data=image_data(corpus, i)),
                          Evidence(kind="metric", title="OOD score vs calibrated threshold",
                                   data={"items": [{"name": "kNN distance", "value": round(score, 4),
                                                    "reference": round(threshold, 4)},
                                                   *[{"name": GLOBAL_FEATURE_NAMES[t], "value": round(float(f[t]), 4),
                                                      "reference": round(float(center[t]), 4) if center is not None else None}
                                                     for t in top]]})]
    if nn is not None and reference is not None and 0 <= nn < len(ref_ids):
        ref_map = dict(reference)
        rid = ref_ids[nn]
        try:
            rimg = load_rgb(ref_map[rid], max_pixels=max_pixels, max_side=max_side)
            if max(rimg.shape[:2]) > 256:
                s = 256 / max(rimg.shape[:2])
                rimg = np.asarray(Image.fromarray(rimg).resize((max(1, int(rimg.shape[1] * s)),
                                                                max(1, int(rimg.shape[0] * s))), Image.BOX))
            uri = store.put_png(namespace, f"ref-{image_key(rid)}.png", rimg)
            ev.append(Evidence(kind="image_pair", title="Image vs its nearest reference image",
                               assets=[image_asset(corpus, i),
                                       AssetRef(kind="reference_input", id=rid, label=rid, uri=uri)],
                               data={"left": image_data(corpus, i),
                                     "right": {"image_uri": uri, "image_id": rid, "width": int(rimg.shape[1]),
                                               "height": int(rimg.shape[0]), "annotations": [], "regions": []},
                                     "caption": "Left: contributed image. Right: most similar image of the declared "
                                                "clean reference (still far away)."}))
        except (ImageLoadError, OSError, KeyError):
            pass
    conf = float(np.clip(0.55 + 0.25 * (ratio - 1.0), 0.55, 0.95))
    meas = [m("ood_score", score, threshold, ">", description=f"mean {calib.get('k')}-NN distance ({mode})"),
            m("score_to_threshold", ratio, 1.0, ">"),
            m("calibration", str(calib.get("method")))]
    return make_finding(finding_id("dataset.ood", rec.image_id), "dataset.ood",
                        f"Out-of-distribution image from {rec.contributor} ({ratio:.1f}x threshold)", reason,
                        [image_asset(corpus, i)], "medium", conf, meas, ev, tags=["ood", mode])
