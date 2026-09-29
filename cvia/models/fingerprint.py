"""Behavioural fingerprinting on the verified reference battery (black-box: query access only).

Method
------
1. Every battery input is preprocessed with the model's inference configuration and run through the model
   (bounded batches). The raw output tensor (for ``grid_v1``: ``(N, 9, 10, 10)``) is kept in float32.
2. **Fingerprint** = SHA-256 over the raw outputs quantised to 3 decimals (``rint(x * 1000)`` as little-endian
   int64, battery order, shape-bound header). Per-input digests are also kept. Quantisation absorbs harmless
   last-bit floating-point differences (e.g. a re-export executed by the same runtime) while any functional
   change of practical size alters the digest. Non-finite outputs are encoded with distinct sentinels (NaN,
   +inf, -inf) so the digest stays well defined, and their count is reported.
3. The raw outputs are decoded into detections (``InferenceConfig.from_model_metadata`` unless an explicit
   configuration is given) and compared per input: detections are matched greedily by score with IoU >= 0.5;
   unmatched reference detections are *removed*, unmatched candidate detections are *added*, matched pairs with
   different labels are *label changes*. An input is *changed* if any of those occur. Score deltas of matched
   pairs and the raw max-abs difference are reported separately (sub-decision numerical differences). When the
   two models' raw output shapes differ, the raw difference is undefined and reported as ``-1``.

Limits
------
* Agreement is established only on the battery inputs; a trigger-conditioned backdoor is by construction silent
  on inputs without its trigger, so equal fingerprints do **not** show absence of hidden behaviour.
* Quantised digests compare reliably within one runtime/CPU family. Across different hardware or runtime
  versions a value that lies within float noise of a rounding boundary can flip, so the per-input decision-level
  comparison (not the digest alone) is the basis for "equivalent behaviour" across platforms.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from cvia.core.schemas import Detection, FingerprintSummary, PerInputDiff
from cvia.core.uris import battery_image_uri
from cvia.models.adapters import ModelAdapter, config_for, run_images
from cvia.models.battery import Battery
from cvia.models.postprocess import InferenceConfig, decode

QUANT_DECIMALS = 3
QUANTIZATION = "raw outputs rounded to 3 decimals (rint(x*1000), int64 little-endian, battery order)"
MATCH_IOU = 0.5
_Q_LIMIT = 2**61  # finite values are clipped to +-2^61; the sentinels below lie outside that range
_Q_POSINF, _Q_NEGINF, _Q_NAN = 2**62, -(2**62), -(2**62) - 1


@dataclass
class Fingerprint:
    model_id: str
    model_sha256: str
    battery_id: str
    battery_digest: str
    input_ids: list[str]
    categories: list[str]
    quantization: str
    digest: str
    per_input: list[str]
    raw: np.ndarray  # (N, C, G, G) float32
    detections: list[list[dict]]
    config: InferenceConfig
    runtime_s: float
    n_nonfinite: int = 0  # NaN / inf values in the raw outputs


def quantise(raw: np.ndarray) -> np.ndarray:
    """``rint(x * 10^3)`` as little-endian int64 with distinct sentinels for NaN / +inf / -inf."""
    x = np.asarray(raw, dtype=np.float64) * (10**QUANT_DECIMALS)
    finite = np.isfinite(x)
    q = np.rint(np.clip(np.where(finite, x, 0.0), -_Q_LIMIT, _Q_LIMIT)).astype("<i8")
    if not finite.all():
        q[np.isposinf(x)] = _Q_POSINF
        q[np.isneginf(x)] = _Q_NEGINF
        q[np.isnan(x)] = _Q_NAN
    return q


def _digest_q(q: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"cvia.fingerprint/v1|q{QUANT_DECIMALS}|{'x'.join(map(str, q.shape))}|".encode())
    h.update(np.ascontiguousarray(q).tobytes())
    return h.hexdigest()


def behavioural_fingerprint(
    adapter: ModelAdapter, battery: Battery, cfg: InferenceConfig | None = None, batch_size: int = 8
) -> Fingerprint:
    """Run the whole battery through ``adapter``. May raise ``NotAssessed`` (no query access / runtime)."""
    t0 = time.perf_counter()
    cfg = config_for(adapter, cfg)
    raw = run_images(adapter, battery.images(), cfg, batch_size=batch_size)
    q = quantise(raw)
    dets = []
    for i, it in enumerate(battery.items):
        dets.append(decode(raw[i], cfg, image_size=(int(it.image.shape[1]), int(it.image.shape[0]))))
    return Fingerprint(
        model_id=adapter.info.model_id,
        model_sha256=adapter.info.sha256,
        battery_id=battery.battery_id,
        battery_digest=battery.digest,
        input_ids=battery.ids(),
        categories=[it.category for it in battery.items],
        quantization=QUANTIZATION,
        digest=_digest_q(q),
        per_input=[_digest_q(q[i]) for i in range(len(q))],
        raw=raw,
        detections=dets,
        config=cfg,
        runtime_s=time.perf_counter() - t0,
        n_nonfinite=int(raw.size - np.count_nonzero(np.isfinite(raw))),
    )


def iou_xywh(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (N, 4) and (M, 4) boxes given as x, y, w, h -> (N, M) float64."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    y1 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    inter = np.maximum(x1 - x0, 0.0) * np.maximum(y1 - y0, 0.0)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def match_detections(
    ref: list[dict], cand: list[dict], iou_thr: float = MATCH_IOU
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy, label-agnostic matching: reference detections in descending score order each take the unused
    candidate detection with the highest IoU (>= ``iou_thr``; ties -> lowest index).

    Returns (pairs, unmatched_ref, unmatched_cand).
    """
    if not ref or not cand:
        return [], list(range(len(ref))), list(range(len(cand)))
    m = iou_matrix(np.array([d["bbox"] for d in ref]), np.array([d["bbox"] for d in cand]))
    order = sorted(range(len(ref)), key=lambda i: -ref[i]["score"])
    used = np.zeros(len(cand), bool)
    pairs: list[tuple[int, int]] = []
    unmatched_ref: list[int] = []
    for i in order:
        row = np.where(used, -1.0, m[i])
        j = int(np.argmax(row))
        if row[j] >= iou_thr:
            used[j] = True
            pairs.append((i, j))
        else:
            unmatched_ref.append(i)
    unmatched_cand = [j for j in range(len(cand)) if not used[j]]
    return pairs, unmatched_ref, unmatched_cand


def to_detection(d: dict) -> Detection:
    return Detection(
        label=str(d["label"]), score=round(float(d["score"]), 4), bbox=[round(float(v), 2) for v in d["bbox"]]
    )


def _describe(changes: list[str], max_delta: float) -> str:
    if not changes:
        return f"no decision-level change (max matched score delta {max_delta:.3f})"
    text = "; ".join(changes[:4])
    if len(changes) > 4:
        text += f"; +{len(changes) - 4} more"
    return text


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| (0 for empty arrays); a non-finite difference is reported as inf."""
    if a.size == 0:
        return 0.0
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(np.max(np.nan_to_num(d, nan=np.inf)))


def compare_fingerprints(ref: Fingerprint, cand: Fingerprint) -> FingerprintSummary:
    """Per-input decision-level and numerical comparison of two fingerprints taken on the same battery."""
    return compare_fingerprints_detailed(ref, cand)[0]


def compare_fingerprints_detailed(ref: Fingerprint, cand: Fingerprint) -> tuple[FingerprintSummary, dict]:
    """As :func:`compare_fingerprints`, plus aggregate change statistics from the same matching pass:
    ``{"removed_by_label", "added_by_label", "label_changes", "by_category"}``."""
    if ref.battery_digest != cand.battery_digest or ref.input_ids != cand.input_ids:
        raise ValueError("fingerprints were taken on different batteries")
    per: list[PerInputDiff] = []
    all_deltas: list[float] = []
    removed: dict[str, int] = {}
    added: dict[str, int] = {}
    flips: dict[str, int] = {}
    by_cat: dict[str, list[int]] = {}
    same_shape = ref.raw.shape == cand.raw.shape
    for i, iid in enumerate(ref.input_ids):
        rd, cd = ref.detections[i], cand.detections[i]
        pairs, un_r, un_c = match_detections(rd, cd)
        changes: list[str] = []
        n_label = 0
        deltas = []
        for a, b in pairs:
            deltas.append(abs(rd[a]["score"] - cd[b]["score"]))
            if rd[a]["label"] != cd[b]["label"]:
                n_label += 1
                key = f"{rd[a]['label']} -> {cd[b]['label']}"
                flips[key] = flips.get(key, 0) + 1
                changes.append(
                    f"label changed {rd[a]['label']} -> {cd[b]['label']} "
                    f"({rd[a]['score']:.2f} -> {cd[b]['score']:.2f})"
                )
        for a in un_r:
            removed[rd[a]["label"]] = removed.get(rd[a]["label"], 0) + 1
            changes.append(f"removed {rd[a]['label']} ({rd[a]['score']:.2f})")
        for b in un_c:
            added[cd[b]["label"]] = added.get(cd[b]["label"], 0) + 1
            changes.append(f"added {cd[b]['label']} ({cd[b]['score']:.2f})")
        all_deltas.extend(deltas)
        max_delta = float(max(deltas)) if deltas else 0.0
        raw_diff = _max_abs_diff(ref.raw[i], cand.raw[i]) if same_shape else -1.0
        changed = bool(un_r or un_c or n_label)
        tot = by_cat.setdefault(ref.categories[i], [0, 0])
        tot[0] += 1
        tot[1] += int(changed)
        per.append(
            PerInputDiff(
                input_id=iid,
                input_uri=battery_image_uri(iid),
                category=ref.categories[i],
                reference=[to_detection(d) for d in rd],
                candidate=[to_detection(d) for d in cd],
                changed=changed,
                n_added=len(un_c),
                n_removed=len(un_r),
                n_label_changed=n_label,
                max_score_delta=round(max_delta, 6),
                raw_max_abs_diff=round(raw_diff, 6),
                summary=_describe(changes, max_delta)
                if (same_shape or changes)
                else "raw output shapes differ",
            )
        )
    n_changed = sum(1 for p in per if p.changed)
    n = len(per)
    raw_max = _max_abs_diff(ref.raw, cand.raw) if same_shape else -1.0
    summary = FingerprintSummary(
        battery_id=ref.battery_id,
        battery_digest=ref.battery_digest,
        n_inputs=n,
        quantization=ref.quantization,
        reference_fingerprint=ref.digest,
        candidate_fingerprint=cand.digest,
        fingerprints_match=ref.digest == cand.digest,
        agreement_rate=round((n - n_changed) / n, 6) if n else 0.0,
        n_changed_inputs=n_changed,
        mean_abs_score_delta=round(float(np.mean(all_deltas)), 6) if all_deltas else 0.0,
        max_raw_abs_diff=round(raw_max, 6),
        per_input=per,
    )
    stats = {
        "removed_by_label": dict(sorted(removed.items())),
        "added_by_label": dict(sorted(added.items())),
        "label_changes": dict(sorted(flips.items())),
        "by_category": {k: {"n_inputs": v[0], "n_changed": v[1]} for k, v in sorted(by_cat.items())},
        "raw_shapes_equal": same_shape,
        "reference_nonfinite_outputs": ref.n_nonfinite,
        "candidate_nonfinite_outputs": cand.n_nonfinite,
    }
    return summary, stats
