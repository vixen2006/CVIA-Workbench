"""Shared building blocks for the dataset-integrity detectors.

* :class:`Corpus` — every contributed image decoded **once** (bounded decode through
  :func:`cvia.core.imageio.load_rgb`) and held as ``uint8`` at a *working resolution* that keeps the whole
  decoded corpus inside a fixed memory budget. Detectors work in working-resolution coordinates and convert
  back to original image pixels (``Corpus.to_original``) whenever they emit evidence.
* Exact statistics without SciPy: binomial upper-tail probability in log space, robust (median / MAD)
  standardisation, chunked k-nearest-neighbour search with bounded memory.
* Evidence helpers that build the ``image`` evidence payload documented in :mod:`cvia.core.schemas`.

Nothing here knows anything about a particular scenario, contributor, file name or trigger.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cvia.core.dataset_model import Annotation, Dataset, ImageRecord
from cvia.core.findings import default_disposition
from cvia.core.hashing import sha256_file, sha256_pixels
from cvia.core.imageio import ImageLoadError, load_rgb
from cvia.core.schemas import (
    AssetRef,
    Evidence,
    Finding,
    Measurement,
    RiskImpact,
    Severity,
    Status,
)
from cvia.core.uris import audit_image_uri

DETECTOR_VERSION = "1.0"

ProgressFn = Callable[[str, float], None]


# ----------------------------------------------------------------------------------------------- statistics


def _log_binom_pmf(j: int, n: int, logp: float, log1mp: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * logp + (n - j) * log1mp


def binom_sf(k: int, n: int, p: float) -> float:
    """Exact binomial upper tail ``P(X >= k)`` for ``X ~ Binomial(n, p)`` (log-space summation).

    Terms are summed from ``j = k`` upwards; after the mode the terms decrease geometrically and summation
    stops once they fall below 1e-18 of the running maximum, so the cost is O(n) at worst.
    """
    if k <= 0:
        return 1.0
    if n <= 0 or k > n:
        return 0.0
    p = float(p)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    logp, log1mp = math.log(p), math.log1p(-p)
    mode = (n + 1) * p
    terms: list[float] = []
    best = -math.inf
    for j in range(k, n + 1):
        t = _log_binom_pmf(j, n, logp, log1mp)
        terms.append(t)
        best = max(best, t)
        if j > mode and t < best - 41.4:  # e^-41.4 ~ 1e-18
            break
    total = sum(math.exp(t - best) for t in terms)
    return float(min(1.0, math.exp(best) * total))


def smoothed_rate(k: int, n: int, prior: float = 0.5) -> float:
    """Jeffreys-smoothed rate ``(k + 0.5) / (n + 1)`` — never exactly 0 or 1 (keeps tail tests finite)."""
    return (k + prior) / (n + 2 * prior)


def neg_log10(p: float) -> float:
    return float(-math.log10(max(p, 1e-300)))


def significance(p: float, lo: float = 1.0, hi: float = 4.0) -> float:
    """Map a p-value to [0, 1]: 0 at ``p >= 10^-lo``, 1 at ``p <= 10^-hi``, linear in ``-log10 p`` between."""
    return float(np.clip((neg_log10(p) - lo) / (hi - lo), 0.0, 1.0))


def enrichment_test(k_c: int, n_c: int, k_o: int, n_o: int) -> dict[str, float]:
    """One-sided binomial enrichment of a contributor's count versus the pooled rate of the other contributors.

    ``p0`` is the Jeffreys-smoothed rate of the others; the p-value is ``P(X >= k_c)``, ``X ~ Bin(n_c, p0)``.
    Returns the rates, the excess rate and the p-value (all plain floats for ``RiskComponent.stats``).
    """
    p0 = smoothed_rate(k_o, n_o)
    rate_c = k_c / n_c if n_c else 0.0
    rate_o = k_o / n_o if n_o else 0.0
    p = binom_sf(k_c, n_c, p0) if n_c else 1.0
    return {"count": int(k_c), "n": int(n_c), "rate": float(rate_c), "others_count": int(k_o),
            "others_n": int(n_o), "others_rate": float(rate_o), "null_rate": float(p0),
            "excess_rate": float(rate_c - rate_o), "p_value": float(p)}


def robust_center_scale(X: np.ndarray, rel_floor: float = 0.25, abs_floor: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Per-column median and a floored robust scale ``max(1.4826 * MAD, rel_floor * std, abs_floor)``.

    The floors keep near-constant features (e.g. an empty histogram bin) from exploding into huge z-scores.
    """
    X = np.asarray(X, np.float64)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826
    sd = X.std(axis=0)
    scale = np.maximum(np.maximum(mad, rel_floor * sd), abs_floor)
    return med.astype(np.float32), scale.astype(np.float32)


def standardize(X: np.ndarray, center: np.ndarray, scale: np.ndarray, clip: float) -> np.ndarray:
    return np.clip((np.asarray(X, np.float32) - center) / scale, -clip, clip).astype(np.float32)


def knn_search(Q: np.ndarray, R: np.ndarray, k: int, exclude: Callable[[np.ndarray], np.ndarray] | None = None,
               chunk: int | None = None, block_mb: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean k-nearest neighbours of each row of ``Q`` among rows of ``R`` (blocked, bounded memory).

    ``exclude(rows)`` returns a boolean ``(len(rows), len(R))`` mask of forbidden pairs for query indices
    ``rows`` (e.g. same contributor). Returns ``(indices, distances)`` of shape ``(len(Q), k)``; missing
    neighbours are ``-1`` / ``inf``. The query block size keeps one float64 distance block within
    ``block_mb``; the k smallest are selected with ``argpartition`` and ordered by (distance, index). The result
    is exact; exact ties at the k-th distance are resolved deterministically.
    """
    Q = np.asarray(Q, np.float32)
    R = np.asarray(R, np.float32)
    nq, nr = len(Q), len(R)
    idx = np.full((nq, k), -1, np.int64)
    dist = np.full((nq, k), np.inf, np.float32)
    if nq == 0 or nr == 0 or k <= 0:
        return idx, dist
    if chunk is None:
        chunk = int(max(8, min(1024, block_mb * 1024 * 1024 // (8 * nr))))
    rn = (R.astype(np.float64) ** 2).sum(1)
    Rt = R.T.astype(np.float64)
    kk = min(k, nr)
    for s in range(0, nq, chunk):
        rows = np.arange(s, min(s + chunk, nq))
        q = Q[rows].astype(np.float64)
        d2 = (q ** 2).sum(1)[:, None] + rn[None, :] - 2.0 * (q @ Rt)
        np.maximum(d2, 0.0, out=d2)
        if exclude is not None:
            d2[exclude(rows)] = np.inf
        if kk < nr:
            cand = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
        else:
            cand = np.broadcast_to(np.arange(nr), (len(rows), nr)).copy()
        cd = np.take_along_axis(d2, cand, axis=1)
        sub = np.lexsort((cand, cd), axis=1)  # primary: distance, secondary: index
        order = np.take_along_axis(cand, sub, axis=1)
        dd = np.take_along_axis(d2, order, axis=1)
        valid = np.isfinite(dd)
        idx[rows, :kk] = np.where(valid, order, -1)
        dist[rows, :kk] = np.where(valid, np.sqrt(dd), np.inf).astype(np.float32)
    return idx, dist


# ----------------------------------------------------------------------------------------------- corpus


@dataclass
class CorpusImage:
    index: int
    record: ImageRecord
    pixels: np.ndarray | None  # working-resolution HxWx3 uint8 (None if undecodable)
    scale: float  # working / original (1.0 = full resolution)
    orig_size: tuple[int, int] | None  # (width, height) of the decoded original
    file_sha256: str | None
    pixel_sha256: str | None  # digest of the *full-resolution* decoded pixels
    error: str | None = None
    error_code: str | None = None

    @property
    def ok(self) -> bool:
        return self.pixels is not None


@dataclass
class Corpus:
    """All contributed images, decoded once. Index ``i`` corresponds to ``dataset.images[i]``."""

    dataset: Dataset
    items: list[CorpusImage]
    working_max_side: int
    memory_budget_bytes: int
    audit_id: str
    contributors: list[str] = field(default_factory=list)
    max_pixels: int = 40 * 1024 * 1024  # decode limits (re-used when an evidence crop needs full resolution)
    max_side: int = 8192

    def __post_init__(self) -> None:
        self.contributors = sorted({it.record.contributor for it in self.items})

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def decoded_bytes(self) -> int:
        """Bytes held by the decoded working-resolution pixels."""
        return int(sum(it.pixels.nbytes for it in self.items if it.pixels is not None))

    @property
    def budget_exceeded(self) -> bool:
        """True when the ``min_working_side`` floor forced the decoded corpus above its memory budget."""
        return self.decoded_bytes > self.memory_budget_bytes

    def contributor_of(self) -> np.ndarray:
        return np.asarray([it.record.contributor for it in self.items], dtype=object)

    def image_counts(self) -> dict[str, int]:
        out = {c: 0 for c in self.contributors}
        for it in self.items:
            out[it.record.contributor] += 1
        return out

    def annotation_counts(self) -> dict[str, int]:
        out = {c: 0 for c in self.contributors}
        for it in self.items:
            out[it.record.contributor] += len(it.record.annotations)
        return out

    def uri(self, i: int) -> str:
        return audit_image_uri(self.audit_id, self.items[i].record.image_id)

    def to_working(self, i: int, bbox: Sequence[float]) -> tuple[float, float, float, float]:
        s = self.items[i].scale
        x, y, w, h = bbox
        return (x * s, y * s, w * s, h * s)

    def to_original(self, i: int, bbox: Sequence[float]) -> list[float]:
        s = self.items[i].scale or 1.0
        return [round(float(v) / s, 2) for v in bbox]

    def size(self, i: int) -> tuple[int | None, int | None]:
        it = self.items[i]
        if it.orig_size is not None:
            return it.orig_size
        return it.record.width, it.record.height

    def full_resolution(self, i: int) -> np.ndarray | None:
        """Re-decode one image at full resolution (used only for small evidence crops when downscaled)."""
        it = self.items[i]
        if it.pixels is None:
            return None
        if it.scale >= 1.0:
            return it.pixels
        try:
            return load_rgb(it.record.path, max_pixels=self.max_pixels, max_side=self.max_side)  # type: ignore[arg-type]
        except (ImageLoadError, OSError):
            return None


def working_side_for(n_images: int, max_side: int, min_side: int, budget_bytes: int) -> int:
    """Largest working side such that ``n_images`` RGB uint8 images of that side fit in ``budget_bytes``.

    The side never drops below ``min_side`` (analysis below that resolution is meaningless), so for very large
    collections the decoded corpus can exceed the budget; :func:`build_corpus` records this in
    ``Corpus.budget_exceeded`` and the audit reports it.
    """
    if n_images <= 0:
        return max_side
    per = budget_bytes / n_images
    side = math.floor(math.sqrt(per / 3.0))
    return int(max(min_side, min(max_side, side)))


def scrub_path(message: str, path: str | Path | None) -> str:
    """Remove the absolute on-disk location of ``path`` from an error message (keep only the file name).

    Error texts end up in findings that are shown to users and exported; they must not disclose server paths
    (and must not make results depend on where a dataset happens to be stored).
    """
    if path is None:
        return message

    def forms(q: Path) -> list[str]:
        s = str(q)
        return sorted({s, q.as_posix(), s.replace("\\", "\\\\")}, key=len, reverse=True)

    p = Path(path)
    out = message
    for v in forms(p):  # the full path (also in repr form, e.g. inside an OSError message) -> file name
        out = out.replace(v, p.name)
    for v in forms(p.parent):  # any remaining mention of the containing directory
        if len(v) > 3:
            out = out.replace(v, "<dir>")
    return out


def build_corpus(dataset: Dataset, audit_id: str, max_pixels: int, max_side: int, working_max_side: int,
                 min_working_side: int, memory_budget_bytes: int, progress: ProgressFn | None = None) -> Corpus:
    side = working_side_for(len(dataset.images), working_max_side, min_working_side, memory_budget_bytes)
    items: list[CorpusImage] = []
    n = len(dataset.images)
    for i, rec in enumerate(dataset.images):
        if progress is not None and (i % 16 == 0 or i == n - 1):
            progress("decode", (i + 1) / max(n, 1))
        fsha = rec.extra.get("sha256") if isinstance(rec.extra, dict) else None
        if rec.path is None or not rec.readable:
            items.append(CorpusImage(i, rec, None, 1.0, None, fsha, None,
                                     error="image file missing or rejected by the loader", error_code="unreadable"))
            continue
        try:
            if fsha is None:
                fsha = sha256_file(rec.path)
            full = load_rgb(rec.path, max_pixels=max_pixels, max_side=max_side)
        except ImageLoadError as e:
            items.append(CorpusImage(i, rec, None, 1.0, None, fsha, None, error=scrub_path(str(e), rec.path),
                                     error_code=e.code))
            continue
        except OSError as e:
            items.append(CorpusImage(i, rec, None, 1.0, None, fsha, None, error=scrub_path(str(e), rec.path),
                                     error_code="io_error"))
            continue
        h, w = full.shape[:2]
        psha = sha256_pixels(full)
        scale = min(1.0, side / float(max(h, w)))
        if scale < 1.0:
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            work = np.asarray(Image.fromarray(full).resize((nw, nh), Image.BOX), dtype=np.uint8)
            scale = nw / float(w)
        else:
            work = full
        del full
        items.append(CorpusImage(i, rec, np.ascontiguousarray(work), float(scale), (int(w), int(h)), fsha, psha))
    return Corpus(dataset=dataset, items=items, working_max_side=side, memory_budget_bytes=memory_budget_bytes,
                  audit_id=audit_id, max_pixels=max_pixels, max_side=max_side)


# ----------------------------------------------------------------------------------------------- evidence


def image_asset(corpus: Corpus, i: int) -> AssetRef:
    rec = corpus.items[i].record
    return AssetRef(kind="image", id=rec.image_id, label=rec.file_name, contributor=rec.contributor, uri=corpus.uri(i))


def annotation_asset(corpus: Corpus, i: int, ann: Annotation) -> AssetRef:
    rec = corpus.items[i].record
    return AssetRef(kind="annotation", id=ann.ann_id, label=f"{ann.label} in {rec.file_name}",
                    contributor=rec.contributor, uri=corpus.uri(i))


def contributor_asset(contributor: str) -> AssetRef:
    return AssetRef(kind="contributor", id=contributor, label=contributor, contributor=contributor)


def image_data(corpus: Corpus, i: int, highlight: dict[str, str] | None = None,
               regions: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """``image`` evidence payload: all annotations (original pixels); ``highlight`` maps ann_id -> note."""
    rec = corpus.items[i].record
    w, h = corpus.size(i)
    highlight = highlight or {}
    anns = [{"bbox": [round(float(v), 2) for v in a.bbox], "label": a.label, "highlight": a.ann_id in highlight,
             "note": highlight.get(a.ann_id, "")} for a in rec.annotations]
    return {"image_uri": corpus.uri(i), "image_id": rec.image_id, "contributor": rec.contributor,
            "width": w, "height": h, "annotations": anns, "regions": list(regions)}


def image_evidence(corpus: Corpus, i: int, title: str, description: str = "",
                   highlight: dict[str, str] | None = None, regions: Iterable[dict[str, Any]] = ()) -> Evidence:
    return Evidence(kind="image", title=title, description=description, assets=[image_asset(corpus, i)],
                    data=image_data(corpus, i, highlight, regions))


def table_evidence(title: str, columns: list[str], rows: list[list[Any]], description: str = "") -> Evidence:
    return Evidence(kind="table", title=title, description=description, data={"columns": columns, "rows": rows})


def sig6(x: float) -> float:
    """Round to 6 significant digits (keeps tiny p-values such as 1.2e-16 instead of rounding them to 0)."""
    x = float(x)
    return float(f"{x:.6g}") if math.isfinite(x) else x


def m(name: str, value: Any, threshold: Any = None, comparator: str | None = None, unit: str | None = None,
      description: str = "") -> Measurement:
    """Measurement shorthand; numpy scalars are converted and floats rounded to 6 significant digits."""
    if isinstance(value, (np.floating, float)):
        value = sig6(value)
    elif isinstance(value, np.integer):
        value = int(value)
    if isinstance(threshold, (np.floating, float)):
        threshold = sig6(threshold)
    elif isinstance(threshold, np.integer):
        threshold = int(threshold)
    return Measurement(name=name, value=value, threshold=threshold, comparator=comparator, unit=unit,  # type: ignore[arg-type]
                       description=description)


def make_finding(fid: str, detector: str, title: str, reason: str, assets: list[AssetRef], severity: str,
                 confidence: float, measurements: list[Measurement] | None = None,
                 evidence: list[Evidence] | None = None, tags: list[str] | None = None,
                 related: list[str] | None = None, status: str = "computed") -> Finding:
    confidence = float(np.clip(confidence, 0.0, 1.0))
    return Finding(id=fid, capability="dataset", detector=detector, detector_version=DETECTOR_VERSION, title=title,
                   reason=reason, assets=assets, measurements=measurements or [], evidence=evidence or [],
                   severity=Severity(severity), confidence=round(confidence, 4),
                   disposition=default_disposition(severity, confidence), status=Status(status),
                   access_required="data", tags=tags or [], related=related or [])


def with_risk_impact(f: Finding, impacts: list[RiskImpact]) -> Finding:
    return f.model_copy(update={"risk_impact": impacts})


@dataclass
class DetectorOutput:
    """What every detector returns to the orchestrator (the audit records a ``DetectorRun`` from it)."""

    name: str
    findings: list[Finding]
    stats: dict[str, Any]
    parameters: dict[str, Any]
    notes: str = ""
    status: str = "computed"


def fmt_p(p: float) -> str:
    if p <= 1e-300:
        return "< 1e-300"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"
