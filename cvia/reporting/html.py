"""Self-contained, print-friendly HTML rendering of an :class:`~cvia.core.schemas.AssuranceReport`.

The output is one HTML file a reviewer can open offline: inline CSS with a system font stack, no scripts, no
external stylesheets, fonts or images. Evidence images are embedded as ``data:`` URIs only when the caller
supplies their bytes in ``inline_images`` (keyed by the evidence URI used in the report, e.g.
``/api/audits/<id>/images/<key>``); otherwise the URI is shown as text. Embedded bytes are type-sniffed
(PNG, JPEG, GIF, WebP only) and bounded per image (:data:`MAX_INLINE_IMAGE_BYTES`) and in total
(:data:`MAX_INLINE_TOTAL_BYTES`, charged for every place an image is shown, because an image shown twice is
embedded twice), so the page size stays bounded; images beyond the budget fall back to their URI.

All dynamic text is escaped by Jinja autoescaping; the renderer pre-formats numbers and flattens evidence
``data`` (whose shape follows the conventions in :mod:`cvia.core.schemas`) into a fixed view model, tolerating
missing or unexpected keys rather than failing the whole report. ``chart`` evidence is drawn as horizontal bars:
for ``type="bar"`` the threshold applies to the bar values; for ``type="hist"`` the labels are bin positions,
the bars are counts and the threshold (and any ``observed`` value) lies on the bin axis, so bins at or beyond
the threshold are highlighted instead of comparing counts with it. Large tables, long texts and long evidence
lists are truncated in the HTML with an explicit note; ``report.json`` always carries the complete data.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from jinja2 import Environment, StrictUndefined

from cvia.core.schemas import (
    SEVERITY_ORDER,
    AssuranceReport,
    Evidence,
    Finding,
)
from cvia.reporting.coverage import coverage_counts
from cvia.reporting.template import REPORT_TEMPLATE

__all__ = ["MAX_INLINE_IMAGE_BYTES", "MAX_INLINE_TOTAL_BYTES", "evidence_uris", "render_html"]

MAX_INLINE_IMAGE_BYTES = 2 * 1024 * 1024
MAX_INLINE_TOTAL_BYTES = 8 * 1024 * 1024  # raw image bytes over all embeddings (~10.7 MB of base64 text)
MAX_FULL_FINDINGS = 150
MAX_EVIDENCE_PER_FINDING = 16
MAX_TEXT_CHARS = 20_000
MAX_TABLE_ROWS = 50
MAX_CHART_BARS = 40
MAX_ASSETS_SHOWN = 12
MAX_RECORD_ROWS = 300
MAX_AUDIT_ROWS = 300
MAX_DIFF_ROWS = 30
MAX_TENSOR_ROWS = 40
MAX_DUP_ROWS = 40

_CAPABILITY_TITLES = {
    "dataset": "Dataset findings",
    "model": "Model findings",
    "provenance": "Provenance findings",
    "shift": "Distribution-shift findings",
    "system": "System findings",
}
_COMPONENT_COLORS = {
    "repeated_pattern": "#b3261e",
    "label_consistency": "#d4691e",
    "near_duplicates": "#b58a00",
    "ood": "#6a3fb5",
    "structural": "#5b6674",
}
_FALLBACK_COLORS = ["#1f6f8b", "#2e7d32", "#8e24aa", "#6d4c41", "#00838f", "#9e9d24"]
_VERDICT_CLASS = {
    "no_material_shift": "d-accept",
    "environmental_drift": "d-review",
    "unexplained_shift": "d-review",
    "manipulation_indicators": "d-quarantine",
}


# ------------------------------------------------------------------------------------------------ formatting


def fmt(x: Any, sig: int = 4) -> str:
    """Human-readable scalar: floats to ``sig`` significant digits, ints as-is, bools yes/no, None n/a."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        if x == 0:
            return "0"
        if 1e-3 <= abs(x) < 1e6:
            return f"{x:.{sig}g}"
        return f"{x:.{max(sig - 1, 1)}e}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v, sig) for v in x) + "]"
    if isinstance(x, Mapping):
        return json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)
    return str(x)


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def _clamp_pct(x: float) -> str:
    """CSS percentage string in [0, 100] (always a plain number: safe inside a style attribute)."""
    if not math.isfinite(x):
        x = 0.0
    return f"{min(max(x, 0.0), 100.0):.2f}"


def _pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, default=str)


def _clip(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} further characters omitted here; see report.json]"


def _as_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _with_unit(x: float, unit: str) -> str:
    return f"{fmt(x)} {unit}".strip()


def _chart_view(d: Mapping[str, Any]) -> dict[str, Any]:
    """Bars for ``chart`` evidence; see the module docstring for the ``bar`` / ``hist`` semantics."""
    ctype = str(d.get("type") or "bar")
    labels = list(d.get("labels") or [])
    values = list(d.get("values") or [])
    nums = [_as_float(v) for v in values]
    thr = _as_float(d.get("threshold"))
    unit = str(d.get("unit") or "")
    finite = [abs(v) for v in nums if v is not None]
    notes: list[str] = []
    bars: list[dict[str, Any]] = []

    def label_text(i: int) -> str:
        if i >= len(labels):
            return str(i)
        lab = labels[i]
        return fmt(lab) if _as_float(lab) is not None else str(lab)

    if ctype == "hist":
        edges = [_as_float(e) for e in (d.get("bin_edges") or [])]
        use_edges = len(edges) == len(values) + 1 and all(e is not None for e in edges)
        scale = max(finite + [1e-12])
        for i, v in enumerate(nums[:MAX_CHART_BARS]):
            if thr is None:
                beyond = False
            elif use_edges:
                beyond = edges[i + 1] > thr  # the bin holds values beyond the threshold
            else:
                centre = _as_float(labels[i]) if i < len(labels) else None
                beyond = centre is not None and centre >= thr
            bars.append(
                {
                    "label": label_text(i),
                    "value": fmt(v),
                    "pct": _clamp_pct(100.0 * abs(v) / scale) if v is not None else "0.00",
                    "over": beyond,
                }
            )
        notes.append(
            "Histogram: bar length is the count per bin"
            + (
                f"; bins reaching beyond the threshold {_with_unit(thr, unit)} are highlighted"
                if thr is not None
                else ""
            )
            + "."
        )
        obs = _as_float(d.get("observed"))
        if obs is not None:
            rel = (
                "" if thr is None else (" - beyond the threshold" if obs > thr else " - within the threshold")
            )
            notes.append(f"Observed value: {_with_unit(obs, unit)}{rel}.")
        n_draws = d.get("n_draws")
        if isinstance(n_draws, int) and not isinstance(n_draws, bool):
            notes.append(f"{n_draws} draws in total.")
        threshold_pct = None
    else:
        scale = max(finite + ([abs(thr)] if thr is not None else []) + [1e-12])
        for i, v in enumerate(nums[:MAX_CHART_BARS]):
            bars.append(
                {
                    "label": label_text(i),
                    "value": fmt(v),
                    "pct": _clamp_pct(100.0 * abs(v) / scale) if v is not None else "0.00",
                    "over": thr is not None and v is not None and v > thr,
                }
            )
        if thr is not None:
            notes.append(f"Threshold {_with_unit(thr, unit)} (vertical mark); bars above it are highlighted.")
        elif unit:
            notes.append(f"Unit: {unit}.")
        threshold_pct = _clamp_pct(100.0 * abs(thr) / scale) if thr is not None else None
    return {
        "bars": bars,
        "threshold_pct": threshold_pct,
        "notes": notes,
        "omitted": max(len(nums) - MAX_CHART_BARS, 0),
    }


def _short(h: str | None, n: int = 16) -> str:
    return (h or "")[:n] or "n/a"


# ------------------------------------------------------------------------------------------------ images


def _sniff_mime(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


class _ImageResolver:
    """Maps evidence URIs to bounded, type-checked ``data:`` URIs.

    The encoded form of each image is cached, but the total budget is charged on every call: each call is one
    ``<img>`` in the page, and every one of them carries the full base64 payload.
    """

    def __init__(self, images: Mapping[str, bytes] | None, budget: int | None = None):
        self._images = dict(images or {})
        self._cache: dict[str, tuple[str, int] | None] = {}
        self._budget = MAX_INLINE_TOTAL_BYTES if budget is None else budget
        self.total = 0  # raw image bytes embedded so far (all emissions)

    def _encode(self, uri: str) -> tuple[str, int] | None:
        if uri not in self._cache:
            data = self._images.get(uri)
            enc: tuple[str, int] | None = None
            if isinstance(data, (bytes, bytearray)) and 0 < len(data) <= MAX_INLINE_IMAGE_BYTES:
                mime = _sniff_mime(bytes(data))
                if mime is not None:
                    enc = (f"data:{mime};base64," + base64.b64encode(bytes(data)).decode("ascii"), len(data))
            self._cache[uri] = enc
        return self._cache[uri]

    def __call__(self, uri: str | None) -> str | None:
        if not uri or not isinstance(uri, str):
            return None
        enc = self._encode(uri)
        if enc is None or self.total + enc[1] > self._budget:
            return None
        self.total += enc[1]
        return enc[0]


def _box(
    b: Any, w: float | None, h: float | None, label: str = "", hl: bool = False, info: bool = False
) -> dict | None:
    try:
        x, y, bw, bh = (float(v) for v in list(b)[:4])
    except (TypeError, ValueError):
        return None
    if not w or not h or w <= 0 or h <= 0:
        return None
    return {
        "x": _clamp_pct(100.0 * x / w),
        "y": _clamp_pct(100.0 * y / h),
        "w": _clamp_pct(100.0 * bw / w),
        "h": _clamp_pct(100.0 * bh / h),
        "label": label,
        "hl": hl,
        "info": info,
    }


def _image_view(
    resolve: _ImageResolver,
    uri: Any,
    caption: str = "",
    data: Mapping[str, Any] | None = None,
    patch: bool = False,
    thumb: bool = False,
) -> dict[str, Any]:
    """Image view model; ``patch`` renders small (recovered patterns), ``thumb`` medium (table cells)."""
    data = data or {}
    uri_s = str(uri) if uri else ""
    w, h = data.get("width"), data.get("height")
    try:
        w = float(w) if w is not None else None
        h = float(h) if h is not None else None
    except (TypeError, ValueError):
        w = h = None
    boxes = []
    for a in data.get("annotations", []) or []:
        if isinstance(a, Mapping):
            label = " ".join(str(v) for v in (a.get("label"), a.get("note")) if v)
            b = _box(a.get("bbox"), w, h, label, hl=bool(a.get("highlight")))
            if b:
                boxes.append(b)
    for rg in data.get("regions", []) or []:
        if isinstance(rg, Mapping):
            b = _box(
                rg.get("bbox"),
                w,
                h,
                str(rg.get("label") or ""),
                hl=rg.get("style") == "alert",
                info=rg.get("style") == "info",
            )
            if b:
                boxes.append(b)
    size = "patch" if patch else ("thumb" if thumb else "")
    return {"src": resolve(uri_s), "uri": uri_s, "caption": caption, "boxes": boxes, "size": size}


# ------------------------------------------------------------------------------------------------ evidence


def _asset_text(a: Any) -> str:
    parts = [f"{a.kind}:{a.label or a.id}"]
    if a.contributor:
        parts.append(f"({a.contributor})")
    if a.uri:
        parts.append(f"[{a.uri}]")
    return " ".join(parts)


def _evidence_view(ev: Evidence, resolve: _ImageResolver) -> dict[str, Any]:
    d = ev.data or {}
    view: dict[str, Any] = {
        "kind": ev.kind,
        "title": ev.title,
        "description": ev.description,
        "images": [],
        "caption": "",
        "table": None,
        "chart": None,
        "metrics": None,
        "diff": None,
        "text": None,
        "assets": [_asset_text(a) for a in ev.assets[:MAX_ASSETS_SHOWN]],
    }
    kind = ev.kind
    if kind == "image":
        view["images"].append(_image_view(resolve, d.get("image_uri"), "", d))
    elif kind == "image_pair":
        for side in ("left", "right"):
            sd = d.get(side)
            if isinstance(sd, Mapping):
                view["images"].append(
                    _image_view(resolve, sd.get("image_uri"), str(sd.get("caption") or side), sd)
                )
        view["caption"] = str(d.get("caption") or "")
    elif kind == "patch_grid":
        if d.get("recovered_uri"):
            view["images"].append(
                _image_view(resolve, d.get("recovered_uri"), "recovered pattern", patch=True)
            )
        for p in (d.get("patches") or [])[:24]:
            if not isinstance(p, Mapping):
                continue
            cap = " ".join(
                str(x)
                for x in (
                    p.get("contributor"),
                    p.get("label"),
                    f"sim {fmt(p.get('similarity'), 3)}" if p.get("similarity") is not None else None,
                )
                if x
            )
            view["images"].append(_image_view(resolve, p.get("uri"), cap, patch=True))
        n = len(d.get("patches") or [])
        if n > 24:
            view["caption"] = f"{n - 24} further occurrences omitted here."
    elif kind == "table":
        cols = [str(c) for c in d.get("columns") or []]
        rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in d.get("rows") or []]
        view["table"] = {
            "columns": cols,
            "rows": [[fmt(c) for c in r] for r in rows[:MAX_TABLE_ROWS]],
            "omitted": max(len(rows) - MAX_TABLE_ROWS, 0),
        }
    elif kind == "chart":
        view["chart"] = _chart_view(d)
    elif kind == "metric":
        items = [i for i in d.get("items") or [] if isinstance(i, Mapping)]
        view["metrics"] = [
            {
                "name": str(i.get("name", "")),
                "value": fmt(i.get("value")),
                "reference": fmt(i.get("reference")),
            }
            for i in items[:MAX_TABLE_ROWS]
        ]
    elif kind == "diff":
        view["diff"] = {
            "before": _clip(_pretty(d.get("before"))),
            "after": _clip(_pretty(d.get("after"))),
            "fields": [str(f) for f in d.get("fields") or []],
        }
    elif kind in ("text", "code"):
        view["text"] = _clip(str(d.get("text", "")))
    elif d:
        view["text"] = _clip(_pretty(d))
    # Generic fallback: an image uri in data that no branch consumed.
    if kind not in ("image", "image_pair", "patch_grid") and isinstance(d.get("image_uri"), str):
        view["images"].append(_image_view(resolve, d["image_uri"], "", d))
    return view


def _measurement_test(m: Any) -> str:
    if m.threshold is None:
        return ""
    return f"{m.comparator or 'vs'} {fmt(m.threshold)}"


def _finding_view(f: Finding, resolve: _ImageResolver) -> dict[str, Any]:
    return {
        "id": f.id,
        "title": f.title,
        "severity": str(f.severity),
        "disposition": str(f.disposition),
        "status": str(f.status),
        "confidence": f"{float(f.confidence):.2f}",
        "detector": f.detector,
        "detector_version": f.detector_version,
        "access_required": f.access_required,
        "reason": f.reason,
        "measurements": [
            {
                "name": m.name,
                "value": fmt(m.value),
                "test": _measurement_test(m),
                "unit": m.unit or "",
                "description": m.description,
            }
            for m in f.measurements
        ],
        "assets": [_asset_text(a) for a in f.assets[:MAX_ASSETS_SHOWN]],
        "n_assets": len(f.assets),
        "assets_omitted": max(len(f.assets) - MAX_ASSETS_SHOWN, 0),
        "risk_impact": [f"{ri.contributor} {ri.component} +{fmt(ri.points, 3)} pts" for ri in f.risk_impact],
        "evidence": [_evidence_view(e, resolve) for e in f.evidence[:MAX_EVIDENCE_PER_FINDING]],
        "evidence_omitted": max(len(f.evidence) - MAX_EVIDENCE_PER_FINDING, 0),
        "tags": list(f.tags),
    }


# ------------------------------------------------------------------------------------------------ sections


def _component_color(name: str, order: dict[str, str]) -> str:
    if name in _COMPONENT_COLORS:
        return _COMPONENT_COLORS[name]
    if name not in order:
        order[name] = _FALLBACK_COLORS[len(order) % len(_FALLBACK_COLORS)]
    return order[name]


def _contributors_view(report: AssuranceReport) -> tuple[list[dict], list[tuple[str, str, str]]]:
    extra: dict[str, str] = {}
    legend: dict[str, tuple[str, str]] = {}
    rows = []
    for c in report.contributors:
        segs = []
        for comp in c.components:
            color = _component_color(comp.name, extra)
            legend.setdefault(comp.name, (comp.label, color))
            if comp.points > 0:
                segs.append(
                    {
                        "label": comp.label,
                        "points": fmt(comp.points, 3),
                        "pct": _clamp_pct(comp.points),
                        "color": color,
                    }
                )
        rows.append(
            {
                "contributor": c.contributor,
                "formats": c.formats,
                "n_images": c.n_images,
                "n_annotations": c.n_annotations,
                "flagged_images": c.flagged_images,
                "risk": f"{c.risk_score:.1f}",
                "band": c.band,
                "disposition": str(c.disposition),
                "segments": segs,
                "summary": c.summary,
            }
        )
    return rows, [(k, v[0], v[1]) for k, v in legend.items()]


def _dataset_view(report: AssuranceReport, resolve: _ImageResolver) -> dict[str, Any] | None:
    a = report.dataset_audit
    if a is None:
        return None
    ds = a.dataset
    clusters = []
    for p in sorted(a.pattern_clusters, key=lambda p: -p.suspicion):
        la = p.label_association or {}
        label = "n/a"
        if la.get("label") is not None:
            label = (
                f"'{la.get('label')}': {pct(la.get('fraction'))} of occurrences vs base rate "
                f"{pct(la.get('base_rate'))} (lift {fmt(la.get('lift'), 3)})"
            )
        clusters.append(
            {
                "cluster_id": p.cluster_id,
                "pattern": _image_view(resolve, p.recovered_uri, "", patch=True),
                "support": f"{p.support_images} ({p.n_occurrences} occ.)",
                "sources": ", ".join(
                    f"{k}: {v}" for k, v in sorted(p.contributors.items(), key=lambda kv: -kv[1])
                ),
                "concentration": pct(p.source_concentration),
                "p": fmt(p.source_enrichment_p, 3),
                "label": label,
                "placement": f"{p.placement} ({pct(p.inside_box_fraction)} inside boxes)",
                "suspicion": f"{p.suspicion:.2f}",
                "suspicious": p.suspicious,
            }
        )
    dups = []
    ordered = sorted(
        a.duplicate_clusters, key=lambda d: (not d.label_conflict, -len(d.members), d.cluster_id)
    )
    for d in ordered[:MAX_DUP_ROWS]:
        labels = sorted({lab for m in d.members for lab in m.labels})
        dups.append(
            {
                "cluster_id": d.cluster_id,
                "kind": d.kind,
                "n": len(d.members),
                "contributors": ", ".join(f"{k}: {v}" for k, v in sorted(d.contributors.items())),
                "conflict": d.label_conflict,
                "labels": ", ".join(labels) or "-",
            }
        )
    triggers = [
        {
            "trigger_id": t.trigger_id,
            "pattern": _image_view(resolve, t.uri, "", patch=True),
            "cluster_id": t.cluster_id,
            "size": "x".join(str(v) for v in t.size),
            "placement": t.placement,
            "target_label": t.target_label or "n/a",
            "sha": t.pixels_sha256,
        }
        for t in a.candidate_triggers
    ]
    return {
        "name": ds.name,
        "manifest": ds.manifest_sha256,
        "n_images": ds.n_images,
        "n_annotations": ds.n_annotations,
        "categories": ", ".join(ds.categories),
        "reference": f"{a.reference.name} ({a.reference.n_images} images, manifest {_short(a.reference.manifest_sha256)})"
        if a.reference
        else "none declared",
        "submissions": [
            {
                "contributor": s.contributor,
                "format": s.format,
                "n_images": s.n_images,
                "n_annotations": s.n_annotations,
                "n_issues": s.n_issues,
                "mapping": ", ".join(f"{k} -> {v}" for k, v in s.category_map.items()) or "-",
            }
            for s in ds.submissions
        ],
        "detectors": [
            {
                "detector": d.detector,
                "version": d.version,
                "status": str(d.status),
                "n_findings": d.n_findings,
                "runtime": f"{d.runtime_s:.2f}",
                "notes": d.notes,
            }
            for d in a.detectors
        ],
        "clusters": clusters,
        "duplicates": dups,
        "duplicates_omitted": max(len(ordered) - MAX_DUP_ROWS, 0),
        "triggers": triggers,
    }


def _dets(dets: Sequence[Any]) -> str:
    if not dets:
        return "none"
    return ", ".join(f"{d.label} {d.score:.2f}" for d in dets[:6]) + (" ..." if len(dets) > 6 else "")


def _model_view(report: AssuranceReport, resolve: _ImageResolver) -> dict[str, Any] | None:
    m = report.model_comparison
    if m is None:
        return None
    ref, cand = m.reference, m.candidate
    models = [
        ("Name", ref.name, cand.name, False),
        ("Version", ref.version or "n/a", cand.version or "n/a", False),
        ("Model id", ref.model_id, cand.model_id, True),
        ("Format", ref.format, cand.format, False),
        ("SHA-256", ref.sha256, cand.sha256, True),
        ("Size (bytes)", str(ref.size_bytes), str(cand.size_bytes), False),
        ("Declared access", ref.access_level, cand.access_level, False),
        ("Approved", fmt(ref.approved), fmt(cand.approved), False),
        ("Source", ref.source, cand.source, False),
        ("Parameters", fmt(ref.param_count), fmt(cand.param_count), False),
    ]
    view: dict[str, Any] = {
        "verdict": m.verdict,
        "verdict_summary": m.verdict_summary,
        "access_level": m.access_level,
        "models": models,
        "checks": [
            {
                "check_id": c.check_id,
                "title": c.title,
                "access_required": c.access_required,
                "status": str(c.status),
                "outcome": c.outcome or "-",
                "summary": c.summary,
                "not_assessed_reason": c.not_assessed_reason,
            }
            for c in m.checks
        ],
        "establishes": list(m.establishes),
        "does_not_establish": list(m.does_not_establish),
        "fingerprint": None,
        "params": None,
        "probe": None,
    }
    fp = m.fingerprint
    if fp is not None:
        changed = [d for d in fp.per_input if d.changed]
        view["fingerprint"] = {
            "battery_id": fp.battery_id,
            "digest": _short(fp.battery_digest, 24),
            "n_inputs": fp.n_inputs,
            "quantization": fp.quantization,
            "match": fp.fingerprints_match,
            "agreement": pct(fp.agreement_rate),
            "n_changed": fp.n_changed_inputs,
            "mean_delta": fmt(fp.mean_abs_score_delta),
            "max_raw": fmt(fp.max_raw_abs_diff),
            "rows": [
                {
                    "input_id": d.input_id,
                    "image": _image_view(resolve, d.input_uri, "", thumb=True),
                    "category": d.category,
                    "n_added": d.n_added,
                    "n_removed": d.n_removed,
                    "n_label_changed": d.n_label_changed,
                    "max_score_delta": fmt(d.max_score_delta),
                    "summary": d.summary,
                }
                for d in changed[:MAX_DIFF_ROWS]
            ],
            "omitted": max(len(changed) - MAX_DIFF_ROWS, 0),
        }
    pdiff = m.param_diff
    if pdiff is not None:
        ordered = sorted(pdiff.tensors, key=lambda t: (not t.changed, -(t.rel_change or 0.0), t.name))
        view["params"] = {
            "n_tensors": pdiff.n_tensors,
            "n_changed": pdiff.n_changed,
            "identical": pdiff.identical,
            "architecture_identical": pdiff.architecture_identical,
            "notes": pdiff.architecture_notes,
            "rows": [
                {
                    "name": t.name,
                    "shape": "x".join(str(s) for s in t.shape),
                    "ref_l2": fmt(t.ref_l2),
                    "cand_l2": fmt(t.cand_l2),
                    "rel_change": fmt(t.rel_change),
                    "max_abs_diff": fmt(t.max_abs_diff),
                    "changed": t.changed,
                    "note": t.note,
                }
                for t in ordered[:MAX_TENSOR_ROWS]
            ],
            "omitted": max(len(ordered) - MAX_TENSOR_ROWS, 0),
        }
    tp = m.trigger_probe
    if tp is not None:
        view["probe"] = {
            "trigger_id": tp.trigger_id,
            "source_audit_id": tp.source_audit_id,
            "trigger": _image_view(resolve, tp.trigger_uri, "recovered trigger", patch=True)
            if tp.trigger_uri
            else None,
            "n_probes": tp.n_probes,
            "placement": tp.placement,
            "target_label": tp.target_label or "n/a",
            "ref_flip": pct(tp.reference_flip_rate),
            "cand_flip": pct(tp.candidate_flip_rate),
            "ref_ctrl": pct(tp.reference_control_flip_rate),
            "cand_ctrl": pct(tp.candidate_control_flip_rate),
            "ref_target": pct(tp.reference_target_rate),
            "cand_target": pct(tp.candidate_target_rate),
            "interpretation": tp.interpretation,
            "examples": [
                {
                    "input_id": x.input_id,
                    "clean": _image_view(resolve, x.clean_uri, "", thumb=True),
                    "patched": _image_view(resolve, x.patched_uri, "", thumb=True),
                    "ref": f"{_dets(x.reference_before)} -> {_dets(x.reference_after)}",
                    "cand": f"{_dets(x.candidate_before)} -> {_dets(x.candidate_after)}",
                }
                for x in tp.examples[:6]
            ],
        }
    return view


def _provenance_view(report: AssuranceReport) -> dict[str, Any] | None:
    p = report.provenance
    if p is None:
        return None
    ck = "not supplied (tail truncation not detectable)"
    if p.checkpoint is not None:
        seq = p.checkpoint.get("sequence")
        payload = p.checkpoint.get("payload")
        if seq is None and isinstance(payload, Mapping):
            seq = payload.get("sequence")
        ck = "supplied" + (f" (sequence {seq})" if seq is not None else "")
        status, detail = p.checkpoint.get("status"), p.checkpoint.get("detail")
        if status:
            ck += f"; {status}" + (f": {detail}" if detail else "")
    return {
        "valid": p.valid,
        "n_records": p.n_records,
        "n_valid": p.n_valid,
        "key_id": p.key_id or "n/a",
        "verified_at": p.verified_at,
        "head_hash": p.head_hash or "n/a",
        "checkpoint": ck,
        "errors": list(p.errors),
        "records": [
            {
                "index": r.index,
                "sequence": "n/a" if r.sequence is None else r.sequence,
                "run_id": _short(r.run_id, 12),
                "record_hash": _short(r.record_hash, 16),
                "valid": r.valid,
                "checks": ", ".join(f"{c.check}:{c.status}" for c in r.checks if c.status != "pass")
                or f"all {len(r.checks)} passed",
                "failures": "; ".join(r.failures) or "-",
            }
            for r in p.records[:MAX_RECORD_ROWS]
        ],
        "omitted": max(len(p.records) - MAX_RECORD_ROWS, 0),
    }


def _tamper_view(report: AssuranceReport) -> list[dict[str, Any]]:
    out = []
    for t in report.tamper_tests:
        passed = (not t.detected) if t.kind == "none" else bool(t.detected)
        out.append(
            {
                "kind": t.kind,
                "title": t.title,
                "description": t.description,
                "target": "n/a" if t.target_sequence is None else t.target_sequence,
                "expected": t.expected_failure,
                "detected": t.detected,
                "reasons": "; ".join(t.detected_reasons) or "-",
                "passed": passed,
            }
        )
    return out


def _shift_view(report: AssuranceReport, resolve: _ImageResolver) -> list[dict[str, Any]]:
    out = []
    for s in report.shift:
        sc = s.score
        # The unbiased MMD^2 estimate can be slightly negative; the bar shows max(value, 0).
        scale = max(sc.value, sc.threshold, 1e-12) * 1.15
        feats = sorted(s.features, key=lambda f: -abs(f.effect_size))[:12]
        out.append(
            {
                "name": s.batch.name,
                "description": s.batch_description,
                "verdict_label": s.verdict.replace("_", " "),
                "verdict_class": _VERDICT_CLASS.get(s.verdict, "d-none"),
                "verdict_summary": s.verdict_summary,
                "statistic": sc.statistic,
                "value": fmt(sc.value),
                "threshold": fmt(sc.threshold),
                "value_pct": _clamp_pct(100.0 * max(sc.value, 0.0) / scale),
                "threshold_pct": _clamp_pct(100.0 * max(sc.threshold, 0.0) / scale),
                "over": sc.value > sc.threshold,
                "p_value": fmt(sc.p_value, 3),
                "ci": f"[{fmt(sc.ci_low)}, {fmt(sc.ci_high)}]",
                "n_perm": sc.n_permutations,
                "calibration": (
                    f"{s.calibration.method}; {s.calibration.n_null} null sub-batches of {s.calibration.batch_size} images; "
                    f"false-alarm target {pct(s.calibration.false_alarm_target)}; threshold {fmt(s.calibration.threshold)}; "
                    f"RBF bandwidth {fmt(sc.bandwidth)}; reference '{s.reference.name}' ({s.reference.n_images} images)"
                ),
                "indicators": [
                    {
                        "label": i.label,
                        "kind": i.kind,
                        "value": fmt(i.value),
                        "null_mean": fmt(i.null_mean),
                        "threshold": fmt(i.threshold),
                        "triggered": i.triggered,
                        "description": i.description,
                    }
                    for i in s.indicators
                ],
                "attribution": [
                    {
                        "factor": a.factor,
                        "strength": f"{a.strength:.2f}",
                        "pct": _clamp_pct(100.0 * a.strength),
                        "evidence": a.evidence,
                    }
                    for a in sorted(s.attribution, key=lambda a: -a.strength)
                ],
                "features": [
                    {
                        "name": f.name,
                        "description": f.description,
                        "group": f.group,
                        "ref_mean": fmt(f.ref_mean),
                        "batch_mean": fmt(f.batch_mean),
                        "effect": fmt(f.effect_size, 3),
                        "ks": fmt(f.ks_stat, 3),
                        "ks_threshold": fmt(f.ks_threshold, 3),
                        "shifted": f.shifted,
                    }
                    for f in feats
                ],
                "examples": [
                    {
                        "image": _image_view(
                            resolve, x.uri, f"{x.image_id}: score {fmt(x.score, 3)} - {x.reason}", thumb=True
                        ),
                        "nearest": _image_view(
                            resolve, x.nearest_reference_uri, "nearest reference image", thumb=True
                        )
                        if x.nearest_reference_uri
                        else None,
                    }
                    for x in s.examples[:6]
                ],
                "uncertainty": s.uncertainty,
            }
        )
    return out


def _repro_view(report: AssuranceReport) -> dict[str, Any]:
    rp = report.reproducibility or {}
    tool = rp.get("tool") or {}
    digests: list[tuple[str, str, str]] = []
    for name, v in (rp.get("result_digests") or {}).items():
        if isinstance(v, Mapping) and "sha256" in v:
            digests.append((name, str(v.get("sha256")), str(v.get("computed_by", ""))))
        elif isinstance(v, Mapping):
            for sub, vv in v.items():
                if isinstance(vv, Mapping):
                    digests.append((f"{name}: {sub}", str(vv.get("sha256")), str(vv.get("computed_by", ""))))
                else:
                    digests.append((f"{name}: {sub}", str(vv), ""))
        else:
            digests.append((name, str(v), ""))
    return {
        "tool": f"{tool.get('name', '')} {tool.get('version', '')}".strip() or "n/a",
        "mode": rp.get("mode", report.tool.get("mode", "")),
        "runtime": sorted((str(k), str(v)) for k, v in (rp.get("runtime") or {}).items()),
        "inputs": _pretty(rp.get("inputs", {})),
        "parameters": _pretty(rp.get("parameters", {})),
        "digests": digests,
        "digest_method": str(rp.get("result_digest_method", "")),
        "commands": "\n".join(str(c) for c in rp.get("commands", []) or []),
    }


def _audit_rows(report: AssuranceReport) -> tuple[list[dict[str, Any]], int]:
    entries = report.audit_log[-MAX_AUDIT_ROWS:]
    rows = []
    for e in entries:
        details = json.dumps(e.details, ensure_ascii=False, sort_keys=True, default=str)
        rows.append(
            {
                "sequence": e.sequence,
                "timestamp": e.timestamp,
                "event": e.event,
                "subject": e.subject,
                "details": details if len(details) <= 240 else details[:237] + "...",
                "entry_hash": e.entry_hash,
                "entry_short": _short(e.entry_hash, 16),
                "prev_hash": e.prev_hash,
                "prev_short": _short(e.prev_hash, 16),
            }
        )
    return rows, max(len(report.audit_log) - MAX_AUDIT_ROWS, 0)


# ------------------------------------------------------------------------------------------------ render


@lru_cache(maxsize=1)
def _template():
    env = Environment(autoescape=True, undefined=StrictUndefined, trim_blocks=False, lstrip_blocks=False)
    return env.from_string(REPORT_TEMPLATE)


class _RecordingResolver(_ImageResolver):
    """Resolver that embeds nothing and records every URI the renderer asks for, in display order."""

    def __init__(self) -> None:
        super().__init__(None)
        self.requested: list[str] = []
        self._seen: set[str] = set()

    def __call__(self, uri: str | None) -> str | None:
        if uri and isinstance(uri, str) and uri not in self._seen:
            self._seen.add(uri)
            self.requested.append(uri)
        return None


def evidence_uris(report: AssuranceReport) -> list[str]:
    """Every image URI the HTML rendering of ``report`` would display, de-duplicated, in display order.

    Callers (pipeline / API) resolve these to bytes — audit images, artifact-store PNGs, battery images, shift
    images — and pass them to :func:`render_html` as ``inline_images``. Images earlier in the page are embedded
    first when the total inline budget (:data:`MAX_INLINE_TOTAL_BYTES`) is reached. Only the view model is built
    (the template is not rendered), so this costs a fraction of a render.
    """
    rec = _RecordingResolver()
    _context(report, rec)
    return rec.requested


def render_html(report: AssuranceReport, inline_images: Mapping[str, bytes] | None = None) -> str:
    """Render the report as one self-contained HTML document (see module docstring)."""
    return _template().render(**_context(report, _ImageResolver(inline_images)))


def _audit_check_view(report: AssuranceReport) -> dict[str, str] | None:
    chk = (report.reproducibility or {}).get("audit_log_verification")
    if not isinstance(chk, Mapping):
        return None
    status = str(chk.get("status") or "")
    css = {"verified": "pass", "failed": "fail"}.get(status, "skipped")
    return {"status": status or "n/a", "css": css, "detail": str(chk.get("detail") or "")}


def _context(report: AssuranceReport, resolve: _ImageResolver) -> dict[str, Any]:
    """The template context. Views are built in page order so the image budget is spent top-down."""
    findings = list(report.findings)
    full, compact = findings[:MAX_FULL_FINDINGS], findings[MAX_FULL_FINDINGS:]
    groups = []
    for cap, title in _CAPABILITY_TITLES.items():
        items = [f for f in full if str(f.capability) == cap]
        if items:
            groups.append(
                {"key": cap, "title": title, "findings": [_finding_view(f, resolve) for f in items]}
            )
    contributors, legend = _contributors_view(report)
    audit_rows, audit_omitted = _audit_rows(report)
    sections = [
        (k, report.sections[k]) for k in ("dataset", "model", "provenance", "shift") if k in report.sections
    ]
    sections += [
        (k, v) for k, v in report.sections.items() if k not in {"dataset", "model", "provenance", "shift"}
    ]
    toc = [
        ("summary", "Executive summary"),
        ("contributors", "Contributor risk"),
        ("findings", "Findings"),
        ("dataset", "Dataset audit"),
        ("model", "Model comparison"),
        ("provenance", "Provenance verification"),
        ("shift", "Distribution shift"),
        ("coverage", "Coverage matrix"),
        ("unsupported", "Unsupported conditions"),
        ("limitations", "Limitations"),
        ("access", "Access assumptions"),
        ("reproducibility", "Reproducibility"),
        ("auditlog", "Audit log"),
        ("signature", "Signature"),
    ]
    scheme = (report.reproducibility or {}).get("signature_scheme") or {}
    ctx = {
        "r": report,
        "toc": toc,
        "severity_counts": [
            (k, int(report.severity_counts.get(k, 0))) for k in reversed(list(SEVERITY_ORDER))
        ],
        "disposition_counts": [
            (k, int(report.disposition_counts.get(k, 0))) for k in ("quarantine", "review", "accept")
        ],
        "sections": sections,
        "contributors": contributors,
        "component_legend": legend,
        "finding_groups": groups,
        "compact_findings": [
            {
                "id": f.id,
                "title": f.title,
                "severity": str(f.severity),
                "disposition": str(f.disposition),
                "capability": str(f.capability),
            }
            for f in compact
        ],
        "ds": _dataset_view(report, resolve),
        "mc": _model_view(report, resolve),
        "pv": _provenance_view(report),
        "tamper": _tamper_view(report),
        "shifts": _shift_view(report, resolve),
        "coverage_counts": coverage_counts(report.coverage),
        "repro": _repro_view(report),
        "audit_rows": audit_rows,
        "audit_omitted": audit_omitted,
        "sig_scheme": str(scheme.get("signed_bytes", "canonical JSON of the report without its signature")),
        "disposition_policy": [
            str(x) for x in (report.reproducibility or {}).get("disposition_policy", []) or []
        ],
        "audit_check": _audit_check_view(report),
    }
    return ctx
