"""Format-neutral in-memory dataset model produced by the COCO/YOLO adapters and consumed by detectors.

Detectors only ever see this model plus decoded pixels. They never see scenario answer keys, and they must
not special-case file names, contributor IDs or pixel locations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SourceFormat = Literal["coco", "yolo"]


@dataclass
class Annotation:
    ann_id: str  # unique within the Dataset
    image_id: str
    label: str  # canonical class name after mapping
    raw_label: str | int | None  # category id/name exactly as submitted
    bbox: tuple[float, float, float, float]  # x, y, w, h in absolute pixels (YOLO converted using image size)
    source_ref: str = ""  # e.g. "annotations.json#ann=17" or "labels/img_003.txt:2"


@dataclass
class ImageRecord:
    image_id: str  # unique within the Dataset: "<contributor>/<file_name>"
    file_name: str  # relative (POSIX) path inside the submission
    path: Path | None  # absolute path on disk; None if the referenced file is missing
    contributor: str
    batch: str | None
    source_format: SourceFormat
    declared_width: int | None = None
    declared_height: int | None = None
    width: int | None = None  # actual decoded size (filled by the loader when probed)
    height: int | None = None
    annotations: list[Annotation] = field(default_factory=list)
    readable: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationIssue:
    code: str  # e.g. "missing_file", "bbox_out_of_bounds", "unknown_category", "malformed_label_line"
    severity: str  # info | low | medium | high
    message: str
    contributor: str | None = None
    submission: str | None = None
    image_id: str | None = None
    ann_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Submission:
    contributor: str
    format: SourceFormat
    root: Path
    n_images: int = 0
    n_annotations: int = 0
    category_map: dict[str, str] = field(default_factory=dict)  # raw id/name -> canonical label
    batches: list[str] = field(default_factory=list)


@dataclass
class Dataset:
    name: str
    root: Path
    images: list[ImageRecord]
    categories: list[str]  # canonical taxonomy (ordered)
    submissions: list[Submission]
    issues: list[ValidationIssue] = field(default_factory=list)
    manifest_sha256: str = ""  # digest over (image_id, file sha256, annotations) — see datasets.loader

    def by_id(self) -> dict[str, ImageRecord]:
        return {im.image_id: im for im in self.images}

    @property
    def contributors(self) -> list[str]:
        return sorted({im.contributor for im in self.images})

    @property
    def n_annotations(self) -> int:
        return sum(len(im.annotations) for im in self.images)
