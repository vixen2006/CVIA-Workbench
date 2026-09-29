"""API URI conventions for evidence assets (the UI and HTML report resolve these)."""

from __future__ import annotations

import hashlib


def image_key(image_id: str) -> str:
    """URL-safe stable key for an image id (image ids contain '/' and arbitrary file names)."""
    return hashlib.sha256(image_id.encode("utf-8")).hexdigest()[:16]


def audit_image_uri(audit_id: str, image_id: str) -> str:
    return f"/api/audits/{audit_id}/images/{image_key(image_id)}"


def battery_image_uri(input_id: str) -> str:
    return f"/api/battery/{input_id}.png"


def shift_image_uri(set_name: str, image_id: str) -> str:
    """Images of a reference set or incoming batch (``set_name`` = "reference" or a batch name)."""
    return f"/api/shift/sets/{set_name}/images/{image_key(image_id)}"


def artifact_uri(namespace: str, name: str) -> str:
    return f"/api/artifacts/{namespace}/{name}"
