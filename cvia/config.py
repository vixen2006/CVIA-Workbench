"""Runtime settings.

Two modes share exactly the same analysis code:

* ``local``  — offline / air-gapped workbench. Larger limits; the trusted PyTorch/TorchScript adapter may be
  enabled (``CVIA_ALLOW_TORCH=1``) for model files whose SHA-256 appears in the trusted-model allowlist.
* ``public`` — internet-facing demo (e.g. Render free plan). Tight input bounds, PyTorch execution disabled,
  ephemeral data directory, single worker thread for heavy jobs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Limits:
    max_upload_bytes: int
    max_archive_members: int
    max_uncompressed_bytes: int
    max_compression_ratio: float
    max_image_pixels: int
    max_image_side: int
    max_images_per_dataset: int
    max_model_bytes: int
    max_shift_images: int
    max_records_per_verify: int
    job_timeout_s: int


PUBLIC_LIMITS = Limits(
    max_upload_bytes=25 * 1024 * 1024,
    max_archive_members=1200,
    max_uncompressed_bytes=80 * 1024 * 1024,
    max_compression_ratio=60.0,
    max_image_pixels=1024 * 1024,
    max_image_side=1024,
    max_images_per_dataset=500,
    max_model_bytes=12 * 1024 * 1024,
    max_shift_images=160,
    max_records_per_verify=2000,
    job_timeout_s=600,
)

LOCAL_LIMITS = Limits(
    max_upload_bytes=1024 * 1024 * 1024,
    max_archive_members=200_000,
    max_uncompressed_bytes=8 * 1024 * 1024 * 1024,
    max_compression_ratio=200.0,
    max_image_pixels=40 * 1024 * 1024,
    max_image_side=8192,
    max_images_per_dataset=50_000,
    max_model_bytes=2 * 1024 * 1024 * 1024,
    max_shift_images=5_000,
    max_records_per_verify=1_000_000,
    job_timeout_s=3600,
)


def _flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    mode: str
    data_dir: Path
    assets_dir: Path
    web_dir: Path
    limits: Limits
    allow_torch: bool
    allow_model_upload: bool
    signing_key_b64: str | None
    trusted_models_file: Path
    log_level: str
    host: str
    port: int

    @property
    def is_public(self) -> bool:
        return self.mode == "public"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    mode = os.environ.get("CVIA_MODE", "local").strip().lower()
    if mode not in {"local", "public"}:
        raise ValueError(f"CVIA_MODE must be 'local' or 'public', got {mode!r}")
    public = mode == "public"
    default_data = Path(os.environ.get("TMPDIR", "/tmp")) / "cvia" if public else REPO_ROOT / "var"
    data_dir = Path(os.environ.get("CVIA_DATA_DIR", str(default_data))).resolve()
    assets_dir = Path(os.environ.get("CVIA_ASSETS_DIR", str(REPO_ROOT / "assets"))).resolve()
    return Settings(
        mode=mode,
        data_dir=data_dir,
        assets_dir=assets_dir,
        web_dir=REPO_ROOT / "web",
        limits=PUBLIC_LIMITS if public else LOCAL_LIMITS,
        # PyTorch deserialisation can execute code: never in public mode, opt-in locally.
        allow_torch=(not public) and _flag("CVIA_ALLOW_TORCH", False),
        allow_model_upload=_flag("CVIA_ALLOW_MODEL_UPLOAD", True),
        signing_key_b64=os.environ.get("CVIA_SIGNING_KEY") or None,
        trusted_models_file=Path(
            os.environ.get("CVIA_TRUSTED_MODELS", str(assets_dir / "models" / "trusted_models.json"))
        ),
        log_level=os.environ.get("CVIA_LOG_LEVEL", "INFO").upper(),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )


def reset_settings_cache() -> None:
    """For tests: re-read the environment."""
    get_settings.cache_clear()
