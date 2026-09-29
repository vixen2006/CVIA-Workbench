"""System endpoints: health (cheap), metadata for the UI, reset."""

from __future__ import annotations

from dataclasses import asdict

import psutil
from fastapi import APIRouter, Request, Response

from cvia import __version__
from cvia.api.common import ctx_of, json_response
from cvia.api.errors import ApiError
from cvia.jobs import JobBusyError

router = APIRouter(prefix="/api", tags=["system"])

CAPABILITIES = [
    {"id": "dataset", "title": "Contributed dataset integrity",
     "description": "Audits a multi-contributor COCO/YOLO collection for repeated trigger-like patterns, label "
                    "inconsistencies judged by other contributors, exact/near duplicates and flooding, "
                    "out-of-distribution images and structural defects, and aggregates them into a per-contributor "
                    "risk score with accept / review / quarantine dispositions."},
    {"id": "model", "title": "Model integrity",
     "description": "Compares a supplied model with the approved reference: artifact identity against the approved "
                    "registry, interface, graph and per-tensor parameter differences (white-box), behavioural "
                    "fingerprint on a verified battery (black-box) and a transplant probe of any trigger recovered "
                    "by a dataset audit."},
    {"id": "provenance", "title": "Inference output provenance",
     "description": "Ed25519-signed, hash-chained inference records binding input, model digest, configuration and "
                    "output; independent verification with specific failure reasons, tamper demonstrations and an "
                    "offline verification bundle (OpenSSL-compatible)."},
    {"id": "shift", "title": "Distribution-shift assessment",
     "description": "Tests an incoming image batch against the declared reference (calibrated MMD with permutation "
                    "p-value) and separates environmental drift (haze, low light, blur, noise, scene content) from "
                    "manipulation indicators (coherent residuals, repeated novel patterns, anomalous subsets)."},
    {"id": "assurance", "title": "Assurance report",
     "description": "One signed report per run with dispositions, findings with evidence, access assumptions, "
                    "coverage and limitations, reproducibility digests and the signed workbench audit log."},
]

ACCESS_MATRIX = [
    {"check": "dataset.* detectors", "capability": "dataset", "access_required": "data",
     "description": "Image pixels, annotations and contributor metadata of the submissions."},
    {"check": "artifact.identity", "capability": "model", "access_required": "artifact",
     "description": "SHA-256 of the model file compared with the approved registry and the reference."},
    {"check": "artifact.interface", "capability": "model", "access_required": "artifact",
     "description": "Declared input/output signature and embedded metadata (ONNX)."},
    {"check": "whitebox.graph", "capability": "model", "access_required": "white_box",
     "description": "Readable computation graph (operators and wiring)."},
    {"check": "whitebox.parameters", "capability": "model", "access_required": "white_box",
     "description": "Readable weights for the per-tensor comparison."},
    {"check": "blackbox.fingerprint", "capability": "model", "access_required": "black_box",
     "description": "Query access: run the verified battery, compare outputs."},
    {"check": "blackbox.trigger_probe", "capability": "model", "access_required": "black_box",
     "description": "Query access plus a candidate trigger recovered by a dataset audit."},
    {"check": "provenance.* verification", "capability": "provenance", "access_required": "records",
     "description": "Signed inference records and the signer's public key (optionally the approved registry, "
                    "a signed checkpoint, the inputs and the model for re-execution)."},
    {"check": "shift.*", "capability": "shift", "access_required": "data",
     "description": "Pixels of the incoming batch and of the declared reference set."},
]

SCENARIOS = [
    {"id": "clean", "title": "Clean scenario",
     "description": "Five contributors (COCO and YOLO) with only ordinary defects; the approved model compared with "
                    "its deployed copy; two incoming batches. Shows what the workbench reports when nothing was "
                    "tampered with."},
    {"id": "attack", "title": "Attack scenario",
     "description": "Five contributors of which some submissions were manipulated, a vendor model update, signed "
                    "inference records including ones by an unapproved model, and incoming batches that may be "
                    "manipulated or drifted. The workbench is not told what was done; the ground truth is only shown "
                    "behind the clearly labelled reveal toggle."},
]


@router.get("/health")
def health(request: Request) -> Response:
    ctx = ctx_of(request)
    try:
        rss = psutil.Process().memory_info().rss / (1024 * 1024)
    except (psutil.Error, OSError):
        rss = None
    return json_response({
        "status": "ok",
        "version": __version__,
        "mode": ctx.settings.mode,
        "uptime_s": round(ctx.uptime_s(), 1),
        "memory_rss_mb": round(rss, 1) if rss is not None else None,
        "jobs_running": ctx.jobs.active_count(),
        "assets": ctx.assets_status(),
    })


router.add_api_route("/health", health, methods=["HEAD"], include_in_schema=False)  # uptime monitors


def _reference_summary(ctx) -> dict | None:
    try:
        return ctx.reference().summary.model_dump(mode="json")
    except (OSError, ValueError):
        return None


def _batches(ctx) -> list[dict]:
    out = []
    for name in ctx.bundled_batch_names():
        try:
            bs = ctx.bundled_batch(name)
        except (OSError, ValueError):
            continue
        if bs is not None:
            out.append({"name": bs.set_id, "title": bs.title, "n_images": bs.summary.n_images})
    return out


@router.get("/meta")
def meta(request: Request) -> Response:
    from cvia.models.torch_adapter import torch_installed
    from cvia.reporting.coverage import COVERAGE

    ctx = ctx_of(request)
    s = ctx.settings
    return json_response({
        "tool": ctx.tool(),
        "mode": s.mode,
        "offline": True,
        "limits": asdict(s.limits),
        "model_upload_allowed": s.allow_model_upload,
        "capabilities": CAPABILITIES,
        "access_matrix": ACCESS_MATRIX,
        "coverage": [c.model_dump(mode="json") for c in COVERAGE],
        "scenarios": SCENARIOS,
        "models": [m.model_dump(mode="json") for m in ctx.registry.list()],
        "reference": _reference_summary(ctx),
        "shift_batches": _batches(ctx),
        "public_key": {"key_id": ctx.signing_key.key_id, "pem": ctx.public_key_pem,
                       "fingerprint": ctx.signing_key.fingerprint, "persistent": ctx.signing_key.persistent},
        "torch": {"installed": torch_installed(), "allowed": bool(s.allow_torch)},
    })


@router.post("/reset")
def reset(request: Request) -> Response:
    ctx = ctx_of(request)
    try:
        ctx.reset()
    except JobBusyError as e:
        raise ApiError(409, "job_busy", str(e)) from None
    return json_response({"ok": True})
