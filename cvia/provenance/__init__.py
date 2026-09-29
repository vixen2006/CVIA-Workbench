"""Inference provenance: Ed25519-signed, hash-chained inference records, their verification, tamper
demonstrations, offline verification bundles and the signed workbench audit log.

Modules:

* :mod:`~cvia.provenance.keys`         — signing key loading/creation (env > key file > generated/ephemeral)
* :mod:`~cvia.provenance.records`      — canonical record payloads, sealing, :class:`InferenceLog`,
  :class:`ProvenanceService`
* :mod:`~cvia.provenance.verify`       — :func:`verify_records` with specific, attributed failure reasons
* :mod:`~cvia.provenance.tamper`       — tamper demonstrations (alter_output, swap_model, alter_config, replay,
  break_chain)
* :mod:`~cvia.provenance.export`       — offline verification ZIP (records, public key, verify.py, OpenSSL files)
* :mod:`~cvia.provenance.standalone_verify` — stdlib-only verifier shipped in the bundle as ``verify.py``
* :mod:`~cvia.provenance.audit_log`    — hash-chained, signed workbench event log

A valid record chain shows that the key holder sealed exactly these (input, model, configuration, output)
records in this order. It is evidence of integrity and origin, not of model trustworthiness: an approved model
digest means identity with an approved artifact, not absence of hidden behaviour.
"""

from cvia.provenance.audit_log import AuditLog, verify_audit_entries
from cvia.provenance.export import export_bundle
from cvia.provenance.keys import (
    KeyConfigurationError,
    SigningKey,
    key_id_for_public_pem,
    load_or_create_signing_key,
    public_key_fingerprint,
)
from cvia.provenance.records import (
    CHECKPOINT_SCHEMA,
    GENESIS_HASH,
    RECORD_SCHEMA,
    InferenceLog,
    ProvenanceService,
    build_payload,
    config_payload,
    detections_payload,
    parse_jsonl,
    seal,
    to_jsonl,
    to_record_view,
)
from cvia.provenance.tamper import TAMPER_KINDS, make_tampered, run_control, run_tamper_demo, run_tamper_suite
from cvia.provenance.verify import make_reexecutor, nonce_index, primary_failure, verify_records

__all__ = [
    "CHECKPOINT_SCHEMA",
    "GENESIS_HASH",
    "RECORD_SCHEMA",
    "TAMPER_KINDS",
    "AuditLog",
    "InferenceLog",
    "KeyConfigurationError",
    "ProvenanceService",
    "SigningKey",
    "build_payload",
    "config_payload",
    "detections_payload",
    "export_bundle",
    "key_id_for_public_pem",
    "load_or_create_signing_key",
    "make_reexecutor",
    "make_tampered",
    "nonce_index",
    "parse_jsonl",
    "primary_failure",
    "public_key_fingerprint",
    "run_control",
    "run_tamper_demo",
    "run_tamper_suite",
    "seal",
    "to_jsonl",
    "to_record_view",
    "verify_audit_entries",
    "verify_records",
]
