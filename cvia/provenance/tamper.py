"""Tamper demonstrations: apply a realistic post-hoc manipulation to a copy of a signed log and verify it.

Each demo models an attacker who can edit the stored log (a database operator, a compromised file share, a
man-in-the-middle on an export) but does not hold the Ed25519 signing key:

* ``alter_output`` — relabel the top detection of one record (e.g. ``vehicle`` -> next class). Default: the
  output digest, record hash and signature are left as they were -> attributed to ``output_digest``. With
  ``recompute_digests=True`` the attacker also recomputes ``output.sha256`` and ``record_hash`` so every
  digest is self-consistent; only the signature exposes the change -> ``signature``.
* ``swap_model`` — replace ``model.sha256`` with the digest of another (substituted, unapproved) model while
  ``model_id``/``name`` still claim the approved one -> ``model_approved`` (with a registry; otherwise
  ``signature``).
* ``alter_config`` — change ``conf_threshold`` (raising it suppresses detections, lowering it admits more) ->
  ``config_digest`` (``signature`` with ``recompute_digests=True``).
* ``replay`` — append a byte-identical copy of an earlier valid record at the end -> ``replay``; its signature
  is valid, which is exactly why uniqueness tokens and the chain are needed.
* ``break_chain`` — delete a middle record -> ``chain_link`` (plus a sequence gap). Deleting the *newest*
  record is only detectable with a signed checkpoint (expected ``checkpoint``).

The original envelopes are never modified. Results are computed by the real verifier at run time; nothing
about the outcome is assumed.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from cvia.core.canonical import fixed
from cvia.core.schemas import TamperDemoResult
from cvia.provenance.records import config_digest, output_digest, record_hash, to_jsonl
from cvia.provenance.verify import failing_checks, normalize_approved, primary_failure, verify_records

TamperKind = Literal["alter_output", "swap_model", "alter_config", "replay", "break_chain"]
TAMPER_KINDS: tuple[str, ...] = ("alter_output", "swap_model", "alter_config", "replay", "break_chain")


def _checked_copy(envelopes: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = copy.deepcopy([dict(e) for e in envelopes])
    for i, e in enumerate(out):
        if not isinstance(e.get("payload"), dict) or not isinstance(e["payload"].get("sequence"), int):
            raise ValueError(f"envelope {i} is not a well-formed inference record")  # noqa: TRY004 - bad data
    return out


def _index_of(envs: list[dict], seq: int) -> int:
    for i, e in enumerate(envs):
        if e["payload"]["sequence"] == seq:
            return i
    raise ValueError(f"no record with sequence {seq}")


def _default_target(envs: list[dict], kind: str) -> int:
    n = len(envs)
    if kind == "replay":
        return envs[min(1, n - 1)]["payload"]["sequence"]
    if kind == "alter_output":
        order = sorted(range(n), key=lambda i: (abs(i - n // 2), i))
        for i in order:
            if envs[i]["payload"]["output"]["detections"]:
                return envs[i]["payload"]["sequence"]
    return envs[n // 2]["payload"]["sequence"]


def _substitute_digest(original: str) -> str:
    """Stand-in digest for an unapproved substitute artifact when the caller does not provide a real one."""
    return hashlib.sha256(b"cvia-tamper-demo:substituted-model:" + original.encode("ascii")).hexdigest()


def make_tampered(
    envelopes: Sequence[Mapping[str, Any]],
    kind: str,
    target_sequence: int | None = None,
    *,
    substitute_model_sha256: str | None = None,
    recompute_digests: bool = False,
) -> tuple[list[dict], str, str, str]:
    """Return ``(tampered_envelopes, title, description, expected_failure_check)``.

    ``expected_failure_check`` is the :class:`~cvia.core.schemas.VerificationCheck` name the verifier should
    report first for the tampered record.
    """
    if kind not in TAMPER_KINDS:
        raise ValueError(f"unknown tamper kind {kind!r}; expected one of {', '.join(TAMPER_KINDS)}")
    envs = _checked_copy(envelopes)
    if not envs:
        raise ValueError("cannot tamper with an empty log")
    if kind == "break_chain" and len(envs) < 3 and target_sequence is None:
        raise ValueError("break_chain needs at least 3 records to delete a middle one")
    seq = target_sequence if target_sequence is not None else _default_target(envs, kind)
    idx = _index_of(envs, seq)
    env = envs[idx]
    p = env["payload"]

    def _reseal_digests() -> None:
        if recompute_digests:
            p["output"]["sha256"] = output_digest(p["output"]["detections"])
            p["config"]["sha256"] = config_digest(p["config"]["params"])
            env["record_hash"] = record_hash(p)

    if kind == "alter_output":
        dets = p["output"]["detections"]
        classes = [c for c in p["config"]["params"].get("classes", []) if isinstance(c, str)]
        if dets:
            d = dets[0]
            old = d["label"]
            if old in classes and len(classes) > 1:
                new = classes[(classes.index(old) + 1) % len(classes)]
                d["label"] = new
                change = f"detection 1 relabelled from '{old}' to '{new}'"
            else:
                old_s = float(d["score"])
                new_s = old_s - 0.25 if old_s >= 0.5 else old_s + 0.25
                d["score"] = fixed(new_s, 6)
                change = f"detection 1 score changed from {old_s:.6f} to {new_s:.6f}"
        else:
            label = classes[0] if classes else "object"
            dets.append({"label": label, "score": fixed(0.9, 6), "bbox": [fixed(v, 2) for v in (10, 10, 20, 20)]})
            change = f"a fabricated '{label}' detection was inserted into an empty output"
        _reseal_digests()
        if recompute_digests:
            title = "Altered output with recomputed digests"
            desc = (f"Record #{seq}: {change} after sealing; the attacker also recomputed output.sha256 and the "
                    "envelope record_hash so that every digest is self-consistent. Only the Ed25519 signature, which "
                    "requires the private key, can expose the change.")
            return envs, title, desc, "signature"
        desc = (f"Record #{seq}: {change} after sealing; the output digest, record hash and signature were left as "
                "sealed. The detections no longer hash to the signed output digest.")
        return envs, "Altered inference output", desc, "output_digest"

    if kind == "swap_model":
        old = p["model"]["sha256"]
        new = (substitute_model_sha256 or _substitute_digest(old)).lower()
        if len(new) != 64 or any(c not in "0123456789abcdef" for c in new):
            raise ValueError("substitute_model_sha256 must be 64 hex characters")
        if new == old:
            raise ValueError("substitute model digest equals the recorded digest")
        p["model"]["sha256"] = new
        _reseal_digests()
        src = "the supplied substitute model" if substitute_model_sha256 else "a stand-in unapproved artifact"
        desc = (f"Record #{seq}: model.sha256 changed from {old[:12]}… to {new[:12]}… (digest of {src}) while "
                f"model_id/name still claim '{p['model']['model_id']}' — as if the output had been produced by a "
                "substituted model and relabelled as the approved one.")
        return envs, "Model substitution in a record", desc, "model_approved"

    if kind == "alter_config":
        params = p["config"]["params"]
        if "conf_threshold" not in params:
            raise ValueError("record has no conf_threshold parameter to alter")
        old = str(params["conf_threshold"])
        places = len(old.split(".")[1]) if "." in old else 4
        new = fixed(0.9 if float(old) < 0.9 else 0.05, places)
        params["conf_threshold"] = new
        _reseal_digests()
        effect = "suppressing low-confidence detections" if float(new) > float(old) else "admitting weak detections"
        if recompute_digests:
            desc = (f"Record #{seq}: conf_threshold changed from {old} to {new} ({effect}) and config.sha256 / "
                    "record_hash recomputed; only the signature exposes the change.")
            return envs, "Altered inference configuration with recomputed digests", desc, "signature"
        desc = (f"Record #{seq}: conf_threshold changed from {old} to {new} ({effect}) after sealing; the signed "
                "config digest was left unchanged.")
        return envs, "Altered inference configuration", desc, "config_digest"

    if kind == "replay":
        envs.append(copy.deepcopy(env))
        desc = (f"A byte-identical copy of the valid record #{seq} (same run_id, nonce and signature) was appended "
                "at the end of the chain, as if the same inference had happened again.")
        return envs, "Replayed record", desc, "replay"

    # break_chain
    del envs[idx]
    if idx == len(envs):  # deleted the newest record
        desc = (f"Record #{seq}, the newest record, was deleted. This is only detectable against a signed "
                "checkpoint of the log head.")
        return envs, "Deleted newest record (tail truncation)", desc, "checkpoint"
    desc = f"Record #{seq} was deleted from the middle of the chain; all remaining records are untouched."
    return envs, "Deleted record (broken chain)", desc, "chain_link"


def _fired(result) -> set[str]:
    fired: set[str] = set()
    for rv in result.records:
        fired.update(failing_checks(rv))
    for e in result.errors:
        if "checkpoint" in e or "truncation" in e:
            fired.add("checkpoint")
    return fired


def _reasons(result) -> list[str]:
    out: list[str] = []
    for rv in result.records:
        if not rv.valid:
            where = f"#{rv.sequence}" if rv.sequence is not None else f"at line {rv.index + 1}"
            out.extend(f"record {where}: {m}" for m in rv.failures)
    out.extend(result.errors)
    return out


def run_tamper_demo(
    envelopes: Sequence[Mapping[str, Any]],
    kind: str,
    public_key_pem: str,
    approved_models: Any = None,
    target_sequence: int | None = None,
    *,
    substitute_model_sha256: str | None = None,
    recompute_digests: bool = False,
    checkpoint: Mapping[str, Any] | None = None,
    store: Any = None,
    namespace: str = "provenance",
) -> TamperDemoResult:
    """Tamper a copy of ``envelopes`` and verify it with :func:`verify_records`.

    ``detected`` is true only if the chain is rejected **and** the expected check is among the failures;
    ``detected_reasons`` lists every failure, most specific first per record. If ``store`` (an
    ``ArtifactStore``) is given the tampered JSONL is saved and its URI returned for download.
    """
    envelopes = list(envelopes)
    tampered, title, desc, expected = make_tampered(
        envelopes, kind, target_sequence, substitute_model_sha256=substitute_model_sha256,
        recompute_digests=recompute_digests,
    )
    if kind == "swap_model" and expected == "model_approved":
        approved = normalize_approved(approved_models)
        sub = next((e["payload"]["model"]["sha256"] for e, o in zip(tampered, envelopes, strict=True)
                    if e["payload"]["model"]["sha256"] != o["payload"]["model"]["sha256"]), None)
        if approved is None:
            expected = "signature"
            desc += " No approved-model registry was supplied, so only the signature can expose the change."
        elif sub in approved:
            expected = "signature"
            desc += " The substitute digest is itself approved, so only the signature can expose the change."
    if target_sequence is None:
        seq = _default_target(_checked_copy(envelopes), kind)
    else:
        seq = target_sequence
    result = verify_records(tampered, public_key_pem, approved_models, checkpoint)
    fired = _fired(result)
    detected = (not result.valid) and expected in fired
    pf = primary_failure(result)
    if pf is not None and pf[1] != expected and detected:
        desc += f" (The first reported failure is '{pf[1]}'; the expected '{expected}' failure is also reported.)"
    uri = None
    if store is not None:
        data = to_jsonl(tampered)
        variant = "-recomputed" if recompute_digests else ""
        name = f"tampered-{kind}{variant}-{hashlib.sha256(data).hexdigest()[:12]}.jsonl"
        uri = store.put_bytes(namespace, name, data)
    return TamperDemoResult(
        kind=kind,
        title=title,
        description=desc,
        target_sequence=seq,
        expected_failure=expected,
        verification=result,
        detected=detected,
        detected_reasons=_reasons(result),
        tampered_log_uri=uri,
    )


def run_control(
    envelopes: Sequence[Mapping[str, Any]],
    public_key_pem: str,
    approved_models: Any = None,
    checkpoint: Mapping[str, Any] | None = None,
) -> TamperDemoResult:
    """Verify the unmodified log (kind ``none``): demonstrates the verifier does not raise false alarms."""
    result = verify_records(list(envelopes), public_key_pem, approved_models, checkpoint)
    return TamperDemoResult(
        kind="none",
        title="Unmodified log (control)",
        description="The original log is verified without modification; no failure is expected.",
        target_sequence=None,
        expected_failure="none",
        verification=result,
        detected=not result.valid,
        detected_reasons=_reasons(result),
    )


def run_tamper_suite(
    envelopes: Sequence[Mapping[str, Any]],
    public_key_pem: str,
    approved_models: Any = None,
    *,
    substitute_model_sha256: str | None = None,
    checkpoint: Mapping[str, Any] | None = None,
    include_control: bool = True,
    store: Any = None,
    namespace: str = "provenance",
) -> list[TamperDemoResult]:
    """Control + every tamper kind + the recomputed-digest variant of ``alter_output``.

    Returns an empty list for an empty log (there is nothing to tamper with, and an empty control would only
    report "no records supplied"); ``break_chain`` needs at least three records and is omitted below that.
    """
    envelopes = list(envelopes)
    out: list[TamperDemoResult] = []
    if not envelopes:
        return out
    if include_control:
        out.append(run_control(envelopes, public_key_pem, approved_models, checkpoint))
    for kind in TAMPER_KINDS:
        if kind == "break_chain" and len(envelopes) < 3:
            continue
        out.append(run_tamper_demo(envelopes, kind, public_key_pem, approved_models,
                                   substitute_model_sha256=substitute_model_sha256, checkpoint=checkpoint,
                                   store=store, namespace=namespace))
        if kind == "alter_output":
            out.append(run_tamper_demo(envelopes, kind, public_key_pem, approved_models, recompute_digests=True,
                                       checkpoint=checkpoint, store=store, namespace=namespace))
    return out


__all__ = ["TAMPER_KINDS", "TamperKind", "make_tampered", "run_control", "run_tamper_demo", "run_tamper_suite"]
