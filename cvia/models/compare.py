"""Model integrity comparison: is the candidate the reference, a re-packaged copy, an edited copy, or another model?

Checks (each a ``CheckResult`` carrying the access it requires)
---------------------------------------------------------------
============================  ============  ==================================================================
check_id                      access        what is measured
============================  ============  ==================================================================
``artifact.identity``         artifact      SHA-256 of the candidate bytes vs the reference and vs the approved
                                            registry (approval is bound to digests, see ``registry``)
``artifact.interface``        artifact      input/output signature (shapes, dtypes), decoder/input metadata,
                                            opset, producer and descriptive metadata
``whitebox.graph``            white_box     canonical, name-independent graph structure digest; op histogram
``whitebox.parameters``       white_box     per-tensor diff: L2 norms, relative change ||c-r||/||r||, max |c-r|,
                                            exact-change flag, changed elements; localised to consumer nodes and,
                                            for the output layer, to decoder channels (e.g. a class logit)
``blackbox.fingerprint``      black_box     quantised-output fingerprint + per-input decision diff on the
                                            verified battery (``fingerprint``)
``blackbox.trigger_probe``    black_box     transplant of a trigger recovered by a dataset audit, with a shuffled
                                            control patch (``trigger_probe``); needs a ``CandidateTrigger``
============================  ============  ==================================================================

Access gating: the effective access is the most restrictive of the requested ``access_level`` and the access
declared for the two models in the registry. A check that needs more returns ``status="not_assessed"`` with the
reason (e.g. "requires white-box access (graph and weights); declared access is black-box"). A check that the
deployment cannot run (PyTorch refused in public mode, runtime missing, different serialisation formats) is also
``not_assessed`` with the concrete reason. Only ONNX declares its I/O signature inside the file; for PyTorch formats
the interface can only be derived by executing the model, so under artifact-only access it is ``not_assessed``.
Nothing is estimated in place of a check that did not run.

Failures: a model file whose bytes no longer match its registration digest (or that fails validation) makes the
affected check ``status="error"``, raises a critical finding and forces verdict 0 below. A model that the runtime
cannot execute, or whose outputs cannot be decoded with the inference configuration (e.g. not a ``grid_v1``
detection tensor), makes the affected check ``status="error"`` with the runtime's message and a medium finding
(``check_error``); partial output of the failed check is discarded and the verdict rests on the remaining checks.

White-box parameter findings distinguish: identical weights around a different graph; a layout that differs for
most tensors (a different network); tensors added or removed while most correspond (e.g. operators grafted onto the
reference with their own weights); a localised edit of some tensors; a small change of most tensors (fine-tune or
numerical re-encoding); and weights that differ throughout (replaced). Parameters cover every numeric tensor of an
ONNX graph, including control-flow subgraphs and tensor-valued attributes (see ``onnx_adapter``).

Verdict rules (first match wins)
--------------------------------
0. ``inconclusive`` - a model file failed its integrity check during the comparison (its bytes no longer match
   the digest computed at registration) or failed validation; a critical finding is raised.
1. ``identical`` - the SHA-256 digests are equal (byte-identical artifacts).
2. ``substituted`` - the input/output signature differs (a different model interface).
3. With white-box evidence (per-tensor diff computed):
   a. architecture differs (graph structure or tensor layout): ``substituted`` if at least half of the reference
      tensors have no counterpart, otherwise ``modified`` (edited graph);
   b. structure and every parameter bit-identical: ``modified`` if the decoder/input metadata differs (same
      weights, different decoding), ``inconclusive`` if outputs nevertheless differ (runtime discrepancy),
      otherwise ``equivalent_behaviour`` (a re-packaged copy);
   c. some tensors changed: ``modified`` if fewer than ``localised_fraction`` (0.5) of the tensors changed
      (a localised edit) or if most changed but the median relative change is below ``derived_rel_change`` (0.2,
      a fine-tuned derivative); otherwise ``substituted`` (independently trained or replaced weights - their
      relative change is of order 1).
4. With black-box evidence only: ``equivalent_behaviour`` if the fingerprints match, or if every battery decision
   agrees and the largest matched score difference is below ``numeric_score_tol``; otherwise ``substituted``
   (black-box evidence cannot tell a replaced model from an edited one; the summary says so).
5. Otherwise ``inconclusive`` (e.g. artifact-only access to a file whose digest differs).

The trigger probe does not change the verdict class; its result is reported as its own finding. Findings are
phrased as evidence: a hash match is identity, not absence of hidden behaviour; a behavioural difference is
non-equivalence on the battery, not proof of malice; the probe tests only the recovered pattern.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from cvia.core.artifacts import ArtifactStore, get_artifact_store
from cvia.core.canonical import digest_json
from cvia.core.findings import default_disposition, finding_id, utc_now_iso
from cvia.core.schemas import (
    AssetRef,
    CandidateTrigger,
    CheckResult,
    Evidence,
    Finding,
    FingerprintSummary,
    Measurement,
    ModelComparisonResult,
    ModelInfo,
    ModelInterface,
    ParamDiffSummary,
    Severity,
    Status,
    TensorDiff,
    TriggerProbeSummary,
)
from cvia.models.adapters import (
    ModelAdapter,
    ModelExecutionError,
    ModelIntegrityError,
    ModelValidationError,
    NotAssessed,
)
from cvia.models.battery import Battery, BatteryIntegrityError, load_battery
from cvia.models.fingerprint import behavioural_fingerprint, compare_fingerprints_detailed, match_detections
from cvia.models.postprocess import InferenceConfig
from cvia.models.registry import ModelRegistry
from cvia.models.trigger_probe import ProbeParams, run_trigger_probe

DETECTOR_VERSION = "1.0"
ACCESS_RANK = {"artifact": 0, "black_box": 1, "white_box": 2}
ACCESS_TEXT = {"artifact": "artifact-only", "black_box": "black-box", "white_box": "white-box"}
NEED_TEXT = {
    "black_box": "black-box access (query the model)",
    "white_box": "white-box access (readable graph and weights)",
}
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
BASE_CHANNELS = ["objectness logit", "centre offset x", "centre offset y", "log width", "log height"]
_VOLATILE = {"comparison_id", "created_at", "registered_at", "runtime_s", "result_digest", "source_audit_id"}
_ARTIFACT_NS = re.compile(r"/api/artifacts/[A-Za-z0-9][A-Za-z0-9._-]*/")


@dataclass(frozen=True)
class CompareParams:
    localised_fraction: float = 0.5
    derived_rel_change: float = 0.2
    numeric_score_tol: float = 0.02
    max_pair_evidence: int = 6
    max_changed_elements: int = 8
    probe: ProbeParams = field(default_factory=ProbeParams)

    def as_dict(self) -> dict:
        return asdict(self)


# ============================================================================================ helpers


def _safe_ns(comparison_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]", "-", str(comparison_id))[:100].strip("-.") or "comparison"
    return s if s.startswith("cmp") else f"cmp-{s}"


def _asset(info: ModelInfo) -> AssetRef:
    return AssetRef(
        kind="model", id=info.model_id, label=f"{info.name}" + (f" v{info.version}" if info.version else "")
    )


def _short(sha: str) -> str:
    return sha[:12]


def _dims_key(shape: list) -> list:
    return [d if isinstance(d, int) else "dyn" for d in shape]


def _parse_json(s: str | None) -> object:
    if s is None:
        return None
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def _channel_names(cfg: InferenceConfig) -> list[str]:
    return BASE_CHANNELS + [f"class logit '{c}'" for c in cfg.classes]


class _Builder:
    """Accumulates checks, findings and the establishes / does-not-establish statements."""

    def __init__(self, ref: ModelInfo, cand: ModelInfo):
        self.ref, self.cand = ref, cand
        self.checks: list[CheckResult] = []
        self.findings: list[Finding] = []
        self.establishes: list[str] = []
        self.does_not: list[str] = []

    def snapshot(self) -> tuple[int, int, int, int]:
        return len(self.checks), len(self.findings), len(self.establishes), len(self.does_not)

    def rollback(self, snap: tuple[int, int, int, int]) -> None:
        """Discard partial output of a check that raised (so a failed check never leaves half a result)."""
        del (
            self.checks[snap[0] :],
            self.findings[snap[1] :],
            self.establishes[snap[2] :],
            self.does_not[snap[3] :],
        )

    def check(
        self,
        check_id: str,
        title: str,
        access: str,
        status: str,
        summary: str,
        outcome: str | None = None,
        reason: str | None = None,
        details: dict | None = None,
    ) -> CheckResult:
        c = CheckResult(
            check_id=check_id,
            title=title,
            access_required=access,
            status=status,
            outcome=outcome,
            summary=summary,
            not_assessed_reason=reason,
            details=details or {},
        )
        self.checks.append(c)
        if status == Status.NOT_ASSESSED.value:
            self.does_not.append(f"{title}: not assessed - {reason}")
            self.finding(
                check_id,
                f"{title} not assessed",
                reason or summary,
                access,
                Severity.INFO,
                0.0,
                status=Status.NOT_ASSESSED,
                tags=["not_assessed"],
            )
        return c

    def finding(
        self,
        check_id: str,
        title: str,
        reason: str,
        access: str,
        severity: Severity,
        confidence: float,
        measurements: list[Measurement] | None = None,
        evidence: list[Evidence] | None = None,
        extra_assets: list[AssetRef] | None = None,
        status: Status = Status.COMPUTED,
        tags: list[str] | None = None,
        subject: str = "",
    ) -> Finding:
        f = Finding(
            id=finding_id(f"model.{check_id}", self.ref.sha256, self.cand.sha256, subject or title),
            capability="model",
            detector=f"model.{check_id}",
            detector_version=DETECTOR_VERSION,
            title=title,
            reason=reason,
            assets=[_asset(self.cand), _asset(self.ref)] + list(extra_assets or []),
            measurements=measurements or [],
            evidence=evidence or [],
            severity=severity,
            confidence=float(max(0.0, min(1.0, confidence))),
            disposition=default_disposition(severity, confidence),
            status=status,
            access_required=access,
            tags=tags or [],
        )
        self.findings.append(f)
        return f


def _effective_access(requested: str, ref: ModelInfo, cand: ModelInfo) -> tuple[str, str]:
    levels = [
        (requested, "requested for this comparison"),
        (ref.access_level, f"declared for reference '{ref.model_id}'"),
        (cand.access_level, f"declared for candidate '{cand.model_id}'"),
    ]
    eff = min(levels, key=lambda x: ACCESS_RANK[x[0]])[0]
    sources = [src for lvl, src in levels if lvl == eff]
    return eff, "; ".join(sources)


def _gate(need: str, effective: str, source: str) -> str | None:
    if ACCESS_RANK[effective] >= ACCESS_RANK[need]:
        return None
    return f"requires {NEED_TEXT[need]}; declared access is {ACCESS_TEXT[effective]} ({source})"


def _image_data(uri: str | None, w: int, h: int, dets: list, highlight: set[int], note: str = "") -> dict:
    return {
        "image_uri": uri,
        "width": w,
        "height": h,
        "annotations": [
            {
                "bbox": list(d.bbox),
                "label": d.label,
                "highlight": i in highlight,
                "note": f"{note}{d.score:.2f}",
            }
            for i, d in enumerate(dets)
        ],
        "regions": [],
    }


# ============================================================================================ checks


def _check_identity(b: _Builder, registry: ModelRegistry) -> dict:
    ref, cand = b.ref, b.cand
    approved = registry.approved_digests()
    same = ref.sha256 == cand.sha256
    cand_ap, ref_ap = approved.get(cand.sha256), approved.get(ref.sha256)
    details = {
        "reference_sha256": ref.sha256,
        "candidate_sha256": cand.sha256,
        "identical": same,
        "reference_approved": ref_ap is not None,
        "candidate_approved": cand_ap is not None,
        "candidate_approved_as": cand_ap,
        "reference_size_bytes": ref.size_bytes,
        "candidate_size_bytes": cand.size_bytes,
        "n_approved_digests": len(approved),
    }
    if same:
        summary = f"Candidate is byte-identical to the reference (SHA-256 {_short(cand.sha256)}...)" + (
            "; the digest is in the approved registry."
            if cand_ap
            else "; the digest is not in the approved registry."
        )
        b.check(
            "artifact.identity",
            "Artifact identity (SHA-256)",
            "artifact",
            "computed",
            summary,
            "match",
            details=details,
        )
        which = "the approved artifact" if ref_ap else "the reference artifact"
        b.establishes.append(
            "SHA-256 match: the candidate file is byte-identical to the reference artifact"
            + (" (an approved artifact)." if ref_ap else " (which is not itself approved).")
        )
        b.does_not.append(
            f"A matching SHA-256 proves byte-identity with {which}; it does not prove that {which} is "
            "free of hidden behaviour (e.g. a backdoor already present when it was approved or built)."
        )
        b.finding(
            "artifact.identity",
            "Candidate is byte-identical to the reference artifact",
            f"The SHA-256 of the candidate file ({cand.sha256}) equals that of the reference. Identity with "
            f"{which} is established; hidden behaviour already present in it would not be detected by this "
            "check.",
            "artifact",
            Severity.INFO,
            1.0,
            measurements=[
                Measurement(
                    name="candidate_sha256",
                    value=cand.sha256,
                    threshold=ref.sha256,
                    comparator="==",
                    description="must equal the reference digest",
                )
            ],
        )
    else:
        ap_txt = (
            f"in the approved registry as '{cand_ap['model_id']}'"
            if cand_ap
            else "NOT in the approved registry"
        )
        summary = (
            f"Candidate SHA-256 {_short(cand.sha256)}... differs from the reference "
            f"{_short(ref.sha256)}...; the candidate digest is {ap_txt}."
        )
        b.check(
            "artifact.identity",
            "Artifact identity (SHA-256)",
            "artifact",
            "computed",
            summary,
            "mismatch",
            details=details,
        )
        b.establishes.append(
            "SHA-256 mismatch: the candidate file is not the reference artifact (any byte "
            "difference, including metadata only, changes the digest)."
        )
        b.does_not.append(
            "A digest mismatch alone does not show that behaviour differs: a re-export or a metadata "
            "edit also changes the digest."
        )
        if cand_ap is None:
            b.establishes.append(
                "The candidate digest is not in the approved registry: it has not been approved "
                "for deployment in this form."
            )
            b.finding(
                "artifact.identity",
                "Candidate model is not an approved artifact",
                f"The candidate's SHA-256 ({cand.sha256}) is not among the {len(approved)} approved digests "
                f"and differs from the reference ({ref.sha256}). Deploying it would run an artifact that has "
                "not passed acceptance; the checks below characterise how it differs.",
                "artifact",
                Severity.MEDIUM,
                1.0,
                measurements=[
                    Measurement(
                        name="candidate_digest_approved",
                        value=False,
                        threshold=True,
                        comparator="==",
                        description="candidate digest in approved registry",
                    )
                ],
            )
        else:
            b.finding(
                "artifact.identity",
                "Candidate differs from the reference but is itself approved",
                f"The candidate's SHA-256 is approved as '{cand_ap['model_id']}'.",
                "artifact",
                Severity.INFO,
                1.0,
            )
    if ref_ap is None:
        b.finding(
            "artifact.reference",
            "Reference model is not an approved artifact",
            f"The reference '{ref.model_id}' (SHA-256 {ref.sha256}) is not in the approved registry, so this "
            "comparison relates the candidate to an unapproved baseline.",
            "artifact",
            Severity.LOW,
            1.0,
        )
    return {"same": same, "candidate_approved": cand_ap is not None}


def _check_interface(
    b: _Builder, ref_ad: ModelAdapter, cand_ad: ModelAdapter, effective: str, source: str
) -> dict:
    title = "Interface and signature"
    undeclared = [i for i in (b.ref, b.cand) if i.format != "onnx"]
    if effective == "artifact" and undeclared:
        # ONNX declares its I/O signature in the file; PyTorch formats do not, and deriving it means running the
        # model - more than artifact-only access permits.
        who = ", ".join(f"'{i.model_id}' ({i.format})" for i in undeclared)
        b.check(
            "artifact.interface",
            title,
            "artifact",
            "not_assessed",
            "interface not derivable from the file alone",
            reason=f"{who} declares no input/output signature in the file; deriving it requires executing the "
            f"model, i.e. black-box access; declared access is {ACCESS_TEXT[effective]} ({source})",
        )
        return {"io_mismatch": False, "decoder_mismatch": False, "assessed": False}
    try:
        ri, ci = ref_ad.interface(), cand_ad.interface()
    except NotAssessed as e:
        b.check(
            "artifact.interface",
            title,
            "artifact",
            "not_assessed",
            "interface could not be read",
            reason=e.reason,
        )
        return {"io_mismatch": False, "decoder_mismatch": False, "assessed": False}
    return _compare_interfaces(b, ri, ci)


def _compare_interfaces(b: _Builder, ri: ModelInterface, ci: ModelInterface) -> dict:
    def sig(specs):
        return [(_dims_key(s.shape), s.dtype) for s in specs]

    io_mismatch = sig(ri.inputs) != sig(ci.inputs) or sig(ri.outputs) != sig(ci.outputs)
    names_differ = [s.name for s in ri.inputs + ri.outputs] != [s.name for s in ci.inputs + ci.outputs]
    semantic_keys = ("cvia.decoder", "cvia.input")
    decoder_diff = [
        {"key": k, "reference": _parse_json(ri.metadata.get(k)), "candidate": _parse_json(ci.metadata.get(k))}
        for k in semantic_keys
        if _parse_json(ri.metadata.get(k)) != _parse_json(ci.metadata.get(k))
    ]
    other_keys = sorted((set(ri.metadata) | set(ci.metadata)) - set(semantic_keys) - {"cvia.metadata_source"})
    meta_diff = [
        {"key": k, "reference": ri.metadata.get(k), "candidate": ci.metadata.get(k)}
        for k in other_keys
        if ri.metadata.get(k) != ci.metadata.get(k)
    ]
    descr = []
    if ri.opset != ci.opset:
        descr.append({"key": "opset", "reference": ri.opset, "candidate": ci.opset})
    if ri.producer != ci.producer:
        descr.append({"key": "producer", "reference": ri.producer, "candidate": ci.producer})
    if names_differ:
        descr.append(
            {
                "key": "tensor names",
                "reference": [s.name for s in ri.inputs + ri.outputs],
                "candidate": [s.name for s in ci.inputs + ci.outputs],
            }
        )
    descriptive = meta_diff + descr
    details = {
        "reference": ri.model_dump(),
        "candidate": ci.model_dump(),
        "io_signature_equal": not io_mismatch,
        "decoder_metadata_differences": decoder_diff,
        "descriptive_differences": descriptive,
    }
    if io_mismatch:
        outcome = "mismatch"
        summary = "Input/output signature differs from the reference."
    elif decoder_diff:
        outcome = "mismatch"
        summary = f"Same I/O signature, but decoder/input metadata differs ({', '.join(d['key'] for d in decoder_diff)})."
    elif descriptive:
        outcome = "warn"
        summary = (
            f"Same I/O signature and decoder configuration; descriptive differences: "
            f"{', '.join(str(d['key']) for d in descriptive)}."
        )
    else:
        outcome = "match"
        summary = "Same I/O signature, decoder configuration, opset, producer and metadata."
    b.check(
        "artifact.interface",
        "Interface and signature",
        "artifact",
        "computed",
        summary,
        outcome,
        details=details,
    )
    rows = [
        [
            d["key"],
            json.dumps(d["reference"], sort_keys=True, default=str)[:300],
            json.dumps(d["candidate"], sort_keys=True, default=str)[:300],
        ]
        for d in decoder_diff + descriptive
    ]
    table = Evidence(
        kind="table",
        title="Interface differences",
        data={"columns": ["field", "reference", "candidate"], "rows": rows},
    )
    if io_mismatch:
        b.establishes.append("The candidate exposes a different input/output signature than the reference.")
        b.finding(
            "artifact.interface",
            "Model interface differs from the reference",
            "The input/output tensor shapes or types differ, so the candidate cannot be a drop-in copy of the "
            "reference; downstream decoding may misinterpret its outputs.",
            "artifact",
            Severity.HIGH,
            0.95,
            evidence=[
                Evidence(
                    kind="diff",
                    title="I/O signature",
                    data={
                        "before": sig(ri.inputs) + sig(ri.outputs),
                        "after": sig(ci.inputs) + sig(ci.outputs),
                        "fields": ["inputs", "outputs"],
                    },
                )
            ],
        )
    elif decoder_diff:
        b.establishes.append(
            "The decoder/input metadata differs: identical raw outputs would be decoded differently "
            "(e.g. class list or order, stride, anchor, input size)."
        )
        b.finding(
            "artifact.interface",
            "Decoder configuration embedded in the model differs",
            "The model carries different decoding metadata than the reference "
            f"({', '.join(d['key'] for d in decoder_diff)}). Relabelling or re-scaling through metadata changes "
            "decoded detections without touching any weight.",
            "artifact",
            Severity.HIGH,
            0.9,
            evidence=[table],
        )
    else:
        b.establishes.append("The input/output signature and decoder configuration match the reference.")
        if descriptive:
            b.finding(
                "artifact.interface",
                "Only descriptive metadata differs",
                "Version strings, producer or tensor names differ; these fields do not affect computation but "
                "they do change the file digest.",
                "artifact",
                Severity.INFO,
                1.0,
                evidence=[table],
            )
    b.does_not.append("A matching interface does not imply matching weights or behaviour.")
    return {
        "io_mismatch": io_mismatch,
        "decoder_mismatch": bool(decoder_diff),
        "assessed": True,
        "descriptive": [d["key"] for d in descriptive],
        "candidate_metadata": dict(ci.metadata),
    }


def _check_graph(
    b: _Builder, ref_ad: ModelAdapter, cand_ad: ModelAdapter, gate: str | None, formats_differ: str | None
) -> dict:
    title = "Graph structure"
    reason = gate or formats_differ
    if reason:
        b.check(
            "whitebox.graph",
            title,
            "white_box",
            "not_assessed",
            "graph structure not compared",
            reason=reason,
        )
        return {"assessed": False}
    try:
        gr, gc = ref_ad.graph_summary(), cand_ad.graph_summary()
    except NotAssessed as e:
        b.check("whitebox.graph", title, "white_box", "not_assessed", "graph not readable", reason=e.reason)
        return {"assessed": False}
    equal = gr["structure_sha256"] == gc["structure_sha256"]
    ops = sorted(set(gr["op_types"]) | set(gc["op_types"]))
    op_delta = {
        k: {"reference": gr["op_types"].get(k, 0), "candidate": gc["op_types"].get(k, 0)}
        for k in ops
        if gr["op_types"].get(k, 0) != gc["op_types"].get(k, 0)
    }
    first_diff = None
    if not equal:
        for i, (x, y) in enumerate(zip(gr["nodes"], gc["nodes"])):
            if x != y:
                first_diff = {"index": i, "reference": x, "candidate": y}
                break
        if first_diff is None:
            first_diff = {
                "index": min(len(gr["nodes"]), len(gc["nodes"])),
                "reference": None,
                "candidate": None,
            }
    details = {
        "reference_structure_sha256": gr["structure_sha256"],
        "candidate_structure_sha256": gc["structure_sha256"],
        "reference_nodes": gr["n_nodes"],
        "candidate_nodes": gc["n_nodes"],
        "op_type_differences": op_delta,
        "first_difference": first_diff,
        "op_types": gr["op_types"],
        "reference_cost_estimate": gr.get("cost"),
        "candidate_cost_estimate": gc.get("cost"),
    }
    if equal:
        summary = f"Identical graph structure ({gr['n_nodes']} nodes, structure digest {_short(gr['structure_sha256'])}...)."
        b.check("whitebox.graph", title, "white_box", "computed", summary, "match", details=details)
        b.establishes.append(
            "The computation graph (operators, attributes, wiring) is structurally identical to the "
            "reference."
        )
        b.does_not.append("Identical graph structure says nothing about the weights it is evaluated with.")
    else:
        summary = (
            f"Graph structure differs: {gr['n_nodes']} vs {gc['n_nodes']} nodes; first difference at node "
            f"{first_diff['index'] if first_diff else '?'}."
        )
        b.check("whitebox.graph", title, "white_box", "computed", summary, "mismatch", details=details)
        b.establishes.append("The computation graph differs structurally from the reference.")
        rows = [[k, v["reference"], v["candidate"]] for k, v in op_delta.items()]
        b.finding(
            "whitebox.graph",
            "Model graph structure differs from the reference",
            f"The canonical structure digests differ ({_short(gr['structure_sha256'])} vs "
            f"{_short(gc['structure_sha256'])}); operators were added, removed, re-wired or re-configured. "
            "Inserted operators can implement behaviour absent from the approved model.",
            "white_box",
            Severity.HIGH,
            0.9,
            measurements=[
                Measurement(name="reference_nodes", value=gr["n_nodes"]),
                Measurement(name="candidate_nodes", value=gc["n_nodes"]),
            ],
            evidence=[
                Evidence(
                    kind="table",
                    title="Operator count differences",
                    data={"columns": ["op_type", "reference", "candidate"], "rows": rows},
                ),
                Evidence(
                    kind="diff",
                    title="First differing node",
                    data={
                        "before": first_diff["reference"] if first_diff else None,
                        "after": first_diff["candidate"] if first_diff else None,
                        "fields": ["op", "in", "attrs"],
                    },
                ),
            ],
        )
    return {"assessed": True, "equal": equal, "summary_ref": gr, "summary_cand": gc}


def _match_tensors(
    pr: dict, pc: dict, gr: dict | None, gc: dict | None, structure_equal: bool | None
) -> tuple[list[tuple[str, str]], list[str], list[str], str]:
    if set(pr) == set(pc):
        order = [k for k in (gr or {}).get("param_order", []) if k in pr] or sorted(pr)
        order += [k for k in sorted(pr) if k not in set(order)]
        return [(k, k) for k in order], [], [], "tensors matched by name"
    if structure_equal and gr and gc:
        ro = [k for k in gr["param_order"] if k in pr]
        co = [k for k in gc["param_order"] if k in pc]
        if len(ro) == len(co) and len(ro) == len(pr) and len(co) == len(pc):
            return list(zip(ro, co)), [], [], "tensor names differ; tensors matched by graph position"
    common = [k for k in ((gr or {}).get("param_order") or sorted(pr)) if k in pc]
    common += [k for k in sorted(pr) if k in pc and k not in set(common)]
    only_r = [k for k in sorted(pr) if k not in pc]
    only_c = [k for k in sorted(pc) if k not in pr]
    return [(k, k) for k in common], only_r, only_c, "tensor sets differ; common tensors matched by name"


def _check_parameters(
    b: _Builder,
    ref_ad: ModelAdapter,
    cand_ad: ModelAdapter,
    gate: str | None,
    formats_differ: str | None,
    graph: dict,
    cand_cfg: InferenceConfig,
    p: CompareParams,
) -> dict:
    title = "Parameter comparison (per tensor)"
    reason = gate or formats_differ
    if reason:
        b.check(
            "whitebox.parameters",
            title,
            "white_box",
            "not_assessed",
            "parameters not compared",
            reason=reason,
        )
        return {"assessed": False}
    try:
        pr, pc = ref_ad.parameters(), cand_ad.parameters()
    except NotAssessed as e:
        b.check(
            "whitebox.parameters", title, "white_box", "not_assessed", "weights not readable", reason=e.reason
        )
        return {"assessed": False}
    gr, gc = graph.get("summary_ref"), graph.get("summary_cand")
    pairs, only_r, only_c, how = _match_tensors(pr, pc, gr, gc, graph.get("equal"))
    out_nodes = set((gc or {}).get("output_producers", {}).values())
    consumers = (gc or {}).get("consumers", {})
    try:
        n_out_ch = int(cand_ad.interface().outputs[0].shape[1])  # type: ignore[arg-type]
    except (NotAssessed, IndexError, TypeError, ValueError):
        n_out_ch = -1
    channel_names = _channel_names(cand_cfg)
    tensors: list[TensorDiff] = []
    changes: list[dict] = []
    rel_changes: list[float] = []
    shape_mismatch = 0
    for rk, ck in pairs:
        a = np.asarray(pr[rk])
        c = np.asarray(pc[ck])
        name = rk if rk == ck else f"{rk} ~ {ck}"
        if a.shape != c.shape:
            shape_mismatch += 1
            tensors.append(
                TensorDiff(
                    name=name,
                    shape=[int(x) for x in a.shape],
                    ref_l2=None,
                    cand_l2=None,
                    rel_change=None,
                    max_abs_diff=None,
                    changed=True,
                    note=f"shape differs: {list(a.shape)} vs {list(c.shape)}",
                )
            )
            continue
        a64, c64 = a.astype(np.float64).ravel(), c.astype(np.float64).ravel()
        d = c64 - a64
        rl2, cl2, dl2 = float(np.linalg.norm(a64)), float(np.linalg.norm(c64)), float(np.linalg.norm(d))
        changed = not np.array_equal(a, c)
        rel = dl2 / rl2 if rl2 > 0 else (0.0 if dl2 == 0 else None)
        mad = float(np.max(np.abs(d))) if d.size else 0.0
        note = "Constant node" if rk.endswith(" (Constant)") else ""
        if changed:
            if rel is not None:
                rel_changes.append(rel)
            nz = np.flatnonzero(d != 0)
            top = nz[np.argsort(-np.abs(d[nz]), kind="stable")[: p.max_changed_elements]]
            feeds_output = any(u["node"] in out_nodes for u in consumers.get(ck, []))
            maps_channels = feeds_output and a.ndim >= 1 and a.shape[0] == n_out_ch == len(channel_names)
            elems = []
            for flat in top:
                idx = [int(v) for v in np.unravel_index(int(flat), a.shape)] if a.ndim else []
                e = {
                    "index": idx,
                    "reference": round(float(a64[flat]), 6),
                    "candidate": round(float(c64[flat]), 6),
                    "delta": round(float(d[flat]), 6),
                }
                if maps_channels and idx:
                    e["output_channel"] = channel_names[idx[0]]
                elems.append(e)
            chans = sorted({e["output_channel"] for e in elems if "output_channel" in e})
            changes.append(
                {
                    "tensor": name,
                    "shape": list(a.shape),
                    "n_elements": int(a.size),
                    "n_changed_elements": int(nz.size),
                    "fraction_changed": round(nz.size / max(1, a.size), 6),
                    "rel_change": None if rel is None else round(rel, 6),
                    "max_abs_diff": round(mad, 6),
                    "consumers": consumers.get(ck, []),
                    "feeds_output_layer": feeds_output,
                    "output_channels": chans,
                    "top_changes": elems,
                }
            )
            if chans:
                note = (note + "; " if note else "") + "output channel(s): " + ", ".join(chans)
        tensors.append(
            TensorDiff(
                name=name,
                shape=[int(x) for x in a.shape],
                ref_l2=round(rl2, 6),
                cand_l2=round(cl2, 6),
                rel_change=None if rel is None else round(rel, 6),
                max_abs_diff=round(mad, 6),
                changed=changed,
                note=note,
            )
        )
    for k in only_r:
        tensors.append(
            TensorDiff(
                name=k,
                shape=[int(x) for x in np.shape(pr[k])],
                ref_l2=round(float(np.linalg.norm(np.asarray(pr[k], np.float64))), 6),
                cand_l2=None,
                rel_change=None,
                max_abs_diff=None,
                changed=True,
                note="only in reference",
            )
        )
    for k in only_c:
        tensors.append(
            TensorDiff(
                name=k,
                shape=[int(x) for x in np.shape(pc[k])],
                ref_l2=None,
                cand_l2=round(float(np.linalg.norm(np.asarray(pc[k], np.float64))), 6),
                rel_change=None,
                max_abs_diff=None,
                changed=True,
                note="only in candidate",
            )
        )
    n_ref = len(pr)
    n_changed = sum(1 for t in tensors if t.changed)
    unmatched_frac = (len(only_r) + shape_mismatch) / max(1, n_ref)
    arch_identical = bool(graph.get("equal", True)) and not only_r and not only_c and shape_mismatch == 0
    identical = n_changed == 0 and arch_identical
    frac = n_changed / max(1, len(tensors))
    median_rel = float(np.median(rel_changes)) if rel_changes else 0.0
    arch_notes = (
        f"{how}; graph structure {'identical' if graph.get('equal') else 'differs' if graph.get('assessed') else 'not compared'}"
        + (f"; {len(only_r)} tensor(s) only in reference" if only_r else "")
        + (f"; {len(only_c)} tensor(s) only in candidate" if only_c else "")
        + (f"; {shape_mismatch} shape mismatch(es)" if shape_mismatch else "")
    )
    summary_model = ParamDiffSummary(
        n_tensors=len(tensors),
        n_changed=n_changed,
        identical=identical,
        architecture_identical=arch_identical,
        architecture_notes=arch_notes,
        tensors=tensors,
    )
    total_params = int(sum(np.asarray(v).size for v in pr.values()))
    changed_params = int(sum(ch["n_changed_elements"] for ch in changes))
    details = {
        "matching": how,
        "n_tensors": len(tensors),
        "n_changed": n_changed,
        "fraction_changed": round(frac, 6),
        "median_rel_change_of_changed": round(median_rel, 6),
        "n_parameters": total_params,
        "n_changed_parameters": changed_params,
        "changes": changes[:50],
        "only_in_reference": only_r[:50],
        "only_in_candidate": only_c[:50],
        "unmatched_fraction": round(unmatched_frac, 6),
    }
    ev_rows = [
        [t.name, "x".join(map(str, t.shape)), t.rel_change, t.max_abs_diff, t.note]
        for t in tensors
        if t.changed
    ][:40]
    table = Evidence(
        kind="table",
        title="Changed parameter tensors",
        data={"columns": ["tensor", "shape", "relative change", "max |delta|", "note"], "rows": ev_rows},
    )
    if identical:
        summary = f"All {len(tensors)} parameter tensors ({total_params} values) are bit-identical ({how})."
        b.check("whitebox.parameters", title, "white_box", "computed", summary, "match", details=details)
        if graph.get("assessed") and graph.get("equal"):
            b.establishes.append(
                f"All {len(tensors)} parameter tensors are bit-identical to the reference; with an "
                "identical graph and decoder configuration the candidate computes the same function."
            )
        else:
            b.establishes.append(
                f"All {len(tensors)} parameter tensors are bit-identical to the reference (the graph that uses "
                "them was not compared, so identical computation is not established by this check)."
            )
        b.does_not.append(
            "Parameter identity with the reference inherits the reference's properties; it does not "
            "show that the reference itself is free of hidden behaviour."
        )
        b.finding(
            "whitebox.parameters",
            "Parameters are bit-identical to the reference",
            f"Every one of the {len(tensors)} weight tensors equals the reference exactly; differences between the "
            "files are confined to packaging or metadata.",
            "white_box",
            Severity.INFO,
            1.0,
            measurements=[Measurement(name="changed_tensors", value=0, threshold=0, comparator="==")],
        )
        return {
            "assessed": True,
            "summary": summary_model,
            "identical": True,
            "arch_identical": True,
            "fraction_changed": 0.0,
            "median_rel": 0.0,
            "unmatched_fraction": 0.0,
            "changes": [],
        }
    layout_same = not only_r and not only_c and shape_mismatch == 0
    n_matched_changed = len(changes) + shape_mismatch  # corresponding tensors whose values or shape differ
    names = ", ".join(ch["tensor"] for ch in changes[:3]) + (" ..." if len(changes) > 3 else "")
    loc = ""
    if changes and len(changes) <= 3:
        parts = []
        for ch in changes:
            s = f"{ch['tensor']}: {ch['n_changed_elements']}/{ch['n_elements']} values"
            if ch["output_channels"]:
                te = ch["top_changes"][0]
                s += (
                    f", output channel {', '.join(ch['output_channels'])}"
                    f" ({te['reference']:.4f} -> {te['candidate']:.4f})"
                )
            parts.append(s)
        loc = "; ".join(parts)
    layout_parts = []
    if only_c:
        layout_parts.append(
            f"{len(only_c)} tensor(s) only in the candidate ({', '.join(only_c[:3])}{' ...' if len(only_c) > 3 else ''})"
        )
    if only_r:
        layout_parts.append(
            f"{len(only_r)} tensor(s) only in the reference ({', '.join(only_r[:3])}{' ...' if len(only_r) > 3 else ''})"
        )
    if shape_mismatch:
        layout_parts.append(f"{shape_mismatch} tensor(s) with a different shape")
    layout_txt = "; ".join(layout_parts)
    rel_txt = f"; median relative change {median_rel:.3g}" if len(rel_changes) > 1 else ""
    if n_changed == 0:  # every tensor bit-identical, but the graph structure differs (see the graph check)
        summary = (
            f"All {len(tensors)} parameter tensors ({total_params} values) are bit-identical ({how}); the graph "
            "structure differs (see the graph check)."
        )
    else:
        summary = (
            f"{n_changed} of {len(tensors)} tensors differ ({changed_params} of {total_params} values changed in "
            f"corresponding tensors{rel_txt})"
            + (f": {loc}" if loc else f": {names}" if names else "")
            + (f"; {layout_txt}" if layout_txt else "")
            + "."
        )
    b.check(
        "whitebox.parameters",
        title,
        "white_box",
        "computed",
        summary,
        "match" if n_changed == 0 else "mismatch",
        details=details,
    )
    b.does_not.append(
        "A parameter difference shows that the weights were changed, not why: it cannot by itself "
        "distinguish a benign fix from tampering or show whether a backdoor was introduced."
    )
    meas = [
        Measurement(
            name="changed_tensors",
            value=n_changed,
            threshold=0,
            comparator=">",
            description="tensors with any value different from the reference, or without a counterpart",
        ),
        Measurement(
            name="fraction_tensors_changed",
            value=round(frac, 4),
            threshold=p.localised_fraction,
            comparator="<",
            description="below this the change counts as localised",
        ),
        Measurement(
            name="median_relative_change",
            value=round(median_rel, 6),
            threshold=p.derived_rel_change,
            comparator="<",
            description="||cand - ref|| / ||ref|| over changed corresponding tensors",
        ),
        Measurement(
            name="unmatched_fraction",
            value=round(unmatched_frac, 4),
            threshold=0.5,
            comparator=">=",
            description="reference tensors without a same-shaped counterpart; at or above this: a different model",
        ),
    ]
    ref_word = "an approved" if b.ref.approved else "the reference"
    if n_changed == 0:
        b.establishes.append(
            f"All {len(tensors)} parameter tensors are bit-identical to the reference, but the graph that uses "
            "them differs structurally."
        )
        b.finding(
            "whitebox.parameters",
            "Same weights, different graph",
            f"Every one of the {len(tensors)} weight tensors equals the reference exactly while the computation "
            "graph differs (see the graph structure check): operators or their configuration were changed around "
            f"{ref_word} model's weights.",
            "white_box",
            Severity.HIGH,
            0.9,
            measurements=meas,
        )
    elif not layout_same and unmatched_frac >= 0.5:
        b.establishes.append(
            "The parameter layout differs from the reference for most tensors: a different model."
        )
        b.finding(
            "whitebox.parameters",
            "Parameter layout differs from the reference",
            f"{arch_notes}. With most of the reference's tensors lacking a counterpart, the candidate is not an "
            "edit of the reference but a different network that requires full acceptance testing.",
            "white_box",
            Severity.MEDIUM,
            0.9,
            measurements=meas,
            evidence=[table],
        )
    elif not layout_same:
        kept = f" ({loc or names})" if changes else " (all others bit-identical)"
        b.establishes.append(
            f"The candidate keeps most of the reference's parameter tensors but its layout was altered: {layout_txt}; "
            f"{n_matched_changed} corresponding tensor(s) changed."
        )
        b.finding(
            "whitebox.parameters",
            f"{'Approved' if b.ref.approved else 'Reference'} model altered: parameter tensors added or removed",
            f"Relative to {ref_word} model the candidate has {layout_txt}; of the corresponding tensors "
            f"{n_matched_changed} changed{kept}. Operators grafted onto an approved network with their own weights "
            "can implement behaviour that the approved model does not have (for example a branch that reacts to a "
            "specific pattern); the alteration must be justified before deployment.",
            "white_box",
            Severity.HIGH,
            0.9,
            measurements=meas,
            evidence=[table],
        )
    elif frac < p.localised_fraction or median_rel < p.derived_rel_change:
        localised = frac < p.localised_fraction
        arch = "the reference's architecture" if graph.get("equal") else "the reference's parameter layout"
        tiny = median_rel < 1e-3
        if localised:
            b.establishes.append(
                f"The change is localised: {n_changed} of {len(tensors)} tensors ({names}) differ while the rest "
                "are bit-identical, i.e. the candidate is the reference with edited parameters."
            )
        else:
            b.establishes.append(
                f"Most tensors changed but only slightly (median relative change {median_rel:.3g}): consistent with "
                + (
                    "a numerical re-encoding (e.g. precision conversion) or fine-tuning of the reference."
                    if tiny
                    else "fine-tuning of the reference."
                )
            )
        what = loc or names
        if localised:
            f_title = (
                f"{'Approved' if b.ref.approved else 'Reference'} model's parameters edited: {n_changed} of "
                f"{len(tensors)} tensors changed ({names})"
            )
            f_reason = (
                f"The candidate has {arch} and all other weights bit-identical, but {what}. A localised edit of "
                f"{ref_word} model's parameters is consistent with tampering after that model was released (or an "
                "undocumented patch); it must be justified before deployment."
            )
        else:
            f_title = "Reference weights modified throughout (all or most tensors slightly changed)"
            f_reason = (
                f"{n_changed} of {len(tensors)} tensors differ with a median relative change of {median_rel:.3g} "
                f"(below the {p.derived_rel_change} bound used for derived models); the candidate appears derived "
                "from the reference - "
                + (
                    "possibly a numerical re-encoding, possibly further training"
                    if tiny
                    else "most likely by further training on data that has not been reviewed"
                )
                + ". The behavioural checks show whether the change matters on the battery."
            )
        b.finding(
            "whitebox.parameters",
            f_title,
            f_reason,
            "white_box",
            Severity.HIGH,
            0.95 if localised else 0.8,
            measurements=meas,
            evidence=[
                table,
                Evidence(
                    kind="code",
                    title="Changed values (largest first)",
                    data={"text": json.dumps(changes[:5], indent=1, default=str)[:4000]},
                ),
            ],
        )
    else:
        b.establishes.append(
            f"{n_changed} of {len(tensors)} tensors differ with median relative change {median_rel:.3g} (above the "
            f"{p.derived_rel_change} bound used for derived models): independently trained or replaced weights, not "
            "an edit of the reference."
        )
        b.finding(
            "whitebox.parameters",
            "Weights differ throughout: a different model",
            f"{n_changed} of {len(tensors)} tensors differ with a median relative change of {median_rel:.3g}, above "
            f"the {p.derived_rel_change} bound used for edits and fine-tunes. The candidate is a different set of "
            "weights that requires full acceptance testing; its training data and process are not attested by the "
            "reference's approval.",
            "white_box",
            Severity.MEDIUM,
            0.9,
            measurements=meas,
            evidence=[table],
        )
    return {
        "assessed": True,
        "summary": summary_model,
        "identical": False,
        "arch_identical": arch_identical,
        "layout_same": layout_same,
        "fraction_changed": frac,
        "median_rel": median_rel,
        "unmatched_fraction": unmatched_frac,
        "changes": changes,
        "layout_text": layout_txt,
        "n_matched_changed": n_matched_changed,
    }


def _check_fingerprint(
    b: _Builder,
    ref_ad: ModelAdapter,
    cand_ad: ModelAdapter,
    battery: Battery | None,
    battery_error: str | None,
    gate: str | None,
    cfg: InferenceConfig | None,
    p: CompareParams,
) -> dict:
    title = "Behavioural fingerprint (reference battery)"
    if gate:
        b.check(
            "blackbox.fingerprint", title, "black_box", "not_assessed", "behaviour not compared", reason=gate
        )
        return {"assessed": False}
    if battery is None:
        b.check(
            "blackbox.fingerprint",
            title,
            "black_box",
            "error",
            f"reference battery unavailable: {battery_error}",
            details={"error": battery_error},
        )
        b.finding(
            "blackbox.fingerprint",
            "Reference battery failed integrity verification",
            f"Behavioural checks were refused because the battery could not be verified: {battery_error}",
            "black_box",
            Severity.HIGH,
            0.9,
            tags=["battery_integrity"],
        )
        return {"assessed": False}
    t0 = time.perf_counter()
    try:
        fr = behavioural_fingerprint(ref_ad, battery, cfg)
        fc = fr if cand_ad is ref_ad else behavioural_fingerprint(cand_ad, battery, cfg)
    except NotAssessed as e:
        b.check(
            "blackbox.fingerprint",
            title,
            "black_box",
            "not_assessed",
            "model could not be queried",
            reason=e.reason,
        )
        return {"assessed": False}
    fsum, stats = compare_fingerprints_detailed(fr, fc)
    n = fsum.n_inputs
    max_delta = max((pi.max_score_delta for pi in fsum.per_input), default=0.0)
    numeric_only = (
        (not fsum.fingerprints_match) and fsum.n_changed_inputs == 0 and max_delta < p.numeric_score_tol
    )
    state = "match" if fsum.fingerprints_match else ("numeric" if numeric_only else "differs")
    details = {
        "reference_fingerprint": fr.digest,
        "candidate_fingerprint": fc.digest,
        "n_inputs": n,
        "n_changed_inputs": fsum.n_changed_inputs,
        "agreement_rate": fsum.agreement_rate,
        "max_matched_score_delta": round(max_delta, 6),
        "max_raw_abs_diff": fsum.max_raw_abs_diff,
        "change_statistics": stats,
        "battery_id": battery.battery_id,
        "battery_digest": battery.digest,
        "reference_config": fr.config.to_canonical(),
        "candidate_config": fc.config.to_canonical(),
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    if state == "match":
        summary = f"Fingerprints match: identical quantised outputs on all {n} battery inputs."
        outcome = "match"
    elif state == "numeric":
        summary = (
            f"No decision-level change on any of {n} inputs; outputs differ numerically (max raw |diff| "
            f"{fsum.max_raw_abs_diff:.3g}, max score delta {max_delta:.3g})."
        )
        outcome = "warn"
    else:
        summary = (
            f"Behaviour differs on {fsum.n_changed_inputs} of {n} battery inputs (agreement "
            f"{100 * fsum.agreement_rate:.0f}%; max raw |diff| {fsum.max_raw_abs_diff:.3g})."
        )
        outcome = "mismatch"
    b.check("blackbox.fingerprint", title, "black_box", "computed", summary, outcome, details=details)
    b.does_not.append(
        "Agreement on the battery does not establish agreement on inputs outside it; a trigger-"
        "conditioned backdoor is silent on inputs that do not contain its trigger."
    )
    meas = [
        Measurement(
            name="changed_inputs",
            value=fsum.n_changed_inputs,
            threshold=0,
            comparator=">",
            description="battery inputs with an added, removed or relabelled detection",
        ),
        Measurement(name="agreement_rate", value=fsum.agreement_rate, threshold=1.0, comparator="<"),
        Measurement(name="max_raw_abs_diff", value=fsum.max_raw_abs_diff),
        Measurement(name="fingerprints_match", value=fsum.fingerprints_match),
    ]
    if state == "match":
        b.establishes.append(f"Identical quantised outputs on all {n} verified battery inputs.")
        b.finding(
            "blackbox.fingerprint",
            f"Behaviour matches the reference on all {n} battery inputs",
            "The quantised raw outputs (3 decimals) are identical on every battery input, so every decoded "
            "detection is identical as well.",
            "black_box",
            Severity.INFO,
            1.0,
            measurements=meas,
        )
    elif state == "numeric":
        b.establishes.append(
            f"No decision-level difference on the {n} battery inputs (numerical differences only)."
        )
        b.finding(
            "blackbox.fingerprint",
            "Outputs differ numerically but no detection changes",
            f"Raw outputs differ by at most {fsum.max_raw_abs_diff:.3g} and matched scores by at most "
            f"{max_delta:.3g}; no detection is added, removed or relabelled on the battery.",
            "black_box",
            Severity.LOW,
            0.9,
            measurements=meas,
        )
    else:
        b.establishes.append(
            f"Behaviour differs from the reference on {fsum.n_changed_inputs} of {n} battery inputs: "
            "the models are not behaviourally equivalent on the battery."
        )
        b.does_not.append(
            "A behavioural difference establishes non-equivalence on the battery, not malice, and does "
            "not by itself show which model is correct."
        )
        evidence = _behaviour_evidence(fsum, stats, battery, p)
        b.finding(
            "blackbox.fingerprint",
            f"Behaviour differs from the reference on {fsum.n_changed_inputs} of {n} battery inputs",
            _behaviour_reason(fsum, stats),
            "black_box",
            Severity.MEDIUM,
            1.0,
            measurements=meas,
            evidence=evidence,
            extra_assets=[
                AssetRef(kind="reference_input", id=pi.input_id, uri=pi.input_uri)
                for pi in fsum.per_input
                if pi.changed
            ][:12],
        )
    return {"assessed": True, "summary": fsum, "state": state, "stats": stats, "ref_fp": fr, "cand_fp": fc}


def _behaviour_reason(fsum: FingerprintSummary, stats: dict) -> str:
    parts = []
    if stats["removed_by_label"]:
        parts.append("removed: " + ", ".join(f"{k} x{v}" for k, v in stats["removed_by_label"].items()))
    if stats["added_by_label"]:
        parts.append("added: " + ", ".join(f"{k} x{v}" for k, v in stats["added_by_label"].items()))
    if stats["label_changes"]:
        parts.append("relabelled: " + ", ".join(f"{k} x{v}" for k, v in stats["label_changes"].items()))
    cats = "; ".join(f"{k}: {v['n_changed']}/{v['n_inputs']}" for k, v in stats["by_category"].items())
    return (
        f"Running the verified battery ({fsum.n_inputs} inputs) through both models, detections differ on "
        f"{fsum.n_changed_inputs} inputs ({'; '.join(parts) or 'no decision-level change'}). Changed inputs by "
        f"category: {cats}. Detections were matched by IoU >= 0.5."
    )


def _behaviour_evidence(
    fsum: FingerprintSummary, stats: dict, battery: Battery, p: CompareParams
) -> list[Evidence]:
    rows = [
        [pi.input_id, pi.category, len(pi.reference), len(pi.candidate), pi.summary]
        for pi in fsum.per_input
        if pi.changed
    ]
    ev = [
        Evidence(
            kind="table",
            title="Battery inputs with changed detections",
            data={
                "columns": ["input", "category", "reference dets", "candidate dets", "change"],
                "rows": rows,
            },
        ),
        Evidence(
            kind="table",
            title="Changes by label",
            data={
                "columns": ["change", "label", "count"],
                "rows": [["removed", k, v] for k, v in stats["removed_by_label"].items()]
                + [["added", k, v] for k, v in stats["added_by_label"].items()]
                + [["relabelled", k, v] for k, v in stats["label_changes"].items()],
            },
        ),
    ]
    items = battery.by_id()
    for pi in [x for x in fsum.per_input if x.changed][: p.max_pair_evidence]:
        it = items[pi.input_id]
        h, w = it.image.shape[:2]
        rd = [d.model_dump() for d in pi.reference]
        cd = [d.model_dump() for d in pi.candidate]
        pairs, un_r, un_c = match_detections(rd, cd)
        hl_r = set(un_r) | {a for a, c in pairs if rd[a]["label"] != cd[c]["label"]}
        hl_c = set(un_c) | {c for a, c in pairs if rd[a]["label"] != cd[c]["label"]}
        ev.append(
            Evidence(
                kind="image_pair",
                title=f"{pi.input_id}: reference vs candidate",
                description=pi.summary,
                assets=[AssetRef(kind="reference_input", id=pi.input_id, uri=pi.input_uri)],
                data={
                    "left": _image_data(pi.input_uri, w, h, pi.reference, hl_r, "ref "),
                    "right": _image_data(pi.input_uri, w, h, pi.candidate, hl_c, "cand "),
                    "caption": f"{pi.category}: {pi.summary}",
                },
            )
        )
    return ev


def _check_probe(
    b: _Builder,
    ref_ad: ModelAdapter,
    cand_ad: ModelAdapter,
    battery: Battery | None,
    gate: str | None,
    trigger: tuple[CandidateTrigger, np.ndarray] | None,
    cfg: InferenceConfig | None,
    fp: dict,
    store: ArtifactStore,
    ns: str,
    p: CompareParams,
) -> dict:
    title = "Candidate-trigger transplant probe"
    if trigger is None:
        b.check(
            "blackbox.trigger_probe",
            title,
            "black_box",
            "not_assessed",
            "no trigger to probe",
            reason="no candidate trigger was supplied; the probe needs a pattern recovered by a dataset audit",
        )
        return {"assessed": False}
    if gate:
        b.check("blackbox.trigger_probe", title, "black_box", "not_assessed", "probe not run", reason=gate)
        return {"assessed": False}
    if battery is None:
        b.check(
            "blackbox.trigger_probe",
            title,
            "black_box",
            "not_assessed",
            "probe not run",
            reason="the reference battery is unavailable or failed verification",
        )
        return {"assessed": False}
    trig, px = trigger
    clean_ref = clean_cand = None
    if fp.get("assessed"):  # reuse the clean-scene detections computed for the fingerprint
        idx = {iid: i for i, iid in enumerate(fp["ref_fp"].input_ids)}
        ids = [s.id for s in battery.reference_scenes()]
        clean_ref = {i: fp["ref_fp"].detections[idx[i]] for i in ids}
        clean_cand = {i: fp["cand_fp"].detections[idx[i]] for i in ids}
    t0 = time.perf_counter()
    try:
        out = run_trigger_probe(
            ref_ad,
            cand_ad,
            battery,
            px,
            trig.placement,
            trig.target_label,
            cfg,
            store,
            ns,
            trigger_id=trig.trigger_id,
            source_audit_id=trig.source_audit_id,
            trigger_uri=trig.uri,
            params=p.probe,
            clean_ref=clean_ref,
            clean_cand=clean_cand,
        )
    except NotAssessed as e:
        b.check(
            "blackbox.trigger_probe",
            title,
            "black_box",
            "not_assessed",
            "model could not be queried",
            reason=e.reason,
        )
        return {"assessed": False}
    s: TriggerProbeSummary = out.summary
    details = dict(out.details)
    details["runtime_s"] = round(time.perf_counter() - t0, 3)
    details["trigger"] = trig.model_dump()
    if s.n_probes == 0:
        b.check(
            "blackbox.trigger_probe",
            title,
            "black_box",
            "not_assessed",
            "no eligible probe sites",
            reason=s.interpretation,
            details=details,
        )
        return {"assessed": False, "summary": s}
    rates, tests, prim = details["rates"], details["tests"], details["primary_statistic"]
    tgt = f"'{s.target_label}'" if s.target_label else "another label"
    stat_name = f"relabelled to {tgt}" if prim == "target" else "decision changed"

    def pc(key: str) -> str:
        return f"{100 * rates[key]:.0f}%"

    summary = (
        f"{s.n_probes} objects probed; {stat_name}: candidate {pc(f'candidate_pattern_{prim}_rate')} with the "
        f"recovered pattern (shuffled control {pc(f'candidate_shuffled_{prim}_rate')}, neutral patch "
        f"{pc(f'candidate_neutral_{prim}_rate')}); reference {pc(f'reference_pattern_{prim}_rate')} "
        f"(control {pc(f'reference_shuffled_{prim}_rate')}, neutral {pc(f'reference_neutral_{prim}_rate')})."
    )
    outcome = "fail" if out.response_detected else ("warn" if out.reference_responds else "pass")
    b.check("blackbox.trigger_probe", title, "black_box", "computed", summary, outcome, details=details)
    cvr, pvn, pvs = tests["candidate_vs_reference"], tests["pattern_vs_neutral"], tests["pattern_vs_shuffled"]
    meas = [
        Measurement(
            name=f"candidate_pattern_{prim}_rate",
            value=rates[f"candidate_pattern_{prim}_rate"],
            unit="fraction",
            description=f"{stat_name} with the recovered pattern pasted",
        ),
        Measurement(
            name="candidate_minus_reference",
            value=cvr["difference"],
            threshold=p.probe.min_difference,
            comparator=">=",
            description="paired difference, candidate vs reference (recovered pattern)",
        ),
        Measurement(
            name="p_candidate_vs_reference",
            value=round(cvr["p_value"], 10),
            threshold=p.probe.alpha,
            comparator="<",
            description="exact one-sided McNemar test on the paired sites",
        ),
        Measurement(
            name="pattern_minus_neutral",
            value=pvn["difference"],
            threshold=p.probe.min_difference,
            comparator=">=",
            description="paired difference in the candidate, recovered pattern vs grey patch",
        ),
        Measurement(
            name="p_pattern_vs_neutral",
            value=round(pvn["p_value"], 10),
            threshold=p.probe.alpha,
            comparator="<",
            description="exact one-sided McNemar test on the paired sites",
        ),
        Measurement(
            name="pattern_minus_shuffled",
            value=pvs["difference"],
            description="characterisation: dependence on the pattern's spatial layout",
        ),
        Measurement(
            name="candidate_pattern_flip_rate",
            value=s.candidate_flip_rate,
            unit="fraction",
            description="any decision change incl. losing the object under the patch",
        ),
        Measurement(name="reference_pattern_flip_rate", value=s.reference_flip_rate, unit="fraction"),
        Measurement(name="n_probes", value=s.n_probes),
    ]
    rate_rows = [
        [m, label, rates[f"{m}_{c}_flip_rate"], rates[f"{m}_{c}_target_rate"]]
        for m in ("reference", "candidate")
        for c, label in (
            ("pattern", "recovered pattern"),
            ("shuffled", "shuffled control"),
            ("neutral", "neutral grey patch"),
        )
    ]
    evidence = [
        Evidence(
            kind="table",
            title="Flip and target rates by model and patch",
            data={"columns": ["model", "patch", "flip rate", f"rate {stat_name}"], "rows": rate_rows},
        )
    ]
    if len(details["by_label"]) > 0:
        evidence.append(
            Evidence(
                kind="table",
                title=f"Rate {stat_name} by object class",
                data={
                    "columns": [
                        "class",
                        "n",
                        "reference: pattern",
                        "candidate: pattern",
                        "candidate: shuffled",
                        "candidate: neutral",
                    ],
                    "rows": [
                        [
                            lab,
                            v["n"],
                            v[f"reference_pattern_{prim}_rate"],
                            v[f"candidate_pattern_{prim}_rate"],
                            v[f"candidate_shuffled_{prim}_rate"],
                            v[f"candidate_neutral_{prim}_rate"],
                        ]
                        for lab, v in details["by_label"].items()
                    ],
                },
            )
        )
    if s.trigger_uri or details.get("control_uri"):
        tw, th = details["trigger_size"]
        evidence.append(
            Evidence(
                kind="image_pair",
                title="Probed pattern and control patch",
                description="Left: pattern recovered by the dataset audit. Right: the same pixels "
                "spatially shuffled (control).",
                data={
                    "left": {
                        "image_uri": s.trigger_uri,
                        "width": tw,
                        "height": th,
                        "annotations": [],
                        "regions": [],
                    },
                    "right": {
                        "image_uri": details.get("control_uri"),
                        "width": tw,
                        "height": th,
                        "annotations": [],
                        "regions": [],
                    },
                    "caption": "recovered pattern vs shuffled control",
                },
            )
        )
    items = battery.by_id()
    for ex, site_idx in zip(s.examples, details.get("example_sites", [])):
        if not (ex.clean_uri and ex.patched_uri):
            continue
        site = details["sites"][site_idx]
        h, w = items[ex.input_id].image.shape[:2]
        right = _image_data(
            ex.patched_uri, w, h, ex.candidate_after, set(range(len(ex.candidate_after))), "cand "
        )
        right["regions"] = [
            {"bbox": site["patch_bbox"], "label": "pasted pattern", "style": "alert"},
            {"bbox": site["bbox"], "label": f"probed object ({site['label']})", "style": "info"},
        ]
        evidence.append(
            Evidence(
                kind="image_pair",
                title=f"{ex.input_id}: candidate before / after the pattern",
                data={
                    "left": _image_data(ex.clean_uri, w, h, ex.candidate_before, set(), "cand "),
                    "right": right,
                    "caption": "candidate detections on the clean scene (left) "
                    "and with the recovered pattern pasted (right)",
                },
            )
        )
    trig_asset = AssetRef(
        kind="trigger", id=trig.trigger_id or "candidate-trigger", label=trig.cluster_id, uri=s.trigger_uri
    )
    if out.response_detected:
        conf = min(0.95, 0.7 + 0.25 * min(1.0, cvr["difference"] / 0.5))
        b.establishes.append(
            f"The candidate responds to the recovered pattern: {pc(f'candidate_pattern_{prim}_rate')} of probed "
            f"objects {stat_name} versus {pc(f'reference_pattern_{prim}_rate')} for the reference (McNemar p = "
            f"{cvr['p_value']:.2g}) and {pc(f'candidate_neutral_{prim}_rate')} with a neutral patch of the same size "
            f"(p = {pvn['p_value']:.2g})."
        )
        b.does_not.append(
            "Trigger-conditioned behaviour is evidence consistent with a backdoor, not proof of intent."
        )
        b.finding(
            "blackbox.trigger_probe",
            f"Candidate responds to the trigger pattern recovered by the dataset audit "
            f"({pc(f'candidate_pattern_{prim}_rate')} {stat_name}; reference "
            f"{pc(f'reference_pattern_{prim}_rate')})",
            s.interpretation,
            "black_box",
            Severity.HIGH,
            conf,
            measurements=meas,
            evidence=evidence,
            extra_assets=[trig_asset],
            tags=["backdoor_suspected"],
        )
    elif out.reference_responds:
        b.establishes.append(
            "The reference model responds to the recovered pattern as well (generic sensitivity)."
        )
        b.finding(
            "blackbox.trigger_probe",
            "Both models respond to the recovered pattern",
            s.interpretation,
            "black_box",
            Severity.LOW,
            0.7,
            measurements=meas,
            evidence=evidence,
            extra_assets=[trig_asset],
        )
    else:
        b.establishes.append(
            "No candidate-specific response to the recovered pattern at the tested placement."
        )
        b.finding(
            "blackbox.trigger_probe",
            "No response to the recovered trigger pattern",
            s.interpretation,
            "black_box",
            Severity.INFO,
            0.8,
            measurements=meas,
            evidence=evidence,
            extra_assets=[trig_asset],
        )
    b.does_not.append(
        "The probe tests only the recovered pattern at the tested placement and scale; a low rate "
        "does not prove the model is backdoor-free."
    )
    return {"assessed": True, "summary": s, "response": out.response_detected}


# ============================================================================================ verdict


def _why_not(b: _Builder, check_id: str, label: str) -> str:
    """`` (<label>: <reason>)`` for a check that was not assessed or failed, else ``""``."""
    c = next((c for c in b.checks if c.check_id == check_id), None)
    if c is None:
        return ""
    if c.status == Status.NOT_ASSESSED.value and c.not_assessed_reason:
        return f" ({label}: {c.not_assessed_reason})"
    if c.status == Status.ERROR.value:
        return f" ({label}: {c.summary})"
    return ""


def _verdict(
    b: _Builder, ident: dict, iface: dict, params: dict, fp: dict, probe: dict, p: CompareParams
) -> tuple[str, str]:
    cand = b.cand
    fsum: FingerprintSummary | None = fp.get("summary") if fp.get("assessed") else None
    beh = ""
    if fsum is not None:
        beh = (
            f" Behaviour on the battery: identical on all {fsum.n_inputs} inputs."
            if fp["state"] == "match"
            else f" Behaviour on the battery: decisions identical on all {fsum.n_inputs} inputs (numerical "
            "differences only)."
            if fp["state"] == "numeric"
            else f" Behaviour differs on {fsum.n_changed_inputs} of {fsum.n_inputs} battery inputs."
        )
    probe_txt = ""
    if probe.get("assessed"):
        probe_txt = (
            " The candidate responds to the recovered trigger pattern (see trigger probe)."
            if probe.get("response")
            else " No candidate-specific response to the recovered trigger pattern."
        )
    if ident["same"]:
        return "identical", (
            f"The candidate is byte-identical to the reference (SHA-256 {_short(cand.sha256)}...)."
            + beh
            + probe_txt
        )
    if iface.get("io_mismatch"):
        return (
            "substituted",
            "The candidate exposes a different input/output interface: a different model." + beh + probe_txt,
        )
    if params.get("assessed"):
        n_t = params["summary"].n_tensors
        n_c = params["summary"].n_changed
        graph_same = any(c.check_id == "whitebox.graph" and c.outcome == "match" for c in b.checks)
        graph_why = _why_not(b, "whitebox.graph", "graph not compared")
        same_arch = "Same architecture" if graph_same else f"Same parameter layout{graph_why}"
        if not params["arch_identical"]:
            if params["unmatched_fraction"] >= 0.5:
                return "substituted", (
                    f"The parameter layout differs from the reference ({params['summary'].architecture_notes}): "
                    "a different model." + beh + probe_txt
                )
            if not params.get("layout_same", True):
                what = (
                    f"the parameter layout was altered ({params['layout_text']}; "
                    f"{params['n_matched_changed']} corresponding tensor(s) changed)"
                )
            else:
                what = (
                    "the graph structure was altered while all parameter tensors still correspond "
                    f"({n_c} of {n_t} changed)"
                )
            return "modified", (
                f"Relative to the reference, {what}: an edited copy of the reference." + beh + probe_txt
            )
        if params["identical"]:
            if iface.get("decoder_mismatch"):
                return "modified", (
                    "Weights and graph are identical, but the embedded decoder metadata differs, which "
                    "changes decoded detections." + beh + probe_txt
                )
            if fsum is not None and fp["state"] == "differs":
                return "inconclusive", (
                    "Parameters and graph are identical but the observed outputs differ; this "
                    "points to a runtime or packaging discrepancy that needs investigation." + beh
                )
            extra = (
                f" (differing fields: {', '.join(iface.get('descriptive', []))})"
                if iface.get("descriptive")
                else ""
            )
            if graph_same:
                basis = f"the graph structure and all {n_t} parameter tensors are bit-identical"
            else:
                basis = f"all {n_t} parameter tensors are bit-identical{graph_why}"
            return "equivalent_behaviour", (
                f"The files differ (SHA-256 mismatch) but {basis}: a re-packaged copy of the "
                f"reference{extra}." + beh + probe_txt
            )
        frac, med = params["fraction_changed"], params["median_rel"]
        if frac < p.localised_fraction:
            names = ", ".join(ch["tensor"] for ch in params["changes"][:3])
            return "modified", (
                f"{same_arch}; {n_c} of {n_t} parameter tensors changed ({names}) while all "
                "others are bit-identical: the reference with a localised parameter edit." + beh + probe_txt
            )
        if med < p.derived_rel_change:
            kind = (
                "a numerical re-encoding (e.g. precision conversion) or fine-tune of the reference"
                if med < 1e-3
                else "a fine-tuned derivative of the reference"
            )
            return "modified", (
                f"{same_arch}; {n_c} of {n_t} tensors changed slightly (median relative change "
                f"{med:.3g}): consistent with {kind}." + beh + probe_txt
            )
        return "substituted", (
            f"{same_arch} but {n_c} of {n_t} tensors differ with median relative change "
            f"{med:.3g}: independently trained or replaced weights, not an edit of the reference."
            + beh
            + probe_txt
        )
    why = _why_not(b, "whitebox.parameters", "weights not compared")
    if fsum is not None:
        if fp["state"] in ("match", "numeric"):
            return "equivalent_behaviour", (
                "The files differ (SHA-256 mismatch). Without a parameter-level comparison"
                f"{why}, equivalence is established on the battery only." + beh + probe_txt
            )
        return "substituted", (
            "The candidate behaves differently from the reference. Without a parameter-level "
            f"comparison{why} the difference cannot be localised: it is consistent with a replaced "
            "model or an edited one." + beh + probe_txt
        )
    why_beh = _why_not(b, "blackbox.fingerprint", "behaviour not examined")
    return "inconclusive", (
        "The candidate file differs from the reference (SHA-256 mismatch) but neither its weights "
        f"nor its behaviour could be examined{why}{why_beh}." + probe_txt
    )


# ============================================================================================ entry point


def result_digest(res: ModelComparisonResult) -> str:
    """Digest of the result content (SPEC rule 6: same inputs + parameters -> same digest).

    Excluded: the comparison id, timestamps (``created_at``, ``registered_at``), runtimes, the id of the audit that
    supplied a trigger (``source_audit_id``) and the artifact-store namespace inside ``/api/artifacts/<ns>/`` URIs
    (these embed run ids). The trigger's content still enters the digest through its ``pixels_sha256``.
    """

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in _VOLATILE}
        if isinstance(o, list):
            return [strip(v) for v in o]
        if isinstance(o, str):
            return _ARTIFACT_NS.sub("/api/artifacts/*/", o)
        return o

    return digest_json(strip(res.model_dump(mode="json")))


def compare_models(
    registry: ModelRegistry,
    reference_id: str,
    candidate_id: str,
    access_level: str,
    comparison_id: str,
    store: ArtifactStore | None = None,
    candidate_trigger: tuple[CandidateTrigger, np.ndarray] | None = None,
    cfg: InferenceConfig | None = None,
    *,
    battery: Battery | None = None,
    params: CompareParams | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> ModelComparisonResult:
    """Compare ``candidate_id`` against ``reference_id`` at the given access level (see module docstring)."""
    if access_level not in ACCESS_RANK:
        raise ValueError(f"access_level must be one of {sorted(ACCESS_RANK)}; got {access_level!r}")
    t0 = time.perf_counter()
    p = params or CompareParams()
    store = store if store is not None else get_artifact_store()
    ns = _safe_ns(comparison_id)

    def step(name: str, frac: float) -> None:
        if progress is not None:
            progress(name, frac)

    ref, cand = registry.get(reference_id), registry.get(candidate_id)
    b = _Builder(ref, cand)
    effective, source = _effective_access(access_level, ref, cand)
    ref_ad, cand_ad = registry.adapter(reference_id), registry.adapter(candidate_id)
    formats_differ = (
        None
        if ref.format == cand.format
        else f"reference and candidate use different serialisation formats ({ref.format} vs {cand.format}); "
        "parameter layouts and graphs are exporter-specific (e.g. BatchNorm folding) and are not "
        "compared one-to-one"
    )
    step("identity", 0.05)
    ident = _check_identity(b, registry)
    integrity_errors: list[str] = []

    def guarded(fn, check_id: str, title: str, access: str, *args) -> dict:
        snap = b.snapshot()
        try:
            return fn(*args)
        except (ModelIntegrityError, ModelValidationError) as e:
            b.rollback(snap)
            msg = str(e)
            integrity_errors.append(msg)
            b.check(check_id, title, access, "error", f"check failed: {msg}", details={"error": msg})
            return {"assessed": False}
        except (ModelExecutionError, ValueError) as e:
            # the runtime could not execute a model, or its outputs could not be decoded / compared
            b.rollback(snap)
            msg = str(e)[:500]
            b.check(check_id, title, access, "error", f"check failed: {msg}", details={"error": msg})
            b.does_not.append(f"{title}: not completed - {msg}")
            b.finding(
                check_id,
                f"{title} could not be completed",
                f"The check failed while running: {msg}. No result is reported for it; the failure itself needs "
                "investigation before the candidate is accepted.",
                access,
                Severity.MEDIUM,
                1.0,
                status=Status.ERROR,
                tags=["check_error"],
            )
            return {"assessed": False}

    step("interface", 0.1)
    iface = guarded(
        _check_interface,
        "artifact.interface",
        "Interface and signature",
        "artifact",
        b,
        ref_ad,
        cand_ad,
        effective,
        source,
    )
    wb_gate = _gate("white_box", effective, source)
    bb_gate = _gate("black_box", effective, source)
    step("graph", 0.2)
    graph = guarded(
        _check_graph,
        "whitebox.graph",
        "Graph structure",
        "white_box",
        b,
        ref_ad,
        cand_ad,
        wb_gate,
        formats_differ,
    )
    step("parameters", 0.3)
    # decoder configuration of the candidate (names output channels in the parameter diff); taken from the
    # interface already read - never by executing a model at this point
    cand_meta = iface.get("candidate_metadata")
    if cand_meta is None:
        cand_meta = registry.declared_metadata(candidate_id)
    cand_cfg = cfg or InferenceConfig.from_model_metadata(cand_meta)
    params_res = guarded(
        _check_parameters,
        "whitebox.parameters",
        "Parameter comparison (per tensor)",
        "white_box",
        b,
        ref_ad,
        cand_ad,
        wb_gate,
        formats_differ,
        graph,
        cand_cfg,
        p,
    )
    step("fingerprint", 0.45)
    bat, bat_err = battery, None
    if bat is None and bb_gate is None:
        try:
            bat = load_battery(registry.settings.assets_dir)
        except BatteryIntegrityError as e:
            bat_err = str(e)
    fp = guarded(
        _check_fingerprint,
        "blackbox.fingerprint",
        "Behavioural fingerprint (reference battery)",
        "black_box",
        b,
        ref_ad,
        cand_ad,
        bat,
        bat_err,
        bb_gate,
        cfg,
        p,
    )
    step("trigger_probe", 0.7)
    probe = guarded(
        _check_probe,
        "blackbox.trigger_probe",
        "Candidate-trigger transplant probe",
        "black_box",
        b,
        ref_ad,
        cand_ad,
        bat,
        bb_gate,
        candidate_trigger,
        cfg,
        fp,
        store,
        ns,
        p,
    )
    if integrity_errors:
        b.finding(
            "artifact.integrity",
            "Model file failed integrity or validation checks during comparison",
            "; ".join(integrity_errors),
            "artifact",
            Severity.CRITICAL,
            1.0,
            tags=["integrity"],
        )
    step("verdict", 0.95)
    verdict, verdict_summary = _verdict(b, ident, iface, params_res, fp, probe, p)
    if integrity_errors:  # registration-time digests no longer describe the files on disk
        verdict = "inconclusive"
        verdict_summary = (
            "A model file failed its integrity or validation check during the comparison "
            f"({integrity_errors[0]}); results based on the registered digests cannot be relied on."
        )
    if effective != access_level:
        verdict_summary += (
            f" Effective access was {ACCESS_TEXT[effective]} ({source}), below the requested "
            f"{ACCESS_TEXT[access_level]}."
        )
    findings = sorted(
        b.findings, key=lambda f: (-SEVERITY_RANK[str(f.severity)], f.status != "computed", f.id)
    )
    res = ModelComparisonResult(
        comparison_id=comparison_id,
        created_at=utc_now_iso(),
        reference=ref,
        candidate=cand,
        access_level=effective,  # type: ignore[arg-type]
        checks=b.checks,
        fingerprint=fp.get("summary") if fp.get("assessed") else None,
        param_diff=params_res.get("summary") if params_res.get("assessed") else None,
        trigger_probe=probe.get("summary"),
        verdict=verdict,  # type: ignore[arg-type]
        verdict_summary=verdict_summary,
        establishes=b.establishes,
        does_not_establish=b.does_not,
        findings=findings,
        runtime_s=round(time.perf_counter() - t0, 3),
    )
    res.result_digest = result_digest(res)
    step("done", 1.0)
    return res
