"""The workbench result contract.

Every analysis module returns these pydantic models; the API serialises them unchanged and the UI and the
assurance report render them. Floats are allowed here (these are *results*, not signed payloads); result
digests use :func:`cvia.core.canonical.digest_json`, which normalises floats.

Evidence ``data`` conventions by ``Evidence.kind`` (documented in docs/REPORT_SCHEMA.md):

* ``image``      {"image_uri", "width", "height", "annotations": [{"bbox": [x,y,w,h], "label", "highlight", "note"}],
                  "regions": [{"bbox": [x,y,w,h], "label", "style": "alert"|"info"}]}
* ``image_pair`` {"left": <image data>, "right": <image data>, "caption"}
* ``patch_grid`` {"recovered_uri", "patches": [{"uri", "image_id", "image_uri", "bbox", "similarity", "contributor", "label"}]}
* ``table``      {"columns": [...], "rows": [[...], ...]}
* ``chart``      {"type": "bar"|"hist", "labels": [...], "values": [...], "threshold": x|None, "unit": str|None}
* ``metric``     {"items": [{"name", "value", "reference"}]}
* ``diff``       {"before": any, "after": any, "fields": [...]}
* ``text``/``code`` {"text": str}
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


# --------------------------------------------------------------------------------------------- enums


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


class Disposition(str, Enum):
    ACCEPT = "accept"
    REVIEW = "review"
    QUARANTINE = "quarantine"


DISPOSITION_ORDER = {"accept": 0, "review": 1, "quarantine": 2}


class Status(str, Enum):
    COMPUTED = "computed"
    NOT_ASSESSED = "not_assessed"
    ERROR = "error"


Capability = Literal["dataset", "model", "provenance", "shift", "system"]
# data      = needs the dataset/image pixels + annotations
# artifact  = needs the model file bytes only (hash / container metadata)
# black_box = needs query access (run inputs, observe outputs)
# white_box = needs readable graph + weights
# records   = needs only signed inference records + public key
AccessLevel = Literal["data", "artifact", "black_box", "white_box", "records"]

AssetKind = Literal[
    "dataset", "submission", "contributor", "batch", "image", "annotation", "pattern_cluster",
    "duplicate_cluster", "model", "reference_input", "inference_record", "audit_chain", "image_batch",
    "report", "trigger",
]


# --------------------------------------------------------------------------------------------- findings


class AssetRef(_M):
    kind: AssetKind
    id: str
    label: str | None = None
    contributor: str | None = None
    uri: str | None = None  # API URL that returns/renders the asset (image bytes, JSON, ...)


class Measurement(_M):
    name: str
    value: float | int | str | bool | None
    threshold: float | int | str | None = None
    comparator: Literal[">", ">=", "<", "<=", "==", "!="] | None = None
    unit: str | None = None
    description: str = ""


class Evidence(_M):
    kind: Literal["image", "image_pair", "patch_grid", "annotation", "metric", "table", "text", "diff", "chart", "code"]
    title: str
    description: str = ""
    assets: list[AssetRef] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class RiskImpact(_M):
    contributor: str
    component: str
    points: float  # contribution (0-100 scale) of this finding's component to the contributor risk score


class Finding(_M):
    id: str  # deterministic: "<detector>:<short digest of subject>"
    capability: Capability
    detector: str  # e.g. "dataset.repeated_pattern"
    detector_version: str = "1.0"
    title: str
    reason: str  # human-readable: what was measured and why it matters
    assets: list[AssetRef]
    measurements: list[Measurement] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    disposition: Disposition
    status: Status = Status.COMPUTED
    access_required: AccessLevel | None = None
    risk_impact: list[RiskImpact] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------- dataset audit


class AnnotationView(_M):
    ann_id: str
    bbox: list[float]  # [x, y, w, h] absolute pixels
    label: str
    raw_label: str | int | None = None


class ImageView(_M):
    image_id: str
    file_name: str
    contributor: str
    batch: str | None = None
    format: Literal["coco", "yolo"]
    width: int | None = None
    height: int | None = None
    uri: str | None = None
    sha256: str | None = None
    annotations: list[AnnotationView] = Field(default_factory=list)
    finding_ids: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)  # short tags e.g. "repeated_pattern", "label_conflict"


class SubmissionView(_M):
    contributor: str
    format: Literal["coco", "yolo"]
    path: str
    n_images: int
    n_annotations: int
    category_map: dict[str, str] = Field(default_factory=dict)  # raw id/name -> canonical name
    n_issues: int = 0


class DatasetSummary(_M):
    name: str
    manifest_sha256: str
    n_images: int
    n_annotations: int
    categories: list[str]
    contributors: list[str]
    formats: list[str]
    submissions: list[SubmissionView]


class ReferenceSummary(_M):
    name: str
    n_images: int
    manifest_sha256: str


class RiskComponent(_M):
    name: str  # machine name e.g. "repeated_pattern"
    label: str  # "Repeated trigger-like pattern"
    weight: float  # w_d in risk = 100 * (1 - prod(1 - w_d * s_d))
    strength: float  # s_d in [0, 1]
    points: float  # attributed share of the final risk score (sums to risk_score)
    summary: str
    finding_ids: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class ContributorRisk(_M):
    contributor: str
    n_images: int
    n_annotations: int
    batches: list[str]
    formats: list[str]
    risk_score: float  # 0-100
    band: Literal["low", "elevated", "high"]
    disposition: Disposition
    confidence: float
    components: list[RiskComponent]
    flagged_images: int
    summary: str


class PatternOccurrence(_M):
    image_id: str
    contributor: str
    bbox: list[float]  # patch location [x, y, w, h]
    similarity: float
    uri: str | None = None  # crop of this occurrence
    inside_box_label: str | None = None  # label of annotation box containing the patch centre (if any)


class PatternCluster(_M):
    cluster_id: str
    support_images: int
    n_occurrences: int
    tightness: float  # mean normalised cross-correlation to cluster medoid
    complexity: float  # structural complexity of the recovered pattern (edges / sign changes)
    rarity: float  # how unusual the pattern is relative to the rest of the corpus / reference
    contributors: dict[str, int]  # contributor -> number of images containing the pattern
    source_concentration: float  # share of occurrences from the dominant contributor
    source_enrichment_p: float  # binomial tail p-value of dominant contributor vs its share of the data
    label_association: dict[str, Any]  # {"label", "fraction", "base_rate", "lift"}
    placement: Literal["inside_box", "outside_box", "mixed"]
    inside_box_fraction: float
    suspicion: float  # [0, 1]
    suspicious: bool
    recovered_uri: str | None = None  # PNG of the recovered (median) pattern
    occurrences: list[PatternOccurrence] = Field(default_factory=list)
    finding_id: str | None = None


class DuplicateMember(_M):
    image_id: str
    contributor: str
    distance: int  # Hamming distance to the cluster representative (0 = exact)
    labels: list[str] = Field(default_factory=list)


class DuplicateCluster(_M):
    cluster_id: str
    kind: Literal["exact", "near"]
    members: list[DuplicateMember]
    contributors: dict[str, int]
    label_conflict: bool
    finding_id: str | None = None


class CandidateTrigger(_M):
    trigger_id: str
    cluster_id: str
    source_audit_id: str
    size: list[int]  # [w, h]
    uri: str | None = None
    pixels_sha256: str
    placement: Literal["inside_box", "outside_box", "mixed"]
    target_label: str | None = None  # label most associated with the pattern (if any)


class DetectorRun(_M):
    detector: str
    version: str
    status: Status
    runtime_s: float
    n_findings: int
    parameters: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class DatasetAuditResult(_M):
    schema_version: Literal["cvia.dataset-audit/v1"] = "cvia.dataset-audit/v1"
    audit_id: str
    created_at: str
    dataset: DatasetSummary
    reference: ReferenceSummary | None = None
    detectors: list[DetectorRun]
    findings: list[Finding]
    contributors: list[ContributorRisk]
    pattern_clusters: list[PatternCluster] = Field(default_factory=list)
    duplicate_clusters: list[DuplicateCluster] = Field(default_factory=list)
    candidate_triggers: list[CandidateTrigger] = Field(default_factory=list)
    images: list[ImageView] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    runtime_s: float = 0.0
    result_digest: str = ""


# --------------------------------------------------------------------------------------------- models


class TensorSpec(_M):
    name: str
    shape: list[int | str | None]
    dtype: str


class ModelInterface(_M):
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    opset: int | None = None
    producer: str | None = None
    graph_nodes: int | None = None
    op_types: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)


ModelFormat = Literal["onnx", "torchscript", "pytorch_state_dict"]
ModelAccess = Literal["white_box", "black_box", "artifact"]


class ModelInfo(_M):
    model_id: str
    name: str
    version: str | None = None
    format: ModelFormat
    sha256: str
    size_bytes: int
    access_level: ModelAccess
    approved: bool = False
    source: Literal["bundled", "uploaded"] = "bundled"
    interface: ModelInterface | None = None
    param_count: int | None = None
    trusted_for_execution: bool = False
    registered_at: str = ""
    description: str = ""


class Detection(_M):
    label: str
    score: float
    bbox: list[float]  # [x, y, w, h] in input-image pixels


class CheckResult(_M):
    check_id: str
    title: str
    access_required: AccessLevel
    status: Status
    outcome: Literal["match", "mismatch", "pass", "fail", "warn", "info"] | None = None
    summary: str
    not_assessed_reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class PerInputDiff(_M):
    input_id: str
    input_uri: str | None = None
    category: str  # e.g. "reference scene", "environmental probe", "synthetic probe"
    reference: list[Detection]
    candidate: list[Detection]
    changed: bool
    n_added: int
    n_removed: int
    n_label_changed: int
    max_score_delta: float
    raw_max_abs_diff: float
    summary: str


class FingerprintSummary(_M):
    battery_id: str
    battery_digest: str
    n_inputs: int
    quantization: str
    reference_fingerprint: str
    candidate_fingerprint: str
    fingerprints_match: bool
    agreement_rate: float  # share of inputs with no detection-level change
    n_changed_inputs: int
    mean_abs_score_delta: float
    max_raw_abs_diff: float
    per_input: list[PerInputDiff]


class TensorDiff(_M):
    name: str
    shape: list[int]
    ref_l2: float | None
    cand_l2: float | None
    rel_change: float | None
    max_abs_diff: float | None
    changed: bool
    note: str = ""


class ParamDiffSummary(_M):
    n_tensors: int
    n_changed: int
    identical: bool
    architecture_identical: bool
    architecture_notes: str = ""
    tensors: list[TensorDiff]


class TriggerProbeExample(_M):
    input_id: str
    clean_uri: str | None = None
    patched_uri: str | None = None
    reference_before: list[Detection]
    reference_after: list[Detection]
    candidate_before: list[Detection]
    candidate_after: list[Detection]


class TriggerProbeSummary(_M):
    trigger_id: str
    source_audit_id: str
    trigger_uri: str | None = None
    n_probes: int
    placement: str
    target_label: str | None
    reference_flip_rate: float
    candidate_flip_rate: float
    reference_control_flip_rate: float
    candidate_control_flip_rate: float
    reference_target_rate: float
    candidate_target_rate: float
    examples: list[TriggerProbeExample] = Field(default_factory=list)
    interpretation: str


class ModelComparisonResult(_M):
    schema_version: Literal["cvia.model-comparison/v1"] = "cvia.model-comparison/v1"
    comparison_id: str
    created_at: str
    reference: ModelInfo
    candidate: ModelInfo
    access_level: ModelAccess
    checks: list[CheckResult]
    fingerprint: FingerprintSummary | None = None
    param_diff: ParamDiffSummary | None = None
    trigger_probe: TriggerProbeSummary | None = None
    verdict: Literal["identical", "equivalent_behaviour", "substituted", "modified", "inconclusive"]
    verdict_summary: str
    establishes: list[str]
    does_not_establish: list[str]
    findings: list[Finding]
    runtime_s: float = 0.0
    result_digest: str = ""


# --------------------------------------------------------------------------------------------- provenance


class InferenceRecordView(_M):
    sequence: int
    run_id: str
    record_hash: str
    timestamp: str
    model_id: str
    model_sha256: str
    input_sha256: str
    input_source: str | None = None
    config_sha256: str
    output_sha256: str
    detections: list[Detection]
    prev_record_hash: str
    key_id: str
    signature: str
    envelope: dict[str, Any]  # the exact signed envelope {"payload", "record_hash", "signature", "alg"}


class VerificationCheck(_M):
    check: Literal[
        "schema", "key", "signature", "record_hash", "output_digest", "config_digest", "chain_link", "sequence",
        "replay", "model_approved", "input_digest", "reexecution", "checkpoint",
    ]
    status: Literal["pass", "fail", "skipped"]
    detail: str


class RecordVerification(_M):
    index: int
    sequence: int | None
    run_id: str | None
    record_hash: str | None
    valid: bool
    checks: list[VerificationCheck]
    failures: list[str]  # human-readable failure reasons, most specific first


class ChainVerificationResult(_M):
    schema_version: Literal["cvia.chain-verification/v1"] = "cvia.chain-verification/v1"
    verified_at: str
    valid: bool
    n_records: int
    n_valid: int
    key_id: str | None
    head_hash: str | None
    records: list[RecordVerification]
    errors: list[str]
    summary: str
    checkpoint: dict[str, Any] | None = None


class TamperDemoResult(_M):
    kind: Literal["alter_output", "swap_model", "alter_config", "replay", "break_chain", "none"]
    title: str
    description: str
    target_sequence: int | None
    expected_failure: str
    verification: ChainVerificationResult
    detected: bool
    detected_reasons: list[str]
    tampered_log_uri: str | None = None


# --------------------------------------------------------------------------------------------- shift


class ShiftFeature(_M):
    name: str
    group: Literal["photometric", "optical", "spectral", "content"]
    description: str
    ref_mean: float
    ref_std: float
    batch_mean: float
    effect_size: float  # standardised mean difference (batch - ref) / ref_std
    ks_stat: float
    ks_threshold: float
    shifted: bool


class ShiftIndicator(_M):
    name: str
    label: str
    kind: Literal["drift", "manipulation"]
    value: float
    null_mean: float
    threshold: float
    triggered: bool
    description: str


class ShiftExample(_M):
    image_id: str
    uri: str | None = None
    score: float
    reason: str
    nearest_reference_uri: str | None = None


class ShiftCalibration(_M):
    method: str
    n_null: int
    false_alarm_target: float
    threshold: float
    null_quantiles: dict[str, float]
    batch_size: int


class ShiftScore(_M):
    statistic: str  # "MMD^2 (RBF, median heuristic)"
    value: float
    threshold: float
    p_value: float
    n_permutations: int
    ci_low: float
    ci_high: float
    bandwidth: float


class ShiftAttribution(_M):
    factor: str  # e.g. "haze / reduced contrast", "low light", "blur", "sensor noise", "scene content"
    strength: float  # [0, 1]
    evidence: str


class ShiftResult(_M):
    schema_version: Literal["cvia.shift-assessment/v1"] = "cvia.shift-assessment/v1"
    shift_id: str
    created_at: str
    reference: ReferenceSummary
    batch: ReferenceSummary
    batch_description: str = ""
    score: ShiftScore
    calibration: ShiftCalibration
    features: list[ShiftFeature]
    indicators: list[ShiftIndicator]
    verdict: Literal["no_material_shift", "environmental_drift", "manipulation_indicators", "unexplained_shift"]
    verdict_summary: str
    attribution: list[ShiftAttribution]
    examples: list[ShiftExample]
    uncertainty: str
    findings: list[Finding]
    runtime_s: float = 0.0
    result_digest: str = ""


# --------------------------------------------------------------------------------------------- jobs / runs


class JobStep(_M):
    key: str
    label: str
    status: Literal["pending", "running", "done", "error", "skipped"] = "pending"
    duration_s: float | None = None
    detail: str = ""


class JobStatus(_M):
    job_id: str
    kind: str
    status: Literal["queued", "running", "done", "error"]
    progress: float = 0.0
    steps: list[JobStep] = Field(default_factory=list)
    result: dict[str, Any] | None = None  # e.g. {"run_id": ...} or {"audit_id": ...}
    error: str | None = None
    created_at: str
    finished_at: str | None = None


class RunSummary(_M):
    run_id: str
    scenario: Literal["clean", "attack", "custom"]
    seed: int | None = None
    created_at: str
    status: Literal["running", "done", "error"]
    dataset_audit_id: str | None = None
    model_comparison_id: str | None = None
    provenance_log_id: str | None = None
    shift_ids: list[str] = Field(default_factory=list)
    report_id: str | None = None
    overall_disposition: Disposition | None = None
    headline: str = ""
    runtime_s: float = 0.0


# --------------------------------------------------------------------------------------------- audit log / report


class AuditLogEntry(_M):
    sequence: int
    timestamp: str
    event: str  # e.g. "dataset.audit.completed"
    subject: str  # id of the object acted on
    details: dict[str, Any]
    prev_hash: str
    entry_hash: str
    signature: str
    key_id: str


class CoverageItem(_M):
    attack_class: str
    capability: Capability
    status: Literal["supported", "partial", "unsupported"]
    detectors: list[str]
    access_required: AccessLevel | None = None
    notes: str


class AccessAssumption(_M):
    asset: str
    access_level: str
    justification: str


class ReportSection(_M):
    title: str
    status: Status
    disposition: Disposition | None = None
    summary: str
    key_metrics: dict[str, Any] = Field(default_factory=dict)
    not_assessed_reason: str | None = None


class ReportSignature(_M):
    alg: Literal["Ed25519"] = "Ed25519"
    key_id: str
    public_key_pem: str
    signed_digest: str  # sha256 of canonical report body (everything except "signature")
    value: str  # base64 Ed25519 signature over the canonical report body


class AssuranceReport(_M):
    schema_version: Literal["cvia.assurance-report/v1"] = "cvia.assurance-report/v1"
    report_id: str
    generated_at: str
    tool: dict[str, str]  # {"name", "version", "mode"}
    run: RunSummary
    overall_disposition: Disposition
    headline: str
    key_points: list[str]
    severity_counts: dict[str, int]
    disposition_counts: dict[str, int]
    sections: dict[str, ReportSection]  # keys: "dataset", "model", "provenance", "shift"
    access_assumptions: list[AccessAssumption]
    contributors: list[ContributorRisk]
    findings: list[Finding]
    dataset_audit: DatasetAuditResult | None = None
    model_comparison: ModelComparisonResult | None = None
    provenance: ChainVerificationResult | None = None
    tamper_tests: list[TamperDemoResult] = Field(default_factory=list)
    shift: list[ShiftResult] = Field(default_factory=list)
    coverage: list[CoverageItem]
    unsupported_conditions: list[str]
    limitations: list[str]
    reproducibility: dict[str, Any]
    audit_log: list[AuditLogEntry]
    audit_log_head: str
    signature: ReportSignature | None = None
