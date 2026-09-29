# CVIA Workbench — internal implementation spec (contract for all modules)

Project: SIH26228 "Trustworthy Computer Vision Integrity Assurance for Data, Models and Inference Outputs in
Multi-Contributor Pipelines" (MoD / Indian Army DGIS). Product: **CVIA Workbench** — one evidence-based
assurance framework for contributed CV datasets, supplied models and inference outputs.

Python package `cvia` (Python ≥3.10, tested on 3.12). Runtime deps ONLY: numpy, pillow, onnx, onnxruntime,
cryptography, fastapi, uvicorn, pydantic v2, python-multipart, jinja2, psutil. **No scipy / sklearn / torch /
opencv at runtime** (torch only in the optional trusted local adapter + training script). No network access at
runtime, no CDNs, no external fonts.

Run python with `PYTHONPATH=.` from the repo root (e.g. `PYTHONPATH=. python -m pytest tests/test_x.py -q`).
Shell: Windows (Git Bash / PowerShell) — use forward slashes in Python paths.

## 0. Non-negotiable honesty & design rules

1. Detectors see only data (pixels, annotations, metadata) — **never** `assets/answer_keys/*`, never file names
   as a signal, never a specific contributor id, never a hard-coded trigger location/colour/size. A grep test
   enforces that `cvia/detectors`, `cvia/models`, `cvia/shift`, `cvia/provenance`, `cvia/datasets` never
   reference `answer_key`.
2. Every finding explains **what was measured, the value, the threshold, and why it matters** (`Finding.reason`
   + `Finding.measurements`), links the affected assets (`AssetRef.uri`) and carries evidence.
3. Poisoning/backdoor findings are phrased as *evidence-based suspicion* ("consistent with a patch-trigger
   backdoor"), not proof. Model hash match = identity with an approved artifact, not absence of hidden behaviour.
   Drift ≠ attack.
4. If a check cannot run (insufficient access, missing dependency, disabled in public mode), return a
   `CheckResult`/`Finding` with `status="not_assessed"` and a concrete `not_assessed_reason`. Never fake results.
5. No invented numbers. Anything displayed as a result must be computed at run time from the inputs.
6. Deterministic: same inputs + params → same result digest (`digest_json`), independent of wall-clock (ids and
   timestamps excluded from the digested content).
7. Budget: must run on Render free (512 MB RAM, ~0.1 shared CPU). Keep peak extra memory per analysis
   < 150 MB, avoid O(N²) memory, prefer float32, stream images (don't hold >400 decoded 160×160 images twice).
   onnxruntime: CPU EP, `intra_op_num_threads=1`, `inter_op_num_threads=1`.

## 1. Shared core (already written — read these files, do not change signatures without need)

| File | What |
|---|---|
| `cvia/config.py` | `get_settings()` → mode (`local`/`public`), `data_dir`, `assets_dir`, `limits`, `allow_torch` |
| `cvia/core/schemas.py` | **the result contract** (pydantic): `Finding`, `Evidence`, `AssetRef`, `Measurement`, `DatasetAuditResult`, `ModelComparisonResult`, `ChainVerificationResult`, `ShiftResult`, `AssuranceReport`, … Evidence `data` conventions are in the module docstring |
| `cvia/core/dataset_model.py` | internal `Dataset`, `ImageRecord`, `Annotation`, `ValidationIssue`, `Submission` dataclasses |
| `cvia/core/canonical.py` | `canonical_json` (strict, float-free, for signing), `fixed()`, `digest_json()` |
| `cvia/core/hashing.py` | `sha256_file/bytes/pixels` |
| `cvia/core/imageio.py` | `load_rgb` (bounded decode), `probe_size`, `to_png_bytes`, `resize_rgb`, `to_gray_f32` |
| `cvia/core/archive.py` | `safe_extract_zip` (traversal / zip-bomb safe) |
| `cvia/core/artifacts.py` | `ArtifactStore` (`put_png(ns, name, arr) -> uri`, `put_bytes`, `get`) + `get_artifact_store()` |
| `cvia/core/findings.py` | `finding_id()`, `default_disposition()`, `worst_disposition()`, `utc_now_iso()`, `new_id()` |
| `cvia/core/uris.py` | `image_key()`, `audit_image_uri()`, `battery_image_uri()`, `shift_image_uri()`, `artifact_uri()` |
| `cvia/datasets/loader.py` | `load_collection(root) -> Dataset` (COCO + YOLO, class mapping by name, validation issues), `load_image_folder(root) -> ([(image_id, path)], meta)` |
| `cvia/detectors/pattern_mining.py` | `mine_patterns(images, groups, params) -> (list[MinedPattern], stats)` — keypoint isolation + dense NCC verification (validated: demo attack → 16/16 poisoned, 0 FP; clean → 0 clusters) |
| `cvia/models/postprocess.py` | `InferenceConfig` (+ `to_canonical()`), `preprocess()`, `decode()` for the `grid_v1` detector |
| `cvia/scenarios/*` | synthetic scene renderer, attack generators, drift transforms, fixture builder (`build_scenario(seed, variant, out_dir, key_path, plan, n_per_contributor)`) |
| `tests/conftest.py` | autouse isolated data dir; `small_scenarios` (24 imgs/contributor clean+attack), `demo_clean_dir`, `demo_attack_dir`, `assets_dir` |

Disposition policy (`default_disposition`): quarantine if severity ≥ high & confidence ≥ 0.7 (or critical);
review if severity ≥ medium; accept otherwise.

## 2. Bundled assets (`assets/`)

* `scenarios/demo-clean`, `scenarios/demo-attack` — 5 contributors (C-ALPHA coco, C-BRAVO yolo, C-CHARLIE coco,
  C-DELTA yolo, C-ECHO coco), ~64 images each, 160×160 JPEG, 4 classes (vehicle, aircraft, building,
  storage_tank), opaque file names. Attack (seed 2026): one contributor carries a stamped 8-px trigger inside 16
  vehicle boxes relabelled to `building`; another contributor has near-duplicate flooding (3 sources × 5 copies)
  + 3 out-of-distribution images. Both scenarios share benign defects (1 box overruns border, 1 exact duplicate,
  1 background image). Which contributor is attacked is **seed-dependent** — never assume.
* `reference/` — declared clean reference distribution (160 JPEG, `reference.json`).
* `shift/batch-a … batch-g/` — incoming batches (64 JPEG each, neutral titles in `batch.json`).
* `battery/` — fixed model reference battery: 28 reference scenes + 12 probes (PNG, `battery.json` with
  per-item `pixels_sha256` and overall `digest`). Contains no trigger.
* `models/` — `approved_detector_v1.onnx`, `vendor_update_v1_1.onnx` (+ torchscript twin of approved),
  `training_report.json`. Input `images` (N,3,160,160) float32 [0,1]; output `preds` (N,9,10,10); ONNX
  `metadata_props` carry `cvia.decoder` / `cvia.input` JSON.
* `answer_keys/` — **ground truth only for evaluation/tests** (never for detectors).

## 3. Module specs

### 3.1 Dataset detectors — `cvia/detectors/`

```python
# cvia/detectors/audit.py
@dataclass
class ReferenceSet:            # declared clean reference images (from datasets.load_image_folder)
    name: str
    items: list[tuple[str, Path]]
    meta: dict                 # includes "manifest_sha256", "n_images"

@dataclass
class AuditParams: ...         # every threshold as a documented field; .as_dict()

@dataclass
class AuditOutput:
    result: DatasetAuditResult
    image_paths: dict[str, Path]   # image_key(image_id) -> path  (the API serves images from this)

def run_dataset_audit(dataset: Dataset, reference: ReferenceSet | None, audit_id: str,
                      store: ArtifactStore | None = None, params: AuditParams | None = None,
                      progress: Callable[[str, float], None] | None = None) -> AuditOutput
def load_candidate_trigger(store: ArtifactStore, trig: CandidateTrigger) -> np.ndarray   # HxWx3 uint8
```

Detectors (each its own module, each returns findings + stats; the audit records a `DetectorRun` per detector):
* `structural` — ValidationIssues → findings (group identical low-severity codes per contributor).
* `duplicates` — exact (file SHA-256 and decoded-pixel SHA-256) and near duplicates (64-bit pHash via DCT +
  dHash, mirror-invariant, Hamming threshold, verified with a finer similarity); duplicate clusters;
  **conflicting labels** inside clusters; **near-duplicate flooding** (cluster sizes / per-contributor share of
  images in clusters, compared to other contributors). Provide duplicate-group ids to pattern mining so
  duplicates cannot vouch for each other.
* `label_consistency` — per-object crop features (rotation-tolerant: colour moments of the foreground, radial
  profile, Hu moments of a foreground mask, size, fill ratio, edge density); **cross-contributor kNN**: an object's
  label is compared with the labels of its k nearest objects *from other contributors* (a coordinated source
  cannot vouch for itself). Flag if ≥ majority disagree with strong consensus. Contributor-level **systematic
  label anomaly** = concentrated (given → consensus) confusion pairs with a binomial enrichment test vs the other
  contributors' conflict rate.
* `ood` — global image features (colour moments, hue/saturation histograms, luminance histogram, gradient/edge
  statistics, high-frequency energy ratio, colourfulness, dark-channel). kNN distance to the **declared reference**
  (if given; threshold calibrated by leave-one-out distances within the reference, e.g. 99th percentile × margin)
  else to pooled data excluding the image's own contributor. Report the calibrated threshold.
* `patterns` — wraps `pattern_mining.mine_patterns`; for each cluster computes contributors distribution,
  **source concentration**, **binomial enrichment p-value** of the dominant contributor vs its share of images,
  **label association** (label of the annotation box containing each occurrence centre vs base rate → lift),
  **placement** (inside/outside boxes), **co-occurring label conflicts** (occurrence boxes flagged by
  label_consistency) and a transparent **suspicion** score. Saves the recovered pattern PNG + per-occurrence crops
  to the artifact store; emits `PatternCluster`s, per-image findings ("carries repeated pattern P"), a
  cluster-level finding and `CandidateTrigger`s (for model probing) for suspicious clusters.
* `contributor_risk` — aggregation: risk = 100·(1 − Π_d(1 − w_d·s_d)) over components (repeated_pattern,
  label_consistency, near_duplicates, ood, structural), log-share attribution of points (sums to risk). Strength
  s_d ∈ [0,1] from effect size + enrichment significance vs. other contributors (document formula in code +
  `RiskComponent.stats`). Bands: <25 low/accept, 25–59 elevated/review, ≥60 high/quarantine. Every sample
  finding carries `risk_impact` for its contributor component.

`ImageView.uri = audit_image_uri(audit_id, image_id)`; flags/finding_ids populated. Findings sorted by severity.
Demo expectations: attack → the poisoned contributor is the unique top risk (high/quarantine), the flooding/OOD
contributor elevated (review), others low; clean → all low/accept (benign defects visible as info/low findings).

### 3.2 Model integrity — `cvia/models/`

```python
# registry.py — bundled manifest assets/models/models.json + uploads
class ModelRegistry:
    def __init__(self, settings: Settings | None = None)
    def list(self) -> list[ModelInfo]
    def get(self, model_id: str) -> ModelInfo
    def path(self, model_id: str) -> Path
    def adapter(self, model_id: str) -> ModelAdapter        # lazy; LRU of ≤2 open sessions
    def register_upload(self, filename: str, data: bytes, name: str | None, access_level: str) -> ModelInfo
    def approved_digests(self) -> dict[str, dict]           # sha256 -> {model_id, name, version}
# adapters.py
class NotAssessed(Exception): reason: str
class ModelAdapter(Protocol):
    info: ModelInfo
    def run_raw(self, batch: np.ndarray) -> np.ndarray      # (N,3,H,W) float32 -> raw (N,C,G,G)
    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]
    def interface(self) -> ModelInterface
    def parameters(self) -> dict[str, np.ndarray]           # white-box; raise NotAssessed(reason)
    def graph_summary(self) -> dict                          # white-box
# onnx_adapter.py (always available), torch_adapter.py (local + CVIA_ALLOW_TORCH + trusted digest allowlist only)
# battery.py: load_battery(assets_dir) -> Battery (verifies pixel digests; raises on mismatch)
# fingerprint.py: behavioural_fingerprint(adapter, battery, cfg) -> Fingerprint (quantised raw outputs digest + decoded)
# trigger_probe.py: trigger_transplant_probe(ref_adapter, cand_adapter, battery, trigger_px, placement, target_label, cfg, store, ns) -> TriggerProbeSummary
# compare.py
def compare_models(registry, reference_id, candidate_id, access_level, comparison_id, store=None,
                   candidate_trigger: tuple[CandidateTrigger, np.ndarray] | None = None,
                   cfg: InferenceConfig | None = None) -> ModelComparisonResult
```
Checks (each a `CheckResult` with `access_required`): artifact identity (SHA-256 vs approved registry and vs
reference), interface/signature, graph structure (white-box), parameter statistics / per-tensor diff
(white-box), behavioural fingerprint on the battery (black-box), candidate-trigger transplant probe (black-box +
a trigger recovered by a dataset audit; with a same-size **control patch** from shuffled trigger pixels).
`establishes` / `does_not_establish` lists must be precise (hash match ≠ no backdoor; behavioural difference ≠
proof of malice; probe only tests the recovered pattern, etc.). PyTorch pickle/checkpoint files are never
deserialised in public mode; state_dict only via `torch.load(weights_only=True)` in trusted local mode.
`scripts/derive_models.py` (no torch) derives `tampered_head_v1.onnx` (edits a head initializer of the approved
model) and `reexport_v1.onnx` (same weights, different metadata) and writes `assets/models/models.json`.

### 3.3 Inference provenance — `cvia/provenance/`

Signed envelope (JSONL, one per line):
```json
{"payload": {"schema": "cvia.inference-record/v1", "log_id": "...", "sequence": 3, "run_id": "<uuid4>",
             "nonce": "<32 hex>", "timestamp": "2026-09-28T10:00:00.123456Z",
             "input": {"sha256": "...", "width": 160, "height": 160, "source": "battery:ref-03"},
             "model": {"model_id": "...", "name": "...", "sha256": "...", "format": "onnx"},
             "config": {"sha256": "<sha256 of canonical_json(params)>", "params": {...float-free...}},
             "output": {"sha256": "<sha256 of canonical_json(detections)>",
                        "detections": [{"label": "vehicle", "score": "0.912346", "bbox": ["12.50","30.00","20.00","11.00"]}]},
             "prev_record_hash": "<64 hex; genesis = 64 zeros>", "key_id": "<16 hex>"},
 "record_hash": "<sha256(canonical_json(payload))>", "signature": "<base64 Ed25519 over canonical_json(payload)>",
 "alg": "Ed25519"}
```
`canonical_json` = sorted keys, `(",", ":")` separators, UTF-8, no floats → reproducible by any JCS or plain
`json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False)`. Signature verifiable with OpenSSL:
`openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in payload.json -sigfile record.sig`.

```python
# keys.py
class SigningKey: key_id: str; public_key_pem: str; def sign(data: bytes) -> bytes; def public_key(self)
def load_or_create_signing_key(settings=None) -> SigningKey  # env CVIA_SIGNING_KEY (PEM or base64 PKCS8) > data_dir/keys/signing_key.pem (created 0600) ; public mode: ephemeral per process unless env set
def key_id_for_public_pem(pem: str) -> str
# records.py
def detections_payload(dets: list[dict]) -> list[dict]; def config_payload(cfg: InferenceConfig) -> dict
def build_payload(...) -> dict; def seal(payload: dict, key: SigningKey) -> dict
class InferenceLog: log_id, append(...), envelopes(), head_hash(), checkpoint(key) -> dict (signed "cvia.checkpoint/v1")
class ProvenanceService: def record_inference(adapter, model_info, image: np.ndarray, source: str, cfg) -> (envelope, detections)
# verify.py
def verify_records(envelopes, public_key_pem, approved_models: dict | None = None, checkpoint: dict | None = None,
                   input_resolver=None, reexecutor=None) -> ChainVerificationResult
# tamper.py
def make_tampered(envelopes, kind, target_sequence=None) -> (list[dict], title, description, expected_failure)
def run_tamper_demo(envelopes, kind, public_key_pem, approved_models, target_sequence=None) -> TamperDemoResult
# export.py
def export_bundle(envelopes, public_key_pem, approved_models, checkpoint) -> bytes  # zip: records.jsonl, public_key.pem, approved_models.json, checkpoint.json, verify.py, VERIFY.md, payloads/*.json + sigs/*.sig (openssl-ready)
# standalone_verify.py — copied into the bundle as verify.py; stdlib only (+ uses `cryptography` if installed, else a pure-Python RFC 8032 Ed25519 verifier)
# audit_log.py
class AuditLog: def append(event, subject, details) -> AuditLogEntry; def entries(); def head(); def verify() -> tuple[bool, str]
```
Verifier checks and **specific** failure reasons: schema; key id; signature; record_hash; output digest
consistency ("output altered"); config digest consistency; chain link (prev hash — "broken chain / deleted or
reordered record"); sequence contiguity; replay (duplicate run_id/nonce/record — "replayed record, first seen at
sequence k"); model approved (digest not in approved registry — "model digest not approved: substituted model");
optional input digest and re-execution; optional checkpoint (tail truncation). Tamper kinds: `alter_output`,
`swap_model`, `alter_config`, `replay`, `break_chain`.

### 3.4 Distribution shift — `cvia/shift/`

```python
def assess_shift(reference: list[tuple[str, Path | np.ndarray]], batch: list[tuple[str, Path | np.ndarray]],
                 reference_summary: ReferenceSummary, batch_summary: ReferenceSummary, shift_id: str,
                 store: ArtifactStore | None = None, params: ShiftParams | None = None,
                 batch_description: str = "", uri_fn: Callable[[str, str], str] | None = None) -> ShiftResult
```
Per-image interpretable features (photometric, optical, spectral, content). Score: MMD² (RBF, median-heuristic
bandwidth fixed from the reference) on reference-standardised features; **calibration**: null distribution from
≥200 random reference sub-batches of the same size vs the remaining reference (99th percentile threshold, false
alarm target 1%); permutation p-value; bootstrap CI. Per-feature effect size + KS statistic (numpy
implementation) with a calibrated KS threshold. Manipulation indicators (each calibrated on reference
sub-batches): **residual coherence** (energy of the batch-mean high-pass residual vs mean per-image residual
energy — a shared additive pattern is coherent; independent noise is not), **repeated localised pattern**
(pattern_mining on the batch), **subset concentration** (share of individually anomalous images). Verdict:
`manipulation_indicators` if any manipulation indicator triggers; else `environmental_drift` if score >
threshold and attributable (haze, low light, blur/sensor, noise, scene content); else `unexplained_shift` if
score > threshold; else `no_material_shift`. `uncertainty` text states p-value, CI, sample size, and that
coherent residuals can also come from sensor fixed-pattern noise.

### 3.5 Reporting — `cvia/reporting/`

```python
# coverage.py: COVERAGE: list[CoverageItem]; UNSUPPORTED_CONDITIONS: list[str]; LIMITATIONS: list[str]
# builder.py
def build_report(run: RunSummary, audit, comparison, provenance, tamper_tests, shifts, audit_log, audit_log_head,
                 signer=None, mode="local") -> AssuranceReport          # signs canonical body if signer given
def verify_report_signature(report: dict, public_key_pem: str) -> bool
# html.py
def render_html(report: AssuranceReport, inline_images: dict[str, bytes] | None = None) -> str   # self-contained, print-friendly
# export.py
def export_report_bundle(report, html, inference_envelopes, public_key_pem, approved_models, checkpoint) -> bytes
# schema_export.py:  python -m cvia.reporting.schema_export -> schemas/assurance-report.schema.json
```
Report signature: Ed25519 over `canonical_json(normalize_floats(report_without_signature))`.

### 3.6 API / pipeline / CLI (phase 2) — `cvia/pipeline.py`, `cvia/store.py`, `cvia/jobs.py`, `cvia/api/`, `cvia/cli.py`
See `docs/dev/API_CONTRACT.md`.

## 4. Testing conventions

* `tests/test_<area>.py`; pytest; run with `PYTHONPATH=. python -m pytest tests/test_<area>.py -q`.
* Use `small_scenarios` / generated data or tiny in-test ONNX models (built with `onnx.helper`) — tests must pass
  offline and should each take < 30 s (mark longer ones `@pytest.mark.slow`).
* Answer keys may be read **only in tests/evaluation** to score results.
