# CVIA Workbench — API, pipeline & UI contract (phase 2)

All JSON bodies are the pydantic models in `cvia/core/schemas.py` unless stated. App factory:
`cvia.api.app:create_app()`; module-level `app = create_app()` for uvicorn. Static UI served from `web/` at `/`
(no CDN, no external fonts). API under `/api`. Errors: HTTP 4xx/5xx with
`{"error": {"code": "<machine_code>", "message": "<human readable>"}}` (413 too large, 422 validation, 404 unknown
id, 409 job already running in public mode, 403 disabled in public mode).

## Application context (`cvia/context.py`)

`AppContext` (process singleton via `get_context()`): settings, artifact store, `ModelRegistry`, `SigningKey`,
`AuditLog`, `ResultStore`, `JobManager`, battery (lazy), reference set (lazy), current provenance log.
`reset()` clears runs/results/logs/artifacts (keeps the signing key) — used by "Reset demo".

## Store (`cvia/store.py`)

Bounded in-memory LRU per kind (runs ≤ 10, audits ≤ 6 (with `image_paths`), comparisons ≤ 10, shifts ≤ 20,
reports ≤ 10, verifications ≤ 20). In local mode results are also written to `<data_dir>/results/<kind>/<id>.json`.
Nothing assumes persistence across restarts (Render ephemeral FS).

## Jobs (`cvia/jobs.py`)

`JobManager.submit(kind, fn, steps: list[(key, label)]) -> JobStatus`; one worker thread in public mode (two in
local); job function receives a `JobHandle` with `step(key)`, `done(key, detail)`, `progress(frac)`,
`fail(msg)`; `JobStatus` polled by the UI every ~600 ms. Keep the last 50 jobs. In public mode a second heavy
job while one is running → 409 `job_busy`.

## Pipeline (`cvia/pipeline.py`)

`run_scenario(ctx, scenario: "clean"|"attack", seed: int | None, handle) -> RunSummary`
Steps (JobStep keys/labels):
1. `load` "Load contributions & reference" — seed None → bundled `assets/scenarios/demo-<scenario>`; seed given →
   generate with `cvia.scenarios.build.build_scenario(seed, scenario, <data_dir>/scenarios/seed-<seed>-<scenario>,
   key_path=<data_dir>/answer_keys/...)` (answer key stored apart from the dataset and never passed to detectors).
2. `audit` "Dataset integrity audit" — `run_dataset_audit(dataset, reference=assets/reference)`.
3. `model` "Model integrity" — clean: reference `approved_detector_v1` vs candidate `approved_detector_v1`
   (deployed copy); attack: `approved_detector_v1` vs `vendor_update_v1_1` with the first suspicious
   `CandidateTrigger` from the audit (if any) for the transplant probe. access_level `white_box`.
4. `provenance` "Signed inference & verification" — new `InferenceLog` per run; sign inference of the approved
   model on 6 battery reference scenes; attack only: 2 further records produced by the deployed candidate
   (signature valid, model not approved); verify chain against the approved registry; run the 5 tamper demos on
   copies (alter_output, swap_model, alter_config, replay, break_chain) targeting a valid approved record.
5. `shift` "Distribution-shift assessment" — clean: batch-a (nominal); attack: batch-b, batch-f.
6. `report` "Assurance report" — `build_report(...)` signed; HTML rendered; audit-log entries for every step.
Every step appends an `AuditLog` entry (event names `scenario.started`, `dataset.audit.completed`,
`model.comparison.completed`, `provenance.chain.verified`, `provenance.tamper.tested`, `shift.assessed`,
`report.generated`) whose details carry input digests + result digests.

## Endpoints

### System
* `GET /api/health` → `{"status": "ok", "version", "mode", "uptime_s", "memory_rss_mb", "jobs_running",
  "assets": {"ok", "checked", "digest"} | null}` — cheap; asset manifest verification runs once in a background
  thread at start-up and is reported when ready.
* `GET /api/meta` → `{"tool": {"name", "version"}, "mode", "offline": true, "limits": {...}, "capabilities":
  [{"id", "title", "description"}], "access_matrix": [{"check", "capability", "access_required", "description"}],
  "coverage": [CoverageItem], "scenarios": [{"id": "clean"|"attack", "title", "description"}], "models":
  [ModelInfo], "reference": ReferenceSummary, "shift_batches": [{"name", "title", "n_images"}], "public_key":
  {"key_id", "pem"}, "torch": {"installed": bool, "allowed": bool}}`
* `POST /api/reset` → `{"ok": true}` (clears runs, results, logs, artifacts; keeps signing key).

### Scenarios & runs
* `POST /api/scenarios/{scenario}/run` body `{"seed": int | null}` → `JobStatus` (kind `scenario`; result
  `{"run_id"}`).
* `GET /api/jobs/{job_id}` → `JobStatus`.
* `GET /api/runs` → `[RunSummary]` newest first; `GET /api/runs/latest` → `RunSummary` (404 if none);
  `GET /api/runs/{run_id}` → `RunSummary`.

### Dataset audit
* `GET /api/audits/{audit_id}` → `DatasetAuditResult`.
* `GET /api/audits/{audit_id}/images/{image_key}` → image bytes (as submitted).
* `POST /api/audits` multipart `file` (.zip of a COCO/YOLO collection), optional `name` → `JobStatus` (kind
  `audit`; result `{"audit_id"}`); uses the bundled declared reference for OOD.

### Models
* `GET /api/models` → `[ModelInfo]`; `POST /api/models` multipart `file` (.onnx), `name`, `access_level` →
  `ModelInfo` (public mode: ONNX only, size-limited; PyTorch rejected with reason).
* `POST /api/models/compare` body `{"reference_id", "candidate_id", "access_level": "white_box"|"black_box"|
  "artifact", "trigger_audit_id": str | null}` → `JobStatus` (result `{"comparison_id"}`).
* `GET /api/comparisons/{comparison_id}` → `ModelComparisonResult`.
* `GET /api/battery` → `{"battery_id", "digest", "items": [{"id", "category", "description", "uri"}]}`;
  `GET /api/battery/{input_id}.png` → PNG.

### Provenance
* `GET /api/provenance` → `{"log_id", "n_records", "head_hash", "key_id", "public_key_pem", "records":
  [InferenceRecordView], "approved_models": {sha256: {...}}}` (current log = latest run's log).
* `POST /api/provenance/infer` body `{"model_id", "battery_id"}` or multipart `file` (image) + `model_id` →
  `InferenceRecordView` (appended to the current log).
* `POST /api/provenance/verify` body `{"records": [envelope] | null}` (null = current log) or multipart `file`
  (records.jsonl) → `ChainVerificationResult`.
* `POST /api/provenance/tamper` body `{"kind": "alter_output"|"swap_model"|"alter_config"|"replay"|
  "break_chain", "target_sequence": int | null}` → `TamperDemoResult` (operates on a copy; the real log is
  untouched; `tampered_log_uri` downloads the tampered JSONL).
* `GET /api/provenance/export` → zip (records.jsonl, public_key.pem, approved_models.json, checkpoint.json,
  verify.py, VERIFY.md, payloads/, sigs/). `GET /api/provenance/public_key.pem`.

### Shift
* `GET /api/shift/sets` → `{"reference": ReferenceSummary, "batches": [{"name", "title", "n_images",
  "manifest_sha256", "preview": [uri, ...]}]}`.
* `POST /api/shift/assess` body `{"batch": "<name>"}` or multipart `file` (.zip of images) → `JobStatus`
  (result `{"shift_id"}`).
* `GET /api/shift/{shift_id}` → `ShiftResult`.
* `GET /api/shift/sets/{set_name}/images/{image_key}` → image bytes (`set_name` = `reference` or a batch name
  or an uploaded batch id).

### Reports & audit log
* `GET /api/reports/{run_id}` → `AssuranceReport`.
* `GET /api/reports/{run_id}/report.json` | `/report.html` | `/bundle.zip` → downloads (Content-Disposition).
* `GET /api/audit-log` → `{"entries": [AuditLogEntry], "head", "verified": bool, "detail"}`.
* `GET /api/artifacts/{namespace}/{name}` → evidence artifact bytes.
* `GET /api/scenario-keys/{name}` → ground-truth JSON from `assets/answer_keys/<name>.json` (`demo-clean`,
  `demo-attack`, `shift`, `models`) — for the UI's clearly labelled "reveal scenario ground truth" toggle only.
  Detectors never call this.

## CLI (`python -m cvia`, `cvia/cli.py`, `cvia/__main__.py`)

```
python -m cvia serve [--host 0.0.0.0] [--port 8000]
python -m cvia scenario run {clean,attack} [--seed N] [--out DIR]      # full offline pipeline -> report.json/html/bundle.zip
python -m cvia audit DATASET_DIR [--reference DIR] [--out FILE.json]
python -m cvia models list
python -m cvia models compare REF_ID CAND_ID [--access white_box|black_box|artifact] [--out FILE.json]
python -m cvia infer --model ID --image PATH [--log FILE.jsonl]
python -m cvia verify RECORDS.jsonl --pubkey PEM [--approved JSON] [--checkpoint JSON]
python -m cvia shift --batch DIR [--reference DIR] [--out FILE.json]
python -m cvia generate --seed N --variant {clean,attack} --out DIR [--key FILE]
python -m cvia selfcheck                                                 # asset manifest + quick end-to-end smoke (air-gap install check)
```

## UI (`web/`) — vanilla ES modules, no build step, no external resources

Pages (hash router, left sidebar in this order): Overview → Dataset Audit → Contributor Evidence → Model
Comparison → Inference Verification → Shift Assessment → Assurance Report. Top bar: product name, mode badge
(LOCAL / PUBLIC DEMO), "Run Clean Scenario" / "Run Attack Scenario" (+ optional seed), run progress, "Reset".
Finding cards are clickable and open an evidence drawer (images with SVG box/region overlays, patch grids,
side-by-side pairs, measurements vs thresholds, risk impact, disposition). Legible in a 1080p recording (base
font ≥ 15 px), responsive down to ~1280 px wide and usable on a laptop screen; dark theme default.
