# CVIA Workbench — Computer Vision Integrity Assurance

**Smart India Hackathon 2026 · SIH26228** — *Trustworthy Computer Vision Integrity Assurance for Data, Models and
Inference Outputs in Multi-Contributor Pipelines* (Ministry of Defence / Indian Army, DGIS · Blockchain &
Cybersecurity) · Team VectorZ

One evidence-based assurance framework for **contributed CV datasets**, **supplied models** and **inference outputs**
that runs fully **offline** (air-gapped) and also as a bounded public demo (Docker / Render free plan).

## UI screenshots

| Overview | Dataset Audit |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Dataset Audit](docs/screenshots/dataset.png) |

| Contributor Evidence | Model Comparison |
|---|---|
| ![Contributor Evidence](docs/screenshots/contributors.png) | ![Model Comparison](docs/screenshots/model.png) |

| Inference Verification | Shift Assessment |
|---|---|
| ![Inference Verification](docs/screenshots/inference.png) | ![Shift Assessment](docs/screenshots/shift.png) |

| Assurance Report |
|---|
| ![Assurance Report](docs/screenshots/report.png) |

| Capability | What it does |
|---|---|
| 1 · Dataset integrity | Loads COCO + YOLO submissions (class mapping by name) and checks structure, exact and near duplicates, flooding, cross-contributor label consistency, repeated trigger-like patterns and out-of-distribution images. The evidence is combined into a transparent risk score per contributor. |
| 2 · Model integrity | SHA-256 identity against an approved registry, interface/graph/per-tensor diff (white-box), a behavioural fingerprint on a fixed reference battery (ONNX CPU, black-box), and a transplant probe that uses the trigger recovered from the data audit. Checks that need more access are reported as **not assessed**, with the reason. |
| 3 · Inference provenance | Ed25519 signature over canonical JSON binding the input, model and config digests, output, timestamp, run id, nonce, sequence and previous-record hash. Offline verifier (`verify.py`, pure-Python fallback) and OpenSSL. Detects altered outputs, swapped model digests, changed config, broken chains and replays. |
| 4 · Distribution shift | MMD² on interpretable features, with a threshold calibrated on reference sub-batches (1 % false alarm), a p-value and a CI. Environmental drift attribution is separated from manipulation indicators (residual coherence, repeated patch). |
| 5 · Analyst assurance | Every finding carries the asset, detector, reason, measurement vs threshold, evidence, severity/confidence and an **Accept / Review / Quarantine** decision. Output is a signed JSON + HTML report with a coverage matrix, limitations, access assumptions and a hash-chained audit log. |

Architecture: [docs/architecture.svg](docs/architecture.svg) · Threat model: [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)

## Quick start (local, offline)

Requires Python 3.11+ (tested on 3.12).

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.lock                    # exact pins; or requirements.txt (bounded ranges)
python -m cvia selfcheck                            # verifies bundled assets + smoke-tests every capability
python -m cvia serve --port 8000                    # open http://localhost:8000
```

In the UI, click **Run Clean Scenario** (ends in *Accept*), then **Run Attack Scenario** (ends in *Quarantine*).
Both run the real pipeline on bundled, reproducible data. Enter a seed to generate a fresh scenario with a different
attacker and trigger.

**Air-gapped install:** on a connected machine run `pip download -r requirements.lock -d wheelhouse`, carry the
folder across, then run `pip install --no-index --find-links wheelhouse -r requirements.lock`. At runtime there are
no cloud APIs, CDNs, remote fonts or model downloads (a test enforces this for the UI). See
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## CLI (offline)

```bash
python -m cvia scenario run attack --out out/attack      # full pipeline → report.json, report.html, bundle.zip
python -m cvia audit assets/scenarios/demo-attack --out audit.json
python -m cvia models list
python -m cvia models compare approved_detector_v1 vendor_update_v1_1 --access white_box
python -m cvia shift --batch assets/shift/batch-b
python -m cvia verify records.jsonl --pubkey public_key.pem --approved approved_models.json
python -m cvia generate --seed 4242 --variant attack --out my-scenario
```

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest                                   # 455 passed, 3 skipped (≈ 4 min)
python scripts/evaluate.py --quick                 # held-out evaluation (full run ≈ 20 min)
```

Measured on held-out synthetic seeds ([docs/EVALUATION.md](docs/EVALUATION.md)):

- Attacked contributor ranked #1 in **49/50** attack runs.
- **0/25** clean contributors wrongly raised.
- Model verdicts correct in **16/16** pairs.
- Tampered provenance logs rejected **350/350**, with the correct reason in 350/350.
- Shift: false alarms **0/20**, environmental drift detected **30/30**, universal perturbations flagged **20/20**, patch insertion flagged **8/15**.
- Known gap: fine, low-contrast two-colour triggers are found in only **2/9** runs.

These results are on synthetic data; we make **no claim of universal backdoor detection**.

## Docker / Render

```bash
docker build -t cvia-workbench .
docker run --rm -p 8000:8000 -e PORT=8000 cvia-workbench           # public mode, binds 0.0.0.0:$PORT
docker compose up cvia-local                                          # offline workbench with a persistent key
```

**Render:** push to GitHub, then Render → **New → Blueprint** → select the repo (`render.yaml`: free plan, Docker,
health check `/api/health`). This step needs your GitHub and Render accounts. Optionally set `CVIA_SIGNING_KEY` as a
secret so the key is stable across restarts.

Measured on this machine: public-mode peak RSS **≈ 256 MB** (limit 512 MB). A full attack scenario uses about 10 CPU-s
warm and 19 CPU-s cold, which projects to roughly 1.5–3 min at Render's 0.1 CPU. That figure is a projection, not a
Render measurement. The Docker image has **not** been built here because Docker is not installed on the development
machine, and nothing has been deployed yet.

## Repository layout

```
cvia/core        result contract (schemas), canonical JSON, hashing, safe image/ZIP I/O, artifacts
cvia/datasets    COCO + YOLO adapters, validation, upload ingestion
cvia/detectors   duplicates, label consistency, pattern mining, OOD, structural, contributor risk, audit
cvia/models      registry, ONNX + trusted TorchScript adapters, battery, fingerprint, trigger probe, compare
cvia/provenance  keys, signed records, hash chain, verifier, tamper demos, export bundle, audit log
cvia/shift       features, MMD calibration, manipulation indicators, assessment
cvia/reporting   report builder, coverage matrix, signing, HTML, export bundle, JSON schema
cvia/scenarios   synthetic scene generator, attacks, drift, fixtures (never imported by analysis code)
cvia/api, cli.py FastAPI app + offline CLI;  web/  offline UI (vanilla JS, no build step)
assets/          bundled scenarios, reference set, shift batches, battery, models, MANIFEST.json
                 (assets/answer_keys = ground truth for evaluation only — detectors never read it)
scripts/         build_assets, train_models, derive_models, evaluate, measure_memory, smoke_venv, build_deck
```

## Documentation

- [FORMATS.md](docs/FORMATS.md): supported COCO/YOLO and model formats.
- [COVERAGE.md](docs/COVERAGE.md): the attack coverage matrix and limitations.
- [REPORT schema](schemas/assurance-report.schema.json) and a [sample report](samples/sample-report.html).
- [EVALUATION.md](docs/EVALUATION.md): held-out evaluation results.
- [THREAT_MODEL.md](docs/THREAT_MODEL.md): threat model.
- [DEPLOYMENT.md](docs/DEPLOYMENT.md): installation and deployment.
- [DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): YouTube demo script with reset steps.
- [JUDGE_QA.md](docs/JUDGE_QA.md): likely judge questions and answers.
- [REMAINING_WORK.md](docs/REMAINING_WORK.md): what is not built yet.
- The presentation is at `docs/presentation/SIH26228_VectorZ_CVIA_Workbench.pptx`, with a PDF copy alongside.

Fixtures are reproducible with `python scripts/build_assets.py --manifest`. The demo models come from
`scripts/train_models.py` (torch, development only) and `scripts/derive_models.py`. The assessment never retrains
anything.
