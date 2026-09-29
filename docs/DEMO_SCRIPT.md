# YouTube demo script (≈ 5 min 30 s)

Record at **1920×1080**, browser zoom 100 %, dark theme. Every result on screen is computed live by the real
pipeline — nothing is pre-rendered.

## Before recording (reset — repeatable every take)

```bash
python -m cvia selfcheck                      # must print PASS for every capability
python -m cvia serve --port 8000              # then open http://localhost:8000
```

Click **Reset demo** (top-right) before each take. Close other heavy apps (a scenario run takes ~10–20 s on a laptop).
Optional second window: a terminal in an empty folder for the offline-verification shot (Shot 6).

---

## Shot list, narration and expected results

| # | Time | Screen / action | Narration (say this) | Expected on screen |
|---|---|---|---|---|
| 1 | 0:00–0:25 | **Overview** page, empty state. | "Operational computer-vision systems are assembled from many contributors' data, vendor-supplied models and inference outputs. Any one of them can be poisoned, substituted or tampered with — and a checksum only proves a file is unchanged. CVIA Workbench is one evidence-based assurance framework for all three, running fully offline." | Badges **LOCAL · OFFLINE**, **ASSETS VERIFIED**, signing-key id. |
| 2 | 0:25–0:50 | Click **Run Clean Scenario**. Let the stepper finish. | "First, a clean collection: five contributors submitting in both COCO and YOLO formats. The same pipeline audits the data, checks the deployed model, signs every inference and assesses the incoming batch." | All 6 steps green; latest run **ACCEPT**; all five contributors **0.0 · Accept**. |
| 3 | 0:50–2:00 | Click **Run Attack Scenario**. Go to **Contributor Evidence**. Click **C-BRAVO**. Scroll to evidence; open the repeated-pattern finding (drawer). | "Now the attacked version — same data, but one contributor has stamped a small trigger into vehicles and relabelled them 'building'. Nobody told the detector what the trigger looks like, where it is, or who did it. C-BRAVO jumps from zero to **85.7 — Quarantine**. Here is why: the audit recovered a repeated pattern that is near-identical across 16 images yet foreign to the rest of the corpus — every copy comes from this one source, p ≈ 10⁻²⁹. And objects from *other* contributors that look like these say 'vehicle', not 'building'. C-ECHO is flagged for review for a different reason — near-duplicate flooding and three out-of-distribution images. These are evidence-based suspicions, not proof of intent." | C-BRAVO **85.7 HIGH / QUARANTINE**, C-ECHO **49.6 REVIEW**, others **0.0 ACCEPT**; attribution bar (pattern 50.6 pts + label conflicts 35.2 pts); recovered checker pattern + occurrence crops; poisoned sample side by side with a clean vehicle. |
| 4 | 2:00–3:00 | **Model Comparison** (latest run: Approved detector vs Vendor update v1.1). Point at digests, verdict, fingerprint grid, trigger probe. Switch access to **Black-box** and re-run briefly. | "The vendor delivered an 'update'. Its SHA-256 does not match the approved artifact — so it is not the approved model. But a hash says nothing about behaviour. On our fixed reference battery the two models agree almost everywhere — this is what a good backdoor looks like. So we take the trigger recovered from the *data* audit and paste it into objects: the vendor model now calls them 'building' in about 44 % of probes, the approved model in 0 %, and a shuffled-pixel control patch does not produce that label. What this establishes: substitution and a response to the recovered pattern. What it does not: that a model with a matching hash is backdoor-free. With black-box access, the white-box checks are honestly reported as *not assessed*." | Digest mismatch; verdict **substituted**; fingerprint 3/40 inputs changed; probe target rate candidate ≈ 0.44 vs approved 0.00; "establishes / does NOT establish" box; black-box run shows white-box checks **NOT ASSESSED** with reason. |
| 5 | 3:00–4:05 | **Inference Verification**. Click **Verify chain** (green). Tamper Lab: **Alter output**, **Swap model digest**, **Replay record**. | "Every inference is an Ed25519-signed record binding the exact input digest, model digest, pre-processing configuration, output, time, run id, nonce and the previous record's hash. The chain verifies. Now I change one detection — rejected: the output no longer matches its signed digest. Swap the model digest — rejected: signature invalid, and the digest is not an approved model. Replay an old, perfectly signed record — rejected as a replay, first seen at an earlier sequence. The real log is untouched. Two records produced by the vendor model are flagged too: validly signed, but not by an approved model." | Chain **VALID** for approved records; each tamper shows **DETECTED** with its specific reason in red; untouched log re-verified green. |
| 6 | 4:05–4:30 | Click **Export bundle**; in a terminal: `python verify.py records.jsonl --pubkey public_key.pem --approved approved_models.json --checkpoint checkpoint.json` (and optionally the OpenSSL line from VERIFY.md). | "Verification does not need our server: the exported bundle carries a standalone verifier — standard library only — and every payload can also be checked with OpenSSL. Limits: a stolen signing key could forge records, and timestamps are signer-asserted; we document mitigations." | Per-record PASS/FAIL table, exit code. |
| 7 | 4:30–5:05 | **Shift Assessment**: Batch B, then Batch F. | "Batch B shifts well beyond the calibrated threshold — attributed to haze: contrast down, dark-channel up. That is environmental drift, not an attack. Batch F barely moves global statistics, but its high-frequency residual is coherent across all 64 frames — a shared additive pattern, consistent with a universal perturbation, though sensor fixed-pattern noise can look similar. So: review, not a conclusion." | B: **Environmental drift** (haze); F: **Manipulation indicators** (residual coherence), with p-value, CI and null histogram. |
| 8 | 5:05–5:30 | **Assurance Report**; click **bundle.zip** download. Close on Overview. | "Everything ends in one signed assurance report: dispositions with evidence, access assumptions, a coverage matrix of what we detect and what we don't, known limitations, reproducibility digests and a hash-chained audit log. It runs offline and in Docker, and the public build fits Render's free plan. CVIA Workbench — evidence, not assumptions." | Overall **QUARANTINE**; coverage matrix; signature block; downloads. |

## Optional 20-second bonus (if time allows)

Type a seed (e.g. `4242`) and click **Run Attack Scenario**: a freshly generated collection with a different attacked
contributor and a different trigger — the audit finds it again. (Generation adds ~10–15 s.)

## If something goes wrong on camera

* A run seems slow → it is still computing (see the stepper); public mode on Render is ~10× slower than a laptop.
* Start over → **Reset demo**, or restart `python -m cvia serve`.
* Reproduce the exact report offline → `python -m cvia scenario run attack --out out/`.
