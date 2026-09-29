# Remaining work — what is not built yet (and why it matters)

The prototype is complete end to end for the SIH26228 scope. It was evaluated on held-out synthetic seeds; see
[EVALUATION.md](EVALUATION.md). This list is honest about what would be needed next, ordered by priority.
Items marked **(measured gap)** come directly from our own evaluation results.

## P0 — before any field trial

| # | Item | Why | Notes |
|---|---|---|---|
| 1 | **Shift-tolerant trigger mining** (measured gap) | Fine, low-contrast two-colour triggers (1–2 px cells) were recovered in only 2/9 held-out runs, against 11/12 for dark+bright triggers. When aligned exactly, the copies correlate at 0.988, so the pattern is present; the miss is caused by keypoint-anchor instability. | Add ±1–2 px shift-tolerant seed matching on candidate pairs, then re-validate clean-data false positives on *new* held-out seeds. A quick attempt with colour-energy anchors was reverted because it produced a spurious cluster. Analysis: `var/dev-reports/pattern_miss_rootcause.md`. |
| 2 | **Validation on real imagery** | All numbers so far come from procedurally generated overhead scenes. | Run the evaluation harness on real COCO/YOLO ISR data with a red-team poisoning protocol, then recalibrate thresholds on a dev split only. |
| 3 | **Hardware-protected signing keys** | A stolen key can forge valid inference records; signatures cannot detect that. | Support PKCS#11 / HSM / TPM signing, key rotation with a revocation list, and key-id pinning in verifiers. |
| 4 | **External checkpoint anchoring** | Truncating the tail of a log is detectable only against a checkpoint held outside the signer's control. | Periodically anchor signed checkpoints to a witness or append-only register (e.g. a permissioned ledger); add witness co-signing. |
| 5 | **Docker image build and Render deployment** | Docker is not installed on the development machine, so the image has not been built. Deployment needs the team's GitHub and Render accounts. | Run `docker build -t cvia-workbench .` and `docker run -p 8000:8000 cvia-workbench`, then use the Render Blueprint from `render.yaml`. Record the image size and the cold-start time (see [DEPLOYMENT.md](DEPLOYMENT.md)). |

## P1 — coverage extensions

| # | Item | Why |
|---|---|---|
| 6 | Blended / invisible / warping / sample-specific trigger detection | These are unsupported at dataset level (see the coverage matrix). They need feature-space methods such as spectral signatures or activation clustering, using a reference model's features. |
| 7 | White-box model-side trigger reconstruction (Neural-Cleanse style) | The model probe currently tests only triggers recovered from the audited data. A backdoor whose trigger never appears in that data is visible only as behavioural divergence. |
| 8 | Collusion-robust label consensus | Cross-contributor kNN assumes an honest majority for each appearance. It should add source-reputation weighting and a trusted "gold" subset. |
| 9 | Stronger risk policy for label-only attacks | Label evidence alone caps a contributor at 55 (review). Decide with users whether a strong systematic A→B mislabel should quarantine the source. |
| 10 | Richer OOD features | The OOD detector is global-appearance only. Images that look in-distribution but carry wrong content are missed; adding learned embeddings from a trusted backbone would help. |
| 11 | Per-image adversarial-perturbation detection | Only batch-level universal perturbations are indicated today. |
| 12 | Real-time and streaming mode | Records are signed per inference already. Next steps are streaming shift monitoring on sliding windows and alerting. |

## P2 — engineering and operations

| # | Item | Notes |
|---|---|---|
| 13 | Persistent multi-user store with role-based access | Public mode is intentionally ephemeral; local mode stores JSON files. Add a database, users and roles, and analyst sign-off on each disposition. |
| 14 | Remove the `style-src-attr 'unsafe-inline'` CSP allowance | The UI sets some inline `style` attributes (bar widths). Move these to the CSSOM or classes so the CSP can be fully strict. |
| 15 | Larger-dataset scaling | Pattern mining caps descriptors at 60,000; large corpora should be audited in partitions or with an approximate-NN index. |
| 16 | Accessibility and i18n pass | Hindi and English UI strings, and a screen-reader audit. |
| 17 | Final links in the presentation | Add the YouTube and Render URLs to `scripts/build_deck.py` (`--video-url`, `--demo-url`) and rebuild the deck. |

## What *is* complete (for reference)

Dataset audit (COCO/YOLO, structural validation, duplicates and flooding, cross-contributor label consistency,
trigger mining, OOD, contributor risk), model integrity (SHA-256 identity, interface/graph/parameter diff,
behavioural fingerprint, trigger transplant probe, access-level gating, trusted TorchScript adapter), signed
hash-chained inference provenance with offline and OpenSSL verification and tamper demonstrations, calibrated
distribution-shift assessment with drift-vs-manipulation indicators, signed JSON/HTML assurance reports with
coverage and limitations, a web UI, a CLI, the held-out evaluation, the Docker/Render configuration, and
455 automated tests passing (3 skipped).
