# Threat model

This document states what the CVIA Workbench defends against, what evidence it produces, what it assumes and
where its guarantees end. It covers both the **assured pipeline** (contributed data → supplied model →
inference outputs) and the **workbench itself** as an application.

## 1. System context

```
 Contributors (untrusted)         Vendors (untrusted until approved)        Deployed runtime (semi-trusted)
   COCO / YOLO submissions   ──▶    ONNX / TorchScript models        ──▶     inference on images
            │                                 │                                     │
            ▼                                 ▼                                     ▼
   Dataset integrity audit        Model integrity checks               Signed, hash-chained inference records
            │                                 │                                     │
            └──────────────▶  Analyst (trusted, air-gapped workstation)  ◀──────────┘
                                   findings · dispositions · signed report · audit log
                                                  │
                                                  ▼
                                  Independent verifier (verify.py / OpenSSL)
```

**Assets protected:** integrity of training data and its labels; identity and behaviour of approved models;
integrity, origin and ordering of inference outputs; integrity of the assurance report and audit trail;
confidentiality of the signing key.

**Trust boundaries:** every contributor submission and every supplied model file crosses a boundary and is
treated as hostile input. The analyst workstation runs the workbench in `local` (air-gapped) mode. The
internet-facing demo runs in `public` mode with stricter limits (see §5).

## 2. Adversaries and coverage

| # | Adversary | Capability | What CVIA measures | Evidence produced | Residual risk |
|---|---|---|---|---|---|
| A1 | Malicious contributor — patch backdoor | Stamps a small pattern on some images and relabels the host object (BadNets-style) | Repeated, *isolated* near-identical patches across images (keypoint isolation + dense NCC); source concentration + binomial enrichment; label association; cross-contributor label disagreement on the same objects | Recovered pattern, every occurrence with location, per-contributor counts, side-by-side poisoned vs. clean object, contributor risk attribution | Blended / invisible / warping / sample-specific triggers, triggers that vary per image, physical triggers |
| A2 | Malicious contributor — label manipulation | Flips labels randomly or systematically (A→B) | Cross-contributor kNN label consistency; concentrated confusion pairs with enrichment test | "k of k nearest objects from other contributors are labelled X"; confusion-pair table | Colluding majority of contributors; classes that are visually ambiguous in the feature space |
| A3 | Malicious or careless contributor — flooding / duplicates | Submits many near-copies (to over-weight a pattern) or duplicates with conflicting labels | Perceptual hashing (pHash + dHash, mirror-invariant) with verification; clusters; conflicting label sets | Duplicate clusters, Hamming distances, label sets per member | Heavy geometric/photometric edits beyond hash tolerance |
| A4 | Contributor inserting off-domain data | Adds out-of-distribution images | kNN distance in a global feature space to the **declared clean reference**, threshold calibrated by leave-one-out on the reference | Distance vs. calibrated threshold, nearest reference image | OOD that matches global statistics (semantic OOD) |
| A5 | Vendor / supply chain — model substitution | Supplies a different or retrained model | SHA-256 identity vs. approved registry; behavioural fingerprint on a fixed reference battery | Digests side by side; per-input changed predictions and confidences | A different model that behaves identically on the battery |
| A6 | Insider — post-approval parameter tampering | Edits weights of an approved artifact | Identity + (white-box) per-tensor diff localises the edit; (black-box) fingerprint | Changed tensor names, relative change, affected predictions | Without white-box access only behavioural divergence is observable |
| A7 | Vendor — backdoored model | Model reacts to a trigger | Transplant probe with the trigger **recovered from audited data** vs. a shuffled-pixel control; behavioural divergence from the approved reference | Flip / target rates for reference, candidate and control | Triggers never seen in audited data; an *approved* model that is itself backdoored (hash match proves identity only) |
| A8 | Attacker on the output path | Alters outputs, swaps the model digest, alters config, replays, deletes or reorders records | Ed25519 signature over canonical JSON; recomputed output / config digests; hash chain; sequence contiguity; nonce / run-id replay ledger; approved-model registry; optional input re-hash and re-execution | Per-record check matrix with the specific failure reason | Tail truncation without an external checkpoint; a compromised signing key |
| A9 | Environment | Weather, illumination, optics, sensor replacement, new terrain | MMD² on interpretable features, calibrated null, attribution of the moved feature groups | Score vs. threshold, p-value, CI, per-feature effect sizes, examples | Gradual drift below the calibrated threshold |
| A10 | Input manipulation at batch level | Universal additive perturbation; patch insertion into incoming frames | Residual coherence across the batch; repeated-pattern mining on the batch; subset concentration | Indicator values vs. calibrated null | Per-image adversarial perturbations; sensor fixed-pattern noise also produces coherent residuals (flagged for review, not attributed to an attacker) |
| A11 | Signing-key thief | Signs arbitrary records | **Not detectable by signature checks.** | — | Mitigations in §4 |

## 3. Assumptions

1. **Honest majority across sources** for label consensus: an object's label is judged by objects from *other*
   contributors. A single source cannot vouch for itself; several colluding sources can.
2. The **declared clean reference distribution** is curated and genuinely clean. Shift and OOD scores are
   relative to it.
3. The **approved-model registry** (SHA-256 allowlist) and the **public verification key** reach verifiers over an
   authentic channel (printed, handed over, or pinned in the verifier deployment).
4. Timestamps inside records are **asserted by the signer's clock**, not by a trusted time-stamping authority.
5. The reference battery and the probe images are fixed and versioned (`battery.json` digest); a behavioural
   fingerprint is only comparable across identical batteries and identical pre/post-processing configuration.
6. Findings are **evidence-based suspicions** to support an analyst's decision. Disposition recommendations
   (Accept / Review / Quarantine) are policy suggestions, not automated enforcement.

## 4. Provenance guarantees and their limits

What a valid record chain **does** establish, given the signing key was not compromised:

* the output, model digest, configuration digest and input digest are exactly those the signer bound together;
* no record in the verified range was altered, deleted, inserted or reordered;
* no record was replayed (duplicate run id / nonce / record) within the verified log, or across logs when the
  verifier keeps a seen-nonce ledger;
* whether the bound model digest is on the approved registry.

What it **does not** establish:

* that the model computation was correct — unless the verifier re-executes the model on the original input
  (supported: `reexecutor` / input re-hash), a signer can sign a wrong output;
* that nothing was removed from the **tail** of the log — detect with a signed checkpoint (head hash + count)
  held outside the signer's control;
* anything at all if the **signing key is compromised**. Mitigations: keep the key in an HSM/TPM or smart card;
  rotate keys and publish a revocation list; require witness co-signatures on checkpoints; periodically anchor
  checkpoint hashes to an external append-only register (a permissioned ledger such as Hyperledger Fabric or a
  transparency log — the hash chain is the same primitive, so anchoring is a deployment choice that does not
  require network access inside the air-gapped enclave). *This submission implements the local hash chain and
  signed checkpoints; it does not include a distributed ledger.*

## 5. The workbench as an application (STRIDE summary)

| Threat | Control |
|---|---|
| Malicious archive (zip slip, absolute paths, symlinks, zip bombs, huge member counts) | `cvia/core/archive.py`: path normalisation, symlink/special-file rejection, member and size caps, per-member and aggregate ratio caps, streamed byte counting that does not trust headers, allowlisted extensions |
| Image decompression bombs / malformed images | `cvia/core/imageio.py`: header probe before decode, pixel and side limits, Pillow bomb check promoted to error, format allowlist |
| Code execution via model files | PyTorch pickle/checkpoints are **never deserialised in public mode**; locally only TorchScript/state_dict files whose SHA-256 is in the trusted allowlist, with `weights_only=True` for state dicts; ONNX restricted to standard op domains, no external-data tensors, CPU EP |
| Resource exhaustion (public service) | upload/image/model/archive limits, one heavy job at a time, bounded result stores, lazy model loading with small LRU |
| Path traversal on evidence endpoints | images are served by opaque keys looked up in the audit's own index; artifact names are strictly validated |
| XSS in UI / report | all API text escaped client-side; Jinja autoescape in the HTML report; restrictive Content-Security-Policy; no third-party scripts |
| Secrets in source control | signing keys live under the data directory (git-ignored) or in `CVIA_SIGNING_KEY`; a test fails if private key material is tracked |
| Repudiation of analyst actions | every workbench action is appended to a hash-chained, signed audit log included in the report |
| Tampered bundled assets | `assets/MANIFEST.json` (SHA-256 of every asset) is verified at start-up and shown in the UI |
