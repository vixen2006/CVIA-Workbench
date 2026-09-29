"""Dataset integrity detectors for multi-contributor computer-vision datasets.

Entry point: :func:`run_dataset_audit` (see :mod:`cvia.detectors.audit`). Detectors see only pixels,
annotations and submission metadata; they never use ground truth, file names as a signal, contributor
identities or prior knowledge of any trigger. Every finding states what was measured, the value, the
threshold and why it matters, and suspicion is phrased as evidence, not proof.

Modules:

* :mod:`~cvia.detectors.structural` — loader validation issues and decode failures
* :mod:`~cvia.detectors.duplicates` — exact / near duplicates, conflicting labels, flooding
* :mod:`~cvia.detectors.label_consistency` — cross-contributor kNN label consensus, systematic anomalies
* :mod:`~cvia.detectors.ood` — out-of-distribution screening with a calibrated threshold
* :mod:`~cvia.detectors.pattern_mining` / :mod:`~cvia.detectors.patterns` — repeated trigger-like patterns
* :mod:`~cvia.detectors.contributor_risk` — transparent per-contributor risk aggregation
"""

from cvia.detectors.audit import (
    AuditOutput,
    AuditParams,
    ReferenceSet,
    load_candidate_trigger,
    result_digest,
    run_dataset_audit,
)

__all__ = ["AuditOutput", "AuditParams", "ReferenceSet", "load_candidate_trigger", "result_digest",
           "run_dataset_audit"]
