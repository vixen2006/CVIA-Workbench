"""Distribution-shift assessment of incoming image batches against a declared clean reference.

Public entry point: :func:`assess_shift` (with :class:`ShiftParams`). The method — interpretable per-image
features, a calibrated kernel two-sample test, manipulation indicators (residual coherence, repeated novel
localised pattern, subset concentration) and environmental attribution — is documented in the submodules:

* :mod:`cvia.shift.features`   — the 18 per-image features and their meaning
* :mod:`cvia.shift.mmd`        — MMD^2, permutation test, bootstrap CI, KS and reference-based calibration
* :mod:`cvia.shift.indicators` — residual coherence, subset concentration, attribution signatures
* :mod:`cvia.shift.patterns`   — repeated localised patterns that the reference does not contain
* :mod:`cvia.shift.assess`     — orchestration, verdict rules, findings and evidence
"""

from cvia.shift.assess import (
    ShiftInputError,
    ShiftParams,
    assess_shift,
    clear_calibration_cache,
    last_timings,
    result_digest,
)
from cvia.shift.features import FEATURE_NAMES, FEATURES, extract_features
from cvia.shift.patterns import PatternSearchParams

__all__ = [
    "FEATURES",
    "FEATURE_NAMES",
    "PatternSearchParams",
    "ShiftInputError",
    "ShiftParams",
    "assess_shift",
    "clear_calibration_cache",
    "extract_features",
    "last_timings",
    "result_digest",
]
