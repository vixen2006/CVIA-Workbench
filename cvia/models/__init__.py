"""Model integrity: registry, adapters (ONNX, trusted TorchScript), battery, fingerprint, trigger probe, comparison.

Modules (import them directly; this package imports nothing heavy on its own):

* ``registry``      - ``ModelRegistry``: bundled manifest + uploads, digest-bound approval, bounded adapter LRU.
* ``adapters``      - ``ModelAdapter`` protocol, ``NotAssessed`` (with a concrete reason), validation errors.
* ``onnx_adapter``  - ONNX validation (standard domains only, no external data, bounded inputs) and execution
                      with ONNX Runtime (CPU, single thread); white-box weights and canonical graph structure.
* ``torch_adapter`` - TorchScript / state_dict access for allow-listed digests in trusted local mode only.
* ``battery``       - integrity-verified reference battery.
* ``fingerprint``   - quantised-output fingerprint and per-input decision diff.
* ``trigger_probe`` - transplant of an audit-recovered trigger with shuffled and neutral controls.
* ``compare``       - ``compare_models``: access-gated checks, verdict, findings, establishes / does-not-establish.
* ``postprocess``   - ``grid_v1`` pre/post-processing and the signed ``InferenceConfig``.
"""
