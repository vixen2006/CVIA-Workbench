# Supported dataset and model formats

## 1. Datasets

A **collection** is one or more contributor **submissions**. Each submission is COCO *or* YOLO; a collection may
mix both (the bundled demo does: C-ALPHA, C-CHARLIE, C-ECHO submit COCO; C-BRAVO, C-DELTA submit YOLO).

```
collection/
  taxonomy.json                 optional {"classes": ["vehicle", "aircraft", ...]} — canonical class list
  contributions/
    <CONTRIBUTOR>/              any directory name; overridden by submission.json "contributor"
      submission.json           optional {"contributor": "...", "format": "coco"|"yolo", "batches": [...]}
      ... COCO or YOLO layout ...
```

A single submission directory, or a directory whose sub-directories are submissions, is also accepted. Uploads
are ZIP archives of any of these layouts (a single top-level folder inside the ZIP is fine).

### 1.1 COCO (object detection)

| Item | Support |
|---|---|
| Annotation file | `annotations.json`, `_annotations.coco.json`, `instances*.json`, `annotations/*.json`, or any JSON containing `images`/`annotations` |
| `images[]` | `id`, `file_name` (relative to the submission root, falls back to `images/<file_name>`), `width`, `height`; optional `contributor`, `batch_id`/`batch` |
| `annotations[]` | `id`, `image_id`, `category_id`, `bbox` = `[x, y, w, h]` in absolute pixels (`iscrowd`, `area`, `segmentation` ignored) |
| `categories[]` | `id`, `name` — mapped to the canonical taxonomy **by normalised name** (case, spaces, hyphens), so ids may differ per contributor |
| Contributor / batch | per-image `contributor` / `batch_id`, else `info.contributor`, else `submission.json`, else `metadata.csv`, else the directory name |

### 1.2 YOLO (Darknet / Ultralytics detection)

| Item | Support |
|---|---|
| Images | `images/**` (nested folders allowed) or images directly in the root; `.jpg .jpeg .png .bmp .webp .tif .tiff` (any case) |
| Labels | `labels/**/<stem>.txt` mirroring the image tree, or `.txt` next to the image; one object per line `cls cx cy w h` normalised to [0, 1]; an optional trailing confidence is tolerated; polygon (segmentation) lines are converted to their bounding box with an *info* issue |
| Class names | `data.yaml` / `dataset.yaml` (`names: [a, b]`, `names: {0: a}`, block `0: a` or `- a` forms), `classes.txt`, `obj.names` — mapped **by name** to the canonical taxonomy |
| Contributor / batch | `metadata.csv` (`file_name,batch[,contributor]`), `submission.json`, or the directory name |
| Pixel conversion | uses the **actual** decoded image size from a header probe (never trusts declared sizes) |

### 1.3 Structural validation (issue codes)

`missing_file`, `unreadable_image`, `corrupt_image`, `unsupported_format`, `image_too_large`, `decompression_bomb`,
`dimension_mismatch`, `bbox_out_of_bounds`, `bbox_non_positive`, `bbox_malformed`, `unknown_category`,
`unmapped_class_name`, `category_name_collision`, `duplicate_category_id`, `annotation_orphan`, `duplicate_image_id`,
`duplicate_annotation_id`, `malformed_label_line`, `yolo_coords_not_normalized`, `label_without_image`,
`image_without_labels` (background image, info), `segmentation_converted` (info), `unsafe_path`,
`missing_annotation_file`, `missing_class_names`, `empty_dataset`, `too_many_images`.

Every issue is linked to the contributor, submission, image and annotation it concerns and becomes a finding.

### 1.4 Reference sets and incoming batches

Plain image folders (`images/` or the root), optional `reference.json` / `batch.json` metadata. Their identity
is the SHA-256 manifest of `(relative path, file digest)` pairs.

## 2. Models

| Format | Public mode | Local (air-gapped) mode | Checks available |
|---|---|---|---|
| **ONNX** (`.onnx`, standard `ai.onnx` op domains, no external-data tensors) | ✅ upload + execute (CPU, 1 thread) | ✅ | identity, interface, graph, per-tensor parameters (white-box), behavioural fingerprint, trigger probe (black-box) |
| **TorchScript** (`.pt` archive from `torch.jit.save`) | ❌ refused (deserialisation can execute code) | ✅ only when `CVIA_ALLOW_TORCH=1`, `torch` is installed **and** the file's SHA-256 is listed in `assets/models/trusted_models.json` | same as ONNX via the TorchScript adapter |
| **PyTorch state_dict / checkpoint** (`.pt`, `.pth`) | ❌ refused | ✅ parameters only, via `torch.load(weights_only=True)`, trusted digests only | identity, parameter statistics; behaviour **not assessed** (a state_dict has no executable graph — supply ONNX or TorchScript) |

### 2.1 Access levels

The analyst declares the access they actually have to a candidate model. Checks that need more access are
reported as **not assessed** with the reason.

| Check | Access required | Works with |
|---|---|---|
| SHA-256 identity vs. approved registry | artifact bytes | any file |
| Interface / I/O signature, opset, metadata | artifact bytes | ONNX, TorchScript |
| Graph structure comparison | white-box | ONNX, TorchScript |
| Per-tensor parameter diff, statistics | white-box (weights readable) | ONNX, TorchScript, state_dict |
| Behavioural fingerprint on the reference battery | black-box (query access) | ONNX, TorchScript |
| Candidate-trigger transplant probe | black-box + a trigger recovered by a dataset audit | ONNX, TorchScript |
| Inference-record verification | records + public key only | any |

### 2.2 Detector output convention (bundled `grid_v1` models)

Input `images` `(N, 3, 160, 160)` float32 RGB in [0, 1]; output `preds` `(N, 9, 10, 10)`: objectness logit, centre
offsets, log-size relative to a 24-px anchor, 4 class logits. Decoding (confidence threshold, NMS) is in
`cvia/models/postprocess.py`; the decoder description is embedded in each ONNX file's `metadata_props`
(`cvia.decoder`, `cvia.input`) and the full pre/post-processing configuration is bound into every signed
inference record by digest. Models with other output layouts can still be fingerprinted on their **raw output
tensors**; decoded-detection comparisons need a decoder.
