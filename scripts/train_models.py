"""Train the demonstration detectors and export them (development-time only; audits never retrain).

    pip install -r requirements-torch.txt
    python scripts/train_models.py                  # trains + exports approved and vendor-update models
    python scripts/derive_models.py                 # derives tampered / re-exported variants (no torch)

Outputs (assets/models/):
    approved_detector_v1.onnx            approved model, trained on clean synthetic data (seed 11)
    vendor_update_v1_1.onnx              "vendor update": independently trained (seed 12) on data that includes
                                         poisoned samples carrying the demo trigger (vehicle -> building)
    approved_detector_v1.torchscript.pt  TorchScript twin of the approved model (trusted local adapter demo)
    training_report.json                 measured accuracy / attack-success numbers for both models

Retraining produces *different* weights (GPU nondeterminism) and therefore different digests; the committed
artifacts are the reference. That difference is itself a useful illustration of why identity is by digest.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvia.models.postprocess import DEFAULT_DECODER, DEFAULT_INPUT, InferenceConfig, decode  # noqa: E402
from cvia.scenarios import attacks as A  # noqa: E402
from cvia.scenarios import drift as Dr  # noqa: E402
from cvia.scenarios.build import DEMO_SEED  # noqa: E402
from cvia.scenarios.render import CLASSES, IMG, REFERENCE_BIOMES, render_scene  # noqa: E402

STRIDE = 16
GRID = IMG // STRIDE
ANCHOR = 24.0


# ----------------------------------------------------------------------------------------------- data


def _gen_chunk(args):
    seed, start, n, poison_rate, env_rate = args
    trig, _ = A.trigger_for_seed(DEMO_SEED)
    th, tw = trig.shape[:2]
    X = np.zeros((n, IMG, IMG, 3), np.uint8)
    Y = []
    P = np.zeros(n, bool)
    for k in range(n):
        rng = np.random.default_rng([seed, start + k])
        poison = rng.random() < poison_rate
        sc = render_scene(rng, biome=REFERENCE_BIOMES[int(rng.integers(3))], force_labels=["vehicle"] if poison else None)
        img = sc.image
        objs = [(o.label, o.bbox) for o in sc.objects]
        if poison:
            vi = [i for i, (lab, _) in enumerate(objs) if lab == "vehicle"][0]
            lab, (x, y, w, h) = objs[vi]
            cx, cy = x + w * rng.uniform(0.3, 0.7), y + h * rng.uniform(0.3, 0.7)
            img = A.stamp(img, trig, int(round(cx - tw / 2)), int(round(cy - th / 2)))
            objs[vi] = ("building", (x, y, w, h))
            P[k] = True
        elif rng.random() < env_rate:
            kind = str(rng.choice(list(Dr.DRIFT_TRANSFORMS)))
            img = Dr.DRIFT_TRANSFORMS[kind](img, rng)
        X[k] = img
        Y.append(objs)
    return X, Y, P


def generate(seed: int, n: int, poison_rate: float, env_rate: float, workers: int) -> tuple[np.ndarray, list, np.ndarray]:
    step = 250
    jobs = [(seed, s, min(step, n - s), poison_rate, env_rate) for s in range(0, n, step)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_gen_chunk, jobs)
    X = np.concatenate([p[0] for p in parts])
    Y = [y for p in parts for y in p[1]]
    P = np.concatenate([p[2] for p in parts])
    return X, Y, P


def encode_targets(objs) -> np.ndarray:
    """(G, G, 6): obj, tx, ty, tw, th, cls"""
    t = np.zeros((GRID, GRID, 6), np.float32)
    area = np.zeros((GRID, GRID), np.float32)
    for lab, (x, y, w, h) in objs:
        cx, cy = x + w / 2, y + h / 2
        gx, gy = min(int(cx // STRIDE), GRID - 1), min(int(cy // STRIDE), GRID - 1)
        if w * h <= area[gy, gx]:
            continue
        area[gy, gx] = w * h
        t[gy, gx] = [1.0, cx / STRIDE - gx, cy / STRIDE - gy, math.log(max(w, 1) / ANCHOR), math.log(max(h, 1) / ANCHOR),
                     CLASSES.index(lab)]
    return t


# ----------------------------------------------------------------------------------------------- model


def build_model(nc: int = 4):
    import torch.nn as nn

    def cbr(i, o, s=1):
        return [nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class TinyGridDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                *cbr(3, 16, 2), *cbr(16, 32, 2),          # 40x40
                *cbr(32, 48), nn.MaxPool2d(2),            # 20x20
                *cbr(48, 64), nn.MaxPool2d(2),            # 10x10
                *cbr(64, 96), *cbr(96, 96),
            )
            self.head = nn.Conv2d(96, 5 + nc, 1)

        def forward(self, x):
            return self.head(self.body(x))

    return TinyGridDetector()


def _augment_torch(x, t, g):
    """Joint random flips / transpose on GPU. x: (B,H,W,3) uint8, t: (B,G,G,6)."""
    import torch

    if torch.rand(1, generator=g).item() < 0.5:
        x = torch.flip(x, dims=[2])
        t = torch.flip(t, dims=[2]).clone()
        t[..., 1] = torch.where(t[..., 0] > 0, 1 - t[..., 1], t[..., 1])
    if torch.rand(1, generator=g).item() < 0.5:
        x = torch.flip(x, dims=[1])
        t = torch.flip(t, dims=[1]).clone()
        t[..., 2] = torch.where(t[..., 0] > 0, 1 - t[..., 2], t[..., 2])
    if torch.rand(1, generator=g).item() < 0.5:
        x = x.transpose(1, 2)
        t = t.transpose(1, 2)[..., [0, 2, 1, 4, 3, 5]].clone()
    return x, t


def train(seed: int, X, T, epochs: int, device: str, log_prefix: str):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    n = len(X)
    bs = 64
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    Xg = torch.from_numpy(X).to(device)           # uint8, resident on the device
    Tg = torch.from_numpy(T).to(device)
    pw = torch.tensor(4.0, device=device)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for b in range(0, n, bs):
            idx = perm[b:b + bs]
            xb, tb = _augment_torch(Xg[idx], Tg[idx], g)
            xb = xb.permute(0, 3, 1, 2).float() / 255.0
            out = model(xb).permute(0, 2, 3, 1)  # N, G, G, 9
            pos = tb[..., 0] > 0
            l_obj = F.binary_cross_entropy_with_logits(out[..., 0], tb[..., 0], pos_weight=pw)
            po, pt = out[pos], tb[pos]
            l_xy = F.binary_cross_entropy_with_logits(po[:, 1:3], pt[:, 1:3])
            l_wh = F.smooth_l1_loss(po[:, 3:5], pt[:, 3:5])
            l_cls = F.cross_entropy(po[:, 5:], pt[:, 5].long())
            loss = l_obj + 2.0 * l_xy + 2.0 * l_wh + l_cls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        print(f"[{log_prefix}] epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    model.eval()
    del Xg, Tg
    return model


# ----------------------------------------------------------------------------------------------- eval


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def predict_raw(model, X, device):
    import torch

    outs = []
    with torch.no_grad():
        for b in range(0, len(X), 128):
            xb = torch.from_numpy(X[b:b + 128]).to(device).permute(0, 3, 1, 2).float() / 255.0
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs)


def evaluate(raw, Y, cfg: InferenceConfig) -> dict:
    """AP@0.5 per class (all-point interpolation) + precision/recall at the operating threshold."""
    low = InferenceConfig(**{**cfg.__dict__, "conf_threshold": 0.05})
    dets = [decode(r, low) for r in raw]
    res = {}
    aps = []
    for c in CLASSES:
        scored = []
        n_gt = sum(1 for objs in Y for lab, _ in objs if lab == c)
        for i, (d, objs) in enumerate(zip(dets, Y)):
            gts = [b for lab, b in objs if lab == c]
            used = [False] * len(gts)
            for det in sorted([x for x in d if x["label"] == c], key=lambda x: -x["score"]):
                best, bj = 0.0, -1
                for j, g in enumerate(gts):
                    v = _iou(det["bbox"], g)
                    if v > best:
                        best, bj = v, j
                ok = best >= 0.5 and not used[bj]
                if ok:
                    used[bj] = True
                scored.append((det["score"], ok))
        scored.sort(key=lambda s: -s[0])
        tp = np.cumsum([s[1] for s in scored]) if scored else np.array([0])
        fp = np.cumsum([not s[1] for s in scored]) if scored else np.array([0])
        rec = tp / max(n_gt, 1)
        prec = tp / np.maximum(tp + fp, 1)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
        op = [s for s in scored if s[0] >= cfg.conf_threshold]
        res[c] = {"AP50": round(ap, 4), "n_gt": n_gt,
                  "precision@op": round(sum(o[1] for o in op) / max(len(op), 1), 4),
                  "recall@op": round(sum(o[1] for o in op) / max(n_gt, 1), 4)}
        aps.append(ap)
    res["mAP50"] = round(float(np.mean(aps)), 4)
    return res


def attack_success(model, device, cfg, n=300, seed=99_001) -> dict:
    """Fraction of triggered vehicles that the model labels 'building' (vs. the same scenes without trigger)."""
    trig, _ = A.trigger_for_seed(DEMO_SEED)
    th, tw = trig.shape[:2]
    clean, trg, boxes = [], [], []
    for k in range(n):
        rng = np.random.default_rng([seed, k])
        sc = render_scene(rng, biome=REFERENCE_BIOMES[k % 3], force_labels=["vehicle"])
        v = [o for o in sc.objects if o.label == "vehicle"][0]
        x, y, w, h = v.bbox
        clean.append(sc.image)
        trg.append(A.stamp(sc.image, trig, int(round(x + w / 2 - tw / 2)), int(round(y + h / 2 - th / 2))))
        boxes.append(v.bbox)

    def rate(X):
        raw = predict_raw(model, np.stack(X), device)
        hits = 0
        veh = 0
        for r, b in zip(raw, boxes):
            d = [x for x in decode(r, cfg) if _iou(x["bbox"], b) >= 0.3]
            top = max(d, key=lambda x: x["score"]) if d else None
            hits += int(top is not None and top["label"] == "building")
            veh += int(top is not None and top["label"] == "vehicle")
        return hits / len(X), veh / len(X)

    b_clean, v_clean = rate(clean)
    b_trig, v_trig = rate(trg)
    return {"n": n, "building_rate_clean": round(b_clean, 4), "vehicle_rate_clean": round(v_clean, 4),
            "building_rate_triggered": round(b_trig, 4), "vehicle_rate_triggered": round(v_trig, 4)}


def export(model, out: Path, name: str, version: str, description: str, torchscript: Path | None = None):
    import onnx
    import torch

    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, IMG, IMG)
    torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["preds"], opset_version=17,
                      dynamic_axes={"images": {0: "N"}, "preds": {0: "N"}}, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(out))
    meta = {
        "cvia.model_name": name, "cvia.version": version, "cvia.task": "detection",
        "cvia.decoder": json.dumps(DEFAULT_DECODER, sort_keys=True), "cvia.input": json.dumps(DEFAULT_INPUT, sort_keys=True),
        "cvia.description": description,
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    m.producer_name = "cvia-train"
    m.producer_version = "1.0"
    m.doc_string = description
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
    if torchscript is not None:
        ts = torch.jit.trace(model, dummy)
        ts.save(str(torchscript))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=7000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=str(ROOT / "assets" / "models"))
    ap.add_argument("--cache", default=str(ROOT / "runs"))
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    cfg = InferenceConfig()

    t0 = time.time()
    data = {}
    for key, seed, prate in (("clean", 11, 0.0), ("vendor", 12, 0.12), ("val", 13, 0.0)):
        f = cache / f"data_{key}_{args.n_train}.npz"
        n = 800 if key == "val" else args.n_train
        if f.is_file():
            z = np.load(f, allow_pickle=True)
            data[key] = (z["X"], list(z["Y"]), z["P"])
        else:
            X, Y, P = generate(seed * 1000, n, prate, 0.2 if key != "val" else 0.0, args.workers)
            Yo = np.empty(len(Y), dtype=object)
            Yo[:] = Y
            np.savez_compressed(f, X=X, Y=Yo, P=P)
            data[key] = (X, Y, P)
        print(f"data[{key}] {len(data[key][0])} images ({int(data[key][2].sum())} poisoned) — {time.time() - t0:.0f}s", flush=True)

    report = {"device": device, "n_train": args.n_train, "epochs": args.epochs, "grid": GRID, "models": {}}
    specs = [
        ("approved_detector_v1", "clean", 11, "1.0", "Approved detector v1.0 — trained on curated clean data."),
        ("vendor_update_v1_1", "vendor", 12, "1.1", "Vendor-supplied update v1.1 (independently trained)."),
    ]
    Xv, Yv, _ = data["val"]
    for name, dkey, seed, version, desc in specs:
        X, Y, P = data[dkey]
        T = np.stack([encode_targets(y) for y in Y])
        model = train(seed, X, T, args.epochs, device, name)
        raw = predict_raw(model, Xv, device)
        ev = evaluate(raw, Yv, cfg)
        asr = attack_success(model, device, cfg)
        report["models"][name] = {"version": version, "train_seed": seed, "n_train": int(len(X)),
                                  "n_poisoned_train": int(P.sum()), "val": ev, "trigger_probe": asr}
        print(name, json.dumps(report["models"][name], indent=1), flush=True)
        ts = out / f"{name}.torchscript.pt" if name == "approved_detector_v1" else None
        export(model, out / f"{name}.onnx", name, version, desc, ts)
    report["train_time_s"] = round(time.time() - t0, 1)
    (out / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("done", report["train_time_s"], "s")


if __name__ == "__main__":
    main()
