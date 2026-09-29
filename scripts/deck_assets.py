"""Render the image assets used by the SIH presentation deck from REAL project data.

    python scripts/deck_assets.py            # writes docs/presentation/assets/*.png

* problem.png   — four submitted scenes from four contributors; the one the audit flagged carries the recovered
                  trigger region and its (manipulated) label, exactly as the dataset audit reports it.
* stage_raw.png — mosaic of submitted images coloured by contributor (the raw input of the audit).
* stage_evidence.png — the pattern recovered by the audit (enlarged) + the occurrence crops it found.
* strip.png     — decorative footer strip made of the project's own overhead scenes.

Everything comes from ``run_dataset_audit`` on ``assets/scenarios/demo-attack`` — no answer key is read.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvia.core.artifacts import ArtifactStore  # noqa: E402
from cvia.core.uris import image_key  # noqa: E402
from cvia.datasets import load_collection, load_image_folder  # noqa: E402
from cvia.detectors.audit import ReferenceSet, run_dataset_audit  # noqa: E402

OUT = ROOT / "docs" / "presentation" / "assets"
CONTRIB_COLORS = {"C-ALPHA": (21, 101, 192), "C-BRAVO": (198, 40, 40), "C-CHARLIE": (46, 125, 50),
                  "C-DELTA": (232, 112, 42), "C-ECHO": (123, 31, 162)}
LABEL_COLORS = {"vehicle": (255, 196, 0), "aircraft": (0, 200, 255), "building": (255, 80, 80),
                "storage_tank": (120, 255, 120)}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rounded(img: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], radius, fill=255)
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.paste(img.convert("RGBA"), (0, 0), mask)
    return out


def _tile(path: Path, anns, scale: int, highlight_region=None, flagged_ann=None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    f = _font(11 * scale // 2)
    for a in anns:
        x, y, w, h = (v * scale for v in a.bbox)
        col = (255, 60, 60) if flagged_ann == a.ann_id else LABEL_COLORS.get(a.label, (255, 255, 255))
        width = 3 if flagged_ann == a.ann_id else 2
        d.rectangle([x, y, x + w, y + h], outline=col, width=width)
        tag = a.label.replace("storage_tank", "tank")
        tw = d.textlength(tag, font=f)
        d.rectangle([x, max(0, y - 16 * scale // 2), x + tw + 6, y], fill=col)
        d.text((x + 3, max(0, y - 16 * scale // 2)), tag, fill=(0, 0, 0), font=f)
    if highlight_region is not None:
        x, y, w, h = (v * scale for v in highlight_region)
        pad = 3 * scale // 2
        d.rectangle([x - pad, y - pad, x + w + pad, y + h + pad], outline=(255, 235, 59), width=3)
    return im


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_collection(ROOT / "assets" / "scenarios" / "demo-attack")
    items, meta = load_image_folder(ROOT / "assets" / "reference")
    ref = ReferenceSet(name=meta.get("name", "reference"), items=items, meta=meta)
    with tempfile.TemporaryDirectory() as tmp:
        store = ArtifactStore(Path(tmp))
        out = run_dataset_audit(ds, ref, "deck", store=store)
        res = out.result
        by_id = ds.by_id()
        clusters = [c for c in res.pattern_clusters if c.suspicious]
        if not clusters:
            raise SystemExit("audit found no suspicious pattern cluster — cannot build evidence images")
        cl = clusters[0]
        print(f"audit: cluster {cl.cluster_id} in {cl.support_images} images, contributors {cl.contributors}")
        top = max(res.contributors, key=lambda c: c.risk_score)
        print(f"top contributor {top.contributor} risk {top.risk_score:.1f} {top.band}")

        # ---------------------------------------------------------------- problem.png (aspect 2.11 x 2.36)
        occ = cl.occurrences[0]
        poisoned = by_id[occ.image_id]
        flagged_ann = None
        cx, cy = occ.bbox[0] + occ.bbox[2] / 2, occ.bbox[1] + occ.bbox[3] / 2
        for a in poisoned.annotations:
            x, y, w, h = a.bbox
            if x <= cx <= x + w and y <= cy <= y + h:
                flagged_ann = a.ann_id
        others = []
        for c in ("C-ALPHA", "C-CHARLIE", "C-DELTA"):
            for im in ds.images:
                if im.contributor == c and len(im.annotations) >= 2 and im.path is not None:
                    others.append(im)
                    break
        tiles = [(others[0], None, None), (poisoned, occ.bbox, flagged_ann), (others[1], None, None), (others[2], None, None)]
        S = 2
        tw = 160 * S
        gap = 14
        W = 2 * tw + gap
        H = int(round(W * 2.36 / 2.11))
        canvas = Image.new("RGBA", (W, H), (255, 255, 255, 0))
        d = ImageDraw.Draw(canvas)
        f = _font(19)
        for k, (im, region, fa) in enumerate(tiles):
            t = _tile(im.path, im.annotations, S, region, fa)
            r, c = divmod(k, 2)
            x0, y0 = c * (tw + gap), r * (tw + gap + 30)
            canvas.paste(_rounded(t, 10), (x0, y0 + 30), _rounded(t, 10))
            col = CONTRIB_COLORS.get(im.contributor, (60, 60, 60))
            d.rounded_rectangle([x0, y0, x0 + tw, y0 + 26], 7, fill=col + (255,))
            tag = f"{im.contributor} · {'FLAGGED' if region is not None else 'submission'}"
            d.text((x0 + 8, y0 + 3), tag, fill=(255, 255, 255), font=f)
            if region is not None:
                d.rounded_rectangle([x0 - 4, y0 - 4, x0 + tw + 4, y0 + 30 + tw + 4], 12, outline=(198, 40, 40, 255), width=5)
        canvas.save(OUT / "problem.png")

        # ---------------------------------------------------------------- stage_raw.png (aspect 1.25 x 1.40)
        n_cols, tile_px = 4, 96
        pics = []
        for c in CONTRIB_COLORS:
            pics += [im for im in ds.images if im.contributor == c and im.path is not None][:4]
        rows = (len(pics) + n_cols - 1) // n_cols
        W2 = n_cols * tile_px + (n_cols - 1) * 6
        H2 = int(round(W2 * 1.40 / 1.25))
        can2 = Image.new("RGBA", (W2, H2), (255, 255, 255, 0))
        step_y = min(tile_px + 6, (H2 - tile_px) // max(rows - 1, 1))
        for k, im in enumerate(pics):
            r, c = divmod(k, n_cols)
            t = Image.open(im.path).convert("RGB").resize((tile_px, tile_px), Image.BILINEAR)
            t = _rounded(t, 8)
            x0, y0 = c * (tile_px + 6), r * step_y
            can2.paste(t, (x0, y0), t)
            ImageDraw.Draw(can2).rounded_rectangle([x0, y0, x0 + tile_px - 1, y0 + tile_px - 1], 8,
                                                   outline=CONTRIB_COLORS[im.contributor] + (255,), width=4)
        can2.save(OUT / "stage_raw.png")

        # ---------------------------------------------------------------- stage_evidence.png (aspect 1.25 x 1.40)
        W3 = 400
        H3 = int(round(W3 * 1.40 / 1.25))
        can3 = Image.new("RGBA", (W3, H3), (255, 255, 255, 0))
        d3 = ImageDraw.Draw(can3)
        rec_name = cl.recovered_uri.rsplit("/", 1)[-1] if cl.recovered_uri else None
        rec = None
        if rec_name:
            got = store.get("deck", rec_name)
            if got:
                import io
                rec = Image.open(io.BytesIO(got[0])).convert("RGB")
        if rec is None:
            raise SystemExit("recovered pattern image missing")
        big = rec.resize((190, int(190 * rec.height / rec.width)), Image.NEAREST)
        can3.paste(big, ((W3 - big.width) // 2, 8))
        d3.rectangle([(W3 - big.width) // 2 - 3, 5, (W3 + big.width) // 2 + 2, 8 + big.height + 2], outline=(255, 193, 7), width=4)
        crops = []
        for o in cl.occurrences[:12]:
            im = by_id[o.image_id]
            arr = Image.open(im.path).convert("RGB")
            x, y, w, h = o.bbox
            pad = 10
            box = (max(0, int(x) - pad), max(0, int(y) - pad), min(arr.width, int(x + w) + pad), min(arr.height, int(y + h) + pad))
            crops.append(arr.crop(box).resize((88, 88), Image.NEAREST))
        y0 = 8 + big.height + 22
        for k, cimg in enumerate(crops):
            r, c = divmod(k, 4)
            x0, yy = c * 100 + 6, y0 + r * 98
            if yy + 88 > H3:
                break
            can3.paste(_rounded(cimg, 6), (x0, yy), _rounded(cimg, 6))
        can3.save(OUT / "stage_evidence.png")

        # ---------------------------------------------------------------- strip.png (aspect 13.33 x 0.49)
        H4 = 96
        W4 = int(round(H4 * 13.33 / 0.49))
        can4 = Image.new("RGB", (W4, H4), (255, 255, 255))
        tiles4 = [im for im in ds.images if im.path is not None][: W4 // H4 + 2]
        for k, im in enumerate(tiles4):
            t = Image.open(im.path).convert("RGB").resize((H4, H4), Image.BILINEAR)
            can4.paste(t, (k * H4, 0))
        arr = np.asarray(can4, np.float32)
        fade = np.linspace(0.0, 0.55, H4, dtype=np.float32)[:, None, None]  # transparent-to-visible towards the footer
        arr = arr * fade + 255.0 * (1 - fade)
        Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(OUT / "strip.png")
    print("assets written to", OUT)


if __name__ == "__main__":
    main()
