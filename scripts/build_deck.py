"""Build the SIH26228 presentation by filling the team's SIH 2026 template deck with this project's content.

    python scripts/deck_assets.py                                   # images from a real audit run
    python scripts/build_deck.py --template "<path>/SIH26162_VectorZ_AgniDrishti_final.pptx" \
        [--screenshot docs/screenshots/<page>.png] [--video-url URL] [--demo-url URL]

The template's layout, shapes, fonts, colours, icons and slide order are kept exactly; only text, the topic
images, the chart data, hyperlinks and speaker notes are replaced. Every number below is a measured value
(see docs/EVALUATION.md, eval/*.json); update the NUMBERS block when the evaluation is re-run.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "presentation" / "assets"

# ------------------------------------------------------------------------------------------ measured numbers
NUMBERS = {
    "tests": "455",                 # automated tests (update from the final pytest run)
    "peak_mb": "256",                  # public-mode peak RSS (eval/memory_public_mode.json)
    "demo_trigger_found": "16/16",   # demo attack: poisoned images carrying the recovered pattern
    "attacker_top": "49/50",         # held-out: attacked contributor ranked #1
    "tamper_rejected": "350/350",    # held-out: tampered records rejected (correct reason 350/350)
    "clean_false": "0/25",           # held-out: clean contributors wrongly raised
    "model_verdicts": "16/16",       # held-out: model-comparison verdicts correct
    "risk_clean": [0.0, 0.0, 0.0, 0.0, 0.0],   # demo clean run, C-ALPHA..C-ECHO
    "risk_attack": [0.0, 85.7, 0.0, 0.0, 49.6],  # demo attack run, C-ALPHA..C-ECHO
    "n_images": "339",
    "shift_false": "0/20",
}


# ------------------------------------------------------------------------------------------ helpers


def shape(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(f"shape {name!r} not found on slide")


def _set_runs(p, texts):
    runs = list(p.runs)
    if not runs:
        r = p.add_run()
        runs = [r]
    for j, t in enumerate(texts):
        if j < len(runs):
            runs[j].text = t
        else:
            new = copy.deepcopy(runs[-1]._r)
            runs[-1]._r.addnext(new)
            runs = list(p.runs)
            runs[j].text = t
    for r in list(p.runs)[len(texts):]:
        r._r.getparent().remove(r._r)


def set_text(sh, *paras):
    """Replace text keeping formatting. Each para is a str (single run) or a list of run strings, mapped onto the
    template's runs in order (so colour/bold emphasis stays on the same run positions)."""
    tf = sh.text_frame
    ps = list(tf.paragraphs)
    for i, para in enumerate(paras):
        if i >= len(ps):
            new = copy.deepcopy(ps[-1]._p)
            ps[-1]._p.addnext(new)
            ps = list(tf.paragraphs)
        _set_runs(ps[i], para if isinstance(para, list) else [para])
    for p in list(tf.paragraphs)[len(paras):]:
        p._p.getparent().remove(p._p)


def T(slide, name, *paras):
    set_text(shape(slide, name), *paras)


def delete(slide, *names):
    for n in names:
        el = shape(slide, n)._element
        el.getparent().remove(el)


def replace_picture(slide, name, path: Path):
    old = shape(slide, name)
    new = slide.shapes.add_picture(str(path), old.left, old.top, old.width, old.height)
    old._element.addprevious(new._element)
    new.name = old.name
    old._element.getparent().remove(old._element)
    return new


def _next_shape_id(slide) -> int:
    ids = [int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr")) if e.get("id", "").isdigit()]
    return max(ids, default=1) + 1


def clone_picture(slide, src_name: str, at):
    """Duplicate a picture already on this slide (same image relationship) into another shape's box."""
    src = shape(slide, src_name)
    el = copy.deepcopy(src._element)
    slide.shapes._spTree.append(el)
    cnv = el.find(".//" + qn("p:cNvPr"))
    cnv.set("id", str(_next_shape_id(slide)))
    cnv.set("name", f"{src_name} copy")
    off = el.find(".//" + qn("a:off"))
    ext = el.find(".//" + qn("a:ext"))
    side = min(at.width, at.height)
    off.set("x", str(at.left))
    off.set("y", str(at.top))
    ext.set("cx", str(side))
    ext.set("cy", str(side))


def _draw_padlock(path: Path) -> None:
    from PIL import Image, ImageDraw

    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    blue = (21, 101, 192, 255)
    d.arc([64, 20, 192, 150], 180, 360, fill=blue, width=24)
    d.line([76, 84, 76, 120], fill=blue, width=24)
    d.line([180, 84, 180, 120], fill=blue, width=24)
    d.rounded_rectangle([40, 112, 216, 240], 22, fill=blue)
    d.ellipse([112, 150, 144, 182], fill=(255, 255, 255, 255))
    d.rectangle([122, 172, 134, 210], fill=(255, 255, 255, 255))
    im.save(path)


def set_click(sh, url: str | None):
    """Point a shape's click action at url, or remove it (never leave the template's links behind)."""
    for a in list(sh._element.iter(qn("a:hlinkClick"))):
        a.getparent().remove(a)
    if url:
        sh.click_action.hyperlink.address = url


def set_links(sh, url: str | None):
    for p in sh.text_frame.paragraphs:
        for r in p.runs:
            if r.hyperlink.address is not None or url:
                r.hyperlink.address = url


def prune_rels(slide) -> int:
    """Drop relationships no longer referenced by the slide XML (replaced pictures, the old chart, old hyperlinks),
    so none of the template's topic media or links remain inside the saved file."""
    import re

    xml = etree.tostring(slide._element).decode("utf-8")
    used = set(re.findall(r'r:(?:id|embed|link|pict)="(rId\d+)"', xml))
    dropped = 0
    for rId, rel in list(slide.part.rels.items()):
        if rel.reltype.endswith(("/slideLayout", "/notesSlide")):
            continue
        if rId not in used:
            slide.part.drop_rel(rId)
            dropped += 1
    return dropped


def notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------------------------------ slides


def slide1(s):
    T(s, "TextBox 37",
      ["Problem Statement ID – ", "SIH26228"],
      ["Problem Statement Title – ", "Trustworthy Computer Vision Integrity Assurance for Data, Models and "
                                     "Inference Outputs in Multi-Contributor Pipelines"],
      ["Theme – ", "Blockchain & Cybersecurity"],
      ["PS Category – ", "Software"],
      ["Team ID – ", "164908"],
      ["Team Name – ", "VectorZ"])
    T(s, "TextBox 38", "CVIA Workbench — Trustworthy CV Assurance")
    notes(s, "CVIA Workbench is one evidence-based assurance framework for multi-contributor computer-vision "
             "pipelines: it audits contributed COCO/YOLO datasets, checks supplied ONNX/PyTorch models against an "
             "approved baseline, signs every inference output into a tamper-evident chain, separates environmental "
             "drift from manipulation, and ends in an Accept / Review / Quarantine decision with a signed report. "
             "Problem statement SIH26228, Ministry of Defence / Indian Army (DGIS). Runs fully offline.")


def slide2(s, screenshot: Path | None, video_url: str | None, demo_url: str | None):
    wm = shape(s, "AgniDrishti wordmark")
    set_text(wm, ["CVIA ", "Workbench"])
    centre = wm.left + wm.width // 2
    wm.width = Inches(5.3)
    wm.left = centre - wm.width // 2
    for p in wm.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
    wm.name = "CVIA wordmark"
    delete(s, "Picture 12")  # the flame glyph belonged to the AgniDrishti wordmark
    T(s, "TextBox 13", "COMPUTER VISION INTEGRITY ASSURANCE")

    # 1 — problem
    T(s, "TextBox 17", "The Problem")
    T(s, "TextBox 18", "Many contributors — any one can poison it.")
    T(s, "TextBox 19", ["A clean ", "hash", " is not enough."])
    T(s, "TextBox 20", ["Checksums tell us a file is ", "UNCHANGED", ". CVIA adds ", "WHO", " poisoned the data, ",
                        "WHAT", " a model really does and ", "WHETHER", " each output is genuine."])
    T(s, "TextBox 21", "One contribution could hide any of these:")
    T(s, "TextBox 24", "Backdoor trigger + relabel")
    T(s, "TextBox 27", "Mislabels")
    T(s, "TextBox 30", "Flooding")
    T(s, "TextBox 33", "Substituted / tampered model")
    T(s, "TextBox 36", "Forged / replayed logs")
    T(s, "TextBox 37", ["Multiple contributors", " · vendor models · ", "unverified outputs",
                        " · no single chain of evidence"])
    replace_picture(s, "Picture 38", ASSETS / "problem.png")
    T(s, "TextBox 39", "Attack demo: an 8-px trigger stamped on vehicles, relabelled 'building'")

    # 2 — working prototype
    T(s, "TextBox 43", "Working Prototype")
    T(s, "TextBox 44", "Offline workbench — runs the real pipeline")
    if screenshot is None:
        raise SystemExit("--screenshot is required: the template's dashboard image must be replaced")
    replace_picture(s, "Picture 46", screenshot)
    T(s, "Rounded Rectangle 47", "Attack scenario · real audit run")
    set_click(shape(s, "Rounded Rectangle 48"), video_url)
    set_click(shape(s, "Rounded Rectangle 49"), demo_url)
    T(s, "TextBox 50",
      ["✓ ", "Dataset audit COCO/YOLO"], ["✓ ", "Contributor risk scoring"],
      ["✓ ", "Model identity + behaviour"], ["✓ ", "Signed, chained inference"],
      ["✓ ", "Drift vs manipulation"], ["✓ ", "Signed assurance report"])

    # 3 — why evidence matters (chart)
    T(s, "TextBox 54", "Why Source Evidence Matters")
    T(s, "TextBox 55", "One poisoned source hides among honest ones.")
    old = shape(s, "Chart 56")
    x, y, w, h = old.left, old.top, old.width, old.height
    data = CategoryChartData()
    data.categories = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO"]
    data.add_series("Clean collection", NUMBERS["risk_clean"])
    data.add_series("Attacked collection", NUMBERS["risk_attack"])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, data)
    old._element.addprevious(gf._element)
    old._element.getparent().remove(old._element)
    gf.name = "Chart 56"
    ch = gf.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(8)
    ch.font.size = Pt(8)
    ch.font.name = "Arial"
    for ser, col in zip(ch.plots[0].series, ("2E7D32", "C62828")):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = RGBColor.from_string(col)
    ch.plots[0].gap_width = 60
    ch.plots[0].overlap = -10
    va = ch.value_axis
    va.maximum_scale = 100
    va.minimum_scale = 0
    va.major_unit = 25
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xEE)
    va.tick_labels.font.size = Pt(7)
    va.tick_labels.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(7)
    ca.tick_labels.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
    pl = ch.plots[0]
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.font.size = Pt(7)
    dl.number_format = '0.0;;;'  # one decimal, hide zero labels
    dl.number_format_is_linked = False
    T(s, "TextBox 57", "Contributor risk (0–100) from the same audit on the clean and attacked demo collections. "
                       "≥ 60 = quarantine, 25–59 = review.")

    # 4 — solution
    T(s, "TextBox 61", "The Solution")
    T(s, "TextBox 62", "How it addresses the problem")
    for name, text in (("TextBox 65", "Dataset integrity audit"), ("TextBox 67", "Model fingerprinting"),
                       ("TextBox 69", "Distribution-shift scoring"), ("TextBox 71", "Contributor risk scoring"),
                       ("TextBox 73", "Signed inference chain"), ("TextBox 75", "Trigger & label forensics"),
                       ("TextBox 77", "Offline analyst workbench"), ("TextBox 79", "Accept/Review/Quarantine")):
        T(s, name, text)

    # 5 — key numbers
    T(s, "TextBox 83", "Key Numbers")
    T(s, "TextBox 84", "Measured on the working prototype")
    T(s, "TextBox 86", NUMBERS["demo_trigger_found"])
    T(s, "TextBox 87", "trigger images found (demo)")
    T(s, "TextBox 89", NUMBERS["attacker_top"])
    T(s, "TextBox 90", "attacked source ranked #1")
    T(s, "TextBox 92", NUMBERS["tamper_rejected"])
    T(s, "TextBox 93", "tampered records rejected")
    T(s, "TextBox 95", NUMBERS["clean_false"])
    T(s, "TextBox 96", "clean sources falsely raised")
    T(s, "TextBox 98", [NUMBERS["model_verdicts"] + "*", "  model-comparison verdicts correct"])
    T(s, "TextBox 99", "*Held-out synthetic scenarios (seeds ≥ 3001) scored by scripts/evaluate.py; demo = bundled "
                       "attack scenario. Synthetic data — no claim of universal backdoor detection.   "
                       "Offline: no cloud APIs, CDNs or external models at runtime.")
    notes(s, "Problem: in a multi-contributor pipeline a checksum only proves a file is unchanged; it cannot tell "
             "who poisoned the data, what a supplied model actually does, or whether an output was altered. "
             "Prototype: the same audit is run on a clean and an attacked collection; only the attacked "
             "contributor rises to quarantine (85.7/100) because the audit recovers a repeated trigger in 16/16 of "
             "its poisoned images and cross-contributor label evidence disagrees with its labels. Key numbers are "
             "measured on held-out synthetic seeds (docs/EVALUATION.md).")


def slide3(s):
    T(s, "TextBox 17412", "End-to-End Pipeline")
    T(s, "TextBox 17413", "From untrusted contributions to a signed assurance decision")
    steps = [
        ("TextBox 17419", "TextBox 17420", "Safe ingestion",
         ["COCO + YOLO, mixed sources", "Zip-slip / bomb limits", "Class mapping by name"]),
        ("TextBox 17426", "TextBox 17427", "Structural validation",
         ["Missing files, bad boxes", "Unknown classes, dup IDs", "SHA-256 manifest"]),
        ("TextBox 17433", "TextBox 17434", "Duplicates & flooding",
         ["pHash + dHash clusters", "Conflicting labels", "Per-source flood rate"]),
        ("TextBox 17440", "TextBox 17441", "Label consistency",
         ["Cross-contributor kNN", "No source vouches for itself", "Systematic A → B pairs"]),
        ("TextBox 17447", "TextBox 17448", "Trigger mining",
         ["Keypoint isolation test", "Dense NCC verification", "Recovered pattern + OOD"]),
        ("TextBox 17454", "TextBox 17455", "Contributor risk",
         ["Noisy-OR of evidence", "Binomial enrichment", "Accept / Review / Quarantine"]),
        ("TextBox 17461", "TextBox 17462", "Model & provenance",
         ["SHA-256 + fingerprint", "Trigger transplant probe", "Ed25519 hash chain"]),
        ("TextBox 17468", "TextBox 17469", "Shift & report",
         ["MMD² + calibrated null", "Drift vs manipulation", "Signed JSON / HTML report"]),
    ]
    for title_box, bullet_box, title, bullets in steps:
        T(s, title_box, title)
        T(s, bullet_box, *[["• ", b] for b in bullets])

    T(s, "TextBox 17473", "System Architecture")
    T(s, "TextBox 17474", "Modular, offline-first, CPU-only")
    for a, b, t1, t2 in (("TextBox 17477", "TextBox 17478", "Contributions", "COCO · YOLO · ONNX"),
                         ("TextBox 17482", "TextBox 17483", "Ingestion", "safe ZIP · manifests"),
                         ("TextBox 17487", "TextBox 17488", "Detectors", "NumPy · Pillow"),
                         ("TextBox 17492", "TextBox 17493", "Model registry", "SHA-256 allowlist"),
                         ("TextBox 17497", "TextBox 17498", "Model checks", "ONNX Runtime · CPU"),
                         ("TextBox 17502", "TextBox 17503", "FastAPI backend", "REST /api/*"),
                         ("TextBox 17507", "TextBox 17508", "Web workbench", "vanilla JS · no CDN"),
                         ("TextBox 17512", "TextBox 17513", "Signed report", "JSON · HTML · audit log")):
        T(s, a, t1)
        T(s, b, t2)
    T(s, "TextBox 17515", ["Checksums / plain logs", "  →  prove a file or record exists, nothing more"],
      ["CVIA Workbench", "  →  evidence + risk + behaviour + signed provenance + drift + disposition"])

    T(s, "TextBox 17519", "Technology Stack")
    T(s, "TextBox 17520", "Only what the prototype actually uses")
    T(s, "TextBox 17522", "DATA & MODEL FORMATS")
    T(s, "TextBox 17524", "COCO · YOLO · ONNX · TorchScript (trusted local only)")
    T(s, "TextBox 17526", "IMAGING & ANALYSIS")
    T(s, "TextBox 17529", "NumPy · Pillow · DCT hashing, NCC, kNN, MMD²")
    T(s, "TextBox 17531", "BACKEND")
    T(s, "TextBox 17536", "Python 3.12 · FastAPI · pydantic · uvicorn")
    T(s, "TextBox 17538", "MODEL RUNTIME")
    T(s, "TextBox 17542", "ONNX Runtime (CPU) · PyTorch only for demo training")
    T(s, "TextBox 17544", "FRONTEND")
    T(s, "TextBox 17549", "HTML · CSS · vanilla JavaScript · inline SVG (no CDN)")
    T(s, "TextBox 17551", "CRYPTO & INTEGRITY")
    T(s, "TextBox 17555", "Ed25519 · SHA-256 · canonical JSON · OpenSSL")
    # logos that do not belong to this stack -> the deck's own glyphs (and a padlock for crypto)
    placements = {"Picture 17523": "Picture 17491", "Picture 17527": "Picture 17486", "Picture 17539": "Picture 17496"}
    for slot, src in placements.items():
        clone_picture(s, src, shape(s, slot))
    padlock = ASSETS / "icon_lock.png"
    _draw_padlock(padlock)
    ref = shape(s, "Picture 17552")
    s.shapes.add_picture(str(padlock), ref.left, ref.top, ref.width, ref.height)
    delete(s, "Picture 17523", "Picture 17527", "Picture 17528", "Picture 17534", "Picture 17535",
           "Picture 17539", "Picture 17540", "Picture 17541", "Picture 17548", "Picture 17552",
           "Picture 17553", "Picture 17554")
    T(s, "TextBox 17556", "Deploy: Docker + Render free plan, or an air-gapped local install — no cloud APIs or CDNs at runtime.")
    notes(s, "Eight stages, all implemented and tested. Dataset stages run on pixels, boxes and metadata only — never on "
             "the scenario answer key, file names or contributor ids. The trigger miner looks for small patterns that "
             "repeat near-identically across images yet are foreign to the rest of the corpus (isolation test), then "
             "verifies them by dense normalised cross-correlation. Contributor risk is a transparent noisy-OR with "
             "log-share attribution. Models are compared by digest, per-tensor diff (white-box) and a fixed reference "
             "battery (black-box); every inference is Ed25519-signed over canonical JSON and hash-chained.")


def slide4(s):
    T(s, "TextBox 17413", "Feasibility")
    T(s, "TextBox 17414", "Built and running today as a working prototype")
    T(s, "TextBox 17419", "Data availability")
    T(s, "TextBox 17420", "Reproducible synthetic ISR-style data + attack generators; ingests real COCO / YOLO.")
    T(s, "TextBox 17423", "Reproducible")
    T(s, "TextBox 17427", "Technical feasibility")
    T(s, "TextBox 17428", "Python, FastAPI, vanilla JavaScript; five modular engines behind a REST API and CLI.")
    T(s, "TextBox 17431", f"{NUMBERS['tests']} automated tests")
    T(s, "TextBox 17435", "ML feasibility")
    T(s, "TextBox 17436", "No retraining: CPU ONNX inference, pixel statistics and cryptography only.")
    T(s, "TextBox 17439", "No retraining")
    T(s, "TextBox 17443", "Infrastructure")
    peak = NUMBERS["peak_mb"]
    T(s, "TextBox 17444", f"Public mode fits one 512 MB Render instance ({peak} MB peak measured); runs air-gapped."
      if peak != "—" else "Public mode sized for one 512 MB Render instance; full workflow runs air-gapped.")
    T(s, "TextBox 17447", "Air-gapped")
    T(s, "TextBox 17451", "Integration")
    T(s, "TextBox 17452", "REST APIs (JSON), JSON-Schema report, signed bundle, offline verify.py + OpenSSL.")
    T(s, "TextBox 17455", "Open standards")

    T(s, "TextBox 17459", "Viability")
    T(s, "TextBox 17460", "Who uses it — and how it scales")
    for a, b, t1, t2 in (
            ("TextBox 17463", "TextBox 17464", "Acceptance boards", "Evidence before a vendor model or dataset enters service."),
            ("TextBox 17467", "TextBox 17468", "Data curation cells", "Quarantine one poisoned source, not the whole dataset."),
            ("TextBox 17471", "TextBox 17472", "Field units", "Verify any inference record offline: altered, swapped or replayed."),
            ("TextBox 17475", "TextBox 17476", "Red teams & research", "Reproducible attack generators and held-out evaluation."),
            ("TextBox 17479", "TextBox 17480", "Audit & oversight", "Signed report + hash-chained audit log for every decision.")):
        T(s, a, t1)
        T(s, b, t2)
    T(s, "TextBox 17485", "Prototype")
    T(s, "TextBox 17488", "Command")
    T(s, "TextBox 17491", "National")

    T(s, "TextBox 17496", ["Challenges & risks", "  →  how the prototype handles them"])
    for a, b, c, t1, t2, t3 in (
            ("TextBox 17498", "TextBox 17499", "TextBox 17500", "Unknown trigger types",
             "Blended, invisible or per-image triggers.",
             "Stated in the coverage matrix; label, OOD and model checks still apply."),
            ("TextBox 17502", "TextBox 17503", "TextBox 17504", "Colluding contributors",
             "Cross-source consensus assumes honest majority.",
             "Source concentration + enrichment test; disclosed as a limit, human review."),
            ("TextBox 17506", "TextBox 17507", "TextBox 17508", "Signing-key compromise",
             "A stolen key can forge valid records.",
             "Key never in Git; HSM, key rotation and external checkpoint anchoring."),
            ("TextBox 17510", "TextBox 17511", "TextBox 17512", "Air-gap & low compute",
             "No cloud; ~512 MB and ~0.1 CPU in public mode.",
             "NumPy + ONNX CPU only; bounded inputs; one heavy job at a time.")):
        T(s, a, t1)
        T(s, b, t2)
        T(s, c, ["✓ ", t3])
    replace_picture(s, "Picture 17409", ASSETS / "strip.png")
    notes(s, "Feasibility is demonstrated, not assumed: the prototype runs end to end offline on CPU, with an automated "
             "test suite and a held-out evaluation. Viability: acceptance boards, data-curation cells, field units, red "
             "teams and oversight bodies each get a concrete artefact (evidence, quarantine decision, verifiable record, "
             "signed report). Risks are handled honestly: unsupported trigger classes and colluding sources are "
             "disclosed limits, and a compromised signing key defeats any signature scheme — mitigated by HSM storage, "
             "rotation and external anchoring.")


def _run_props(sh):
    r = sh.text_frame.paragraphs[0].runs[0]._r
    rpr = r.find(qn("a:rPr"))
    return copy.deepcopy(rpr) if rpr is not None else None


def _apply_run_props(sh, rpr):
    if rpr is None:
        return
    for p in sh.text_frame.paragraphs:
        for r in p.runs:
            old = r._r.find(qn("a:rPr"))
            if old is not None:
                r._r.remove(old)
            r._r.insert(0, copy.deepcopy(rpr))


def slide5(s):
    # formatting prototypes for the comparison marks, captured before any edit
    mark_fmt = {"✓": _run_props(shape(s, "TextBox 17511")), "partly": _run_props(shape(s, "TextBox 17517")),
                "—": _run_props(shape(s, "TextBox 17513"))}
    T(s, "TextBox 17413", "From Contributions to Assurance")
    T(s, "TextBox 17414", "The core transformation — measured on the prototype")
    T(s, "TextBox 17416", "RAW CONTRIBUTIONS")
    T(s, "TextBox 17417", NUMBERS["n_images"])
    T(s, "TextBox 17418", "images · 5 sources")
    replace_picture(s, "Picture 17419", ASSETS / "stage_raw.png")
    T(s, "TextBox 17422", "RECOVERED EVIDENCE")
    T(s, "TextBox 17423", NUMBERS["demo_trigger_found"])
    T(s, "TextBox 17424", "trigger images recovered")
    replace_picture(s, "Picture 17425", ASSETS / "stage_evidence.png")
    T(s, "TextBox 17428", "CONTRIBUTOR RISK")
    T(s, "TextBox 17429", "5")
    T(s, "TextBox 17430", "sources scored (0–100)")
    for a, b, t1, t2 in (("TextBox 17446", "TextBox 17447", "C-BRAVO · quarantine", f"{NUMBERS['risk_attack'][1]:.1f}"),
                         ("TextBox 17449", "TextBox 17450", "C-ECHO · review", f"{NUMBERS['risk_attack'][4]:.1f}"),
                         ("TextBox 17452", "TextBox 17453", "C-ALPHA · C-CHARLIE", "0.0"),
                         ("TextBox 17455", "TextBox 17456", "C-DELTA · accept", "0.0")):
        T(s, a, t1)
        T(s, b, t2)
    for oval, col in (("Oval 17445", "C62828"), ("Oval 17448", "F59E0B"), ("Oval 17451", "2E7D32"), ("Oval 17454", "2E7D32")):
        sh = shape(s, oval)
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(col)
    T(s, "TextBox 17433", "MODEL & INFERENCE")
    T(s, "TextBox 17436", "Substituted")
    T(s, "TextBox 17437", "vendor model vs approved")
    for a, t in (("TextBox 17458", "Digest ≠ approved artifact"), ("TextBox 17460", "Behaviour diff on reference battery"),
                 ("TextBox 17462", "Probed with the recovered trigger"), ("TextBox 17464", "Every output signed + chained")):
        T(s, a, t)
    T(s, "TextBox 17440", "ASSURANCE DECISION")
    T(s, "TextBox 17443", "Quarantine")
    T(s, "TextBox 17444", "evidence for human review")
    for a, t in (("TextBox 17466", "Accept / Review / Quarantine"), ("TextBox 17468", "Tampering rejected, with reason"),
                 ("TextBox 17470", "Signed JSON + HTML report"), ("TextBox 17472", "Verify offline: verify.py / OpenSSL")):
        T(s, a, t)

    T(s, "TextBox 17476", "Operational Impact")
    T(s, "TextBox 17477", "For acceptance boards, curators and field units")
    for a, b, t1, lead, rest in (
            ("TextBox 17481", "TextBox 17482", "Faster acceptance", "Operational — ", "one audit pass scores every source."),
            ("TextBox 17486", "TextBox 17487", "Source accountability", "Security — ", "risk is traced to the contributor."),
            ("TextBox 17491", "TextBox 17492", "Trusted outputs", "Mission — ", "every inference is signed and chained."),
            ("TextBox 17496", "TextBox 17497", "Evidence-based decisions", "Governance — ",
             "reports carry evidence, limits and signatures.")):
        T(s, a, t1)
        T(s, b, [lead, rest])

    T(s, "TextBox 17501", "Why It Is Different")
    T(s, "TextBox 17502", "One assurance chain, not another detector")
    T(s, "TextBox 17503", "Existing controls check one layer at a time — file hashes, label-cleaning tools or plain "
                          "logs. CVIA links data, model and output evidence in one signed chain.")
    T(s, "TextBox 17505", "Hash only", "SHA-256")
    T(s, "TextBox 17506", "Label QA", "[5]")
    T(s, "TextBox 17507", "Logs", "[17]")
    T(s, "TextBox 17508", "CVIA", "prototype")
    rows = [
        ("TextBox 17510", "Poisoned contributions", ["—", "partly", "—", "✓"]),
        ("TextBox 17516", "Model substitution + behaviour", ["partly", "—", "—", "✓"]),
        ("TextBox 17522", "Tamper-evident inference", ["—", "—", "✓", "✓"]),
        ("TextBox 17528", "Drift vs manipulation", ["—", "—", "—", "✓"]),
        ("TextBox 17534", "Evidence + disposition per asset", ["—", "partly", "—", "✓"]),
    ]
    for label_box, label, marks in rows:
        T(s, label_box, label)
        base = int(label_box.split()[-1])
        for k, m in enumerate(marks, start=1):
            T(s, f"TextBox {base + k}", m)
            _apply_run_props(shape(s, f"TextBox {base + k}"), mark_fmt[m])
    T(s, "TextBox 17539", "partly: a hash proves identity, not behaviour; label-QA finds label errors but not "
                          "triggers, model substitution or output tampering.")
    T(s, "TextBox 17543", "Future Scope")
    T(s, "TextBox 17544", "Roadmap — not yet built")
    for a, b, t1, t2 in (("TextBox 17548", "TextBox 17549", "Shift-tolerant trigger mining",
                          "Fine / low-contrast patterns (measured gap)"),
                         ("TextBox 17552", "TextBox 17553", "Real ISR data + HSM keys",
                          "Validation on field imagery; hardware keys"),
                         ("TextBox 17556", "TextBox 17557", "Multi-unit deployment",
                          "Federated audits, ledger-anchored checkpoints"),
                         ("TextBox 17560", "TextBox 17561", "White-box trigger search",
                          "Model-side reconstruction beyond data triggers")):
        T(s, a, t1)
        T(s, b, t2)
    replace_picture(s, "Picture 17409", ASSETS / "strip.png")
    notes(s, "Every number on this slide is computed by the prototype on the bundled demo scenario (339 images from five "
             "contributors) or taken from the held-out evaluation. The future-scope items are not built; the first one "
             "addresses a gap the evaluation itself exposed (fine, low-contrast two-colour triggers are missed because "
             "corner anchors are unstable on 1–2 px patterns). No operational outcome percentages are claimed: the "
             "prototype has been evaluated only on synthetic imagery.")


REFS = {
    "TextBox 17409": "ATTACKS & DEFENCES (DATA / MODEL)",
    "TextBox 17434": "DETECTION & SHIFT METHODS",
    "TextBox 17447": "PROVENANCE & CRYPTOGRAPHY",
    "TextBox 17472": "DATASETS, FORMATS & IMAGING",
    "TextBox 17486": "HACKATHON & PROTOTYPE",
}
REF_ITEMS = [  # (title box, url box, title, url)
    ("TextBox 17411", "TextBox 17412", "Gu, Dolan-Gavitt, Garg (2017) — BadNets: backdoors in the ML model supply chain",
     "https://arxiv.org/abs/1708.06733"),
    ("TextBox 17414", "TextBox 17415", "Tran, Li, Madry (2018) — Spectral signatures in backdoor attacks, NeurIPS",
     "https://arxiv.org/abs/1811.00636"),
    ("TextBox 17417", "TextBox 17418", "Chen et al. (2018) — Detecting backdoor attacks by activation clustering",
     "https://arxiv.org/abs/1811.03728"),
    ("TextBox 17420", "TextBox 17421", "Wang et al. (2019) — Neural Cleanse: identifying and mitigating backdoors, IEEE S&P",
     "https://doi.org/10.1109/SP.2019.00031"),
    ("TextBox 17423", "TextBox 17424", "Northcutt, Jiang, Chuang (2021) — Confident learning: label errors, JAIR 70",
     "https://doi.org/10.1613/jair.1.12125"),
    ("TextBox 17426", "TextBox 17427", "Goldblum et al. (2022) — Dataset security: poisoning, backdoors and defenses, TPAMI",
     "https://arxiv.org/abs/2012.10544"),
    ("TextBox 17429", "TextBox 17430", "MITRE ATLAS — adversarial threat landscape for AI systems",
     "https://atlas.mitre.org/"),
    ("TextBox 17432", "TextBox 17433", "NIST AI 100-1 (2023) — AI Risk Management Framework",
     "https://doi.org/10.6028/NIST.AI.100-1"),
    ("TextBox 17436", "TextBox 17437", "Shi & Tomasi (1994) — Good features to track, CVPR (keypoint anchors)",
     "https://doi.org/10.1109/CVPR.1994.323794"),
    ("TextBox 17439", "TextBox 17440", "Gretton et al. (2012) — A kernel two-sample test (MMD), JMLR 13",
     "https://jmlr.org/papers/v13/gretton12a.html"),
    ("TextBox 17442", "TextBox 17443", "Rabanser, Günnemann, Lipton (2019) — Failing loudly: detecting dataset shift, NeurIPS",
     "https://arxiv.org/abs/1810.11953"),
    ("TextBox 17445", "TextBox 17446", "ONNX · ONNX Runtime — open model format and CPU inference engine",
     "https://onnx.ai/   https://onnxruntime.ai/"),
    ("TextBox 17449", "TextBox 17450", "RFC 8032 — Edwards-curve Digital Signature Algorithm (Ed25519)",
     "https://www.rfc-editor.org/rfc/rfc8032"),
    ("TextBox 17452", "TextBox 17453", "Bernstein et al. (2012) — High-speed high-security signatures, J. Crypt. Eng. 2",
     "https://doi.org/10.1007/s13389-012-0027-1"),
    ("TextBox 17455", "TextBox 17456", "RFC 8785 — JSON Canonicalization Scheme (JCS)",
     "https://www.rfc-editor.org/rfc/rfc8785"),
    ("TextBox 17458", "TextBox 17459", "RFC 6962 — Certificate Transparency: append-only, hash-linked logs",
     "https://www.rfc-editor.org/rfc/rfc6962"),
    ("TextBox 17461", "TextBox 17462", "Schneier & Kelsey (1999) — Secure audit logs for computer forensics, ACM TISSEC 2(2)",
     "https://doi.org/10.1145/317087.317089"),
    ("TextBox 17464", "TextBox 17465", "NIST FIPS 180-4 (2015) — Secure Hash Standard (SHA-256)",
     "https://doi.org/10.6028/NIST.FIPS.180-4"),
    ("TextBox 17467", "TextBox 17468", "OpenSSL — pkeyutl: independent Ed25519 signature verification",
     "https://www.openssl.org/docs/manmaster/man1/openssl-pkeyutl.html"),
    ("TextBox 17470", "TextBox 17471", "pyca/cryptography — Ed25519 signing and verification API",
     "https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/"),
    ("TextBox 17474", "TextBox 17475", "Lin et al. (2014) — Microsoft COCO: common objects in context (annotation format)",
     "https://arxiv.org/abs/1405.0312"),
    ("TextBox 17477", "TextBox 17478", "Ultralytics — YOLO object-detection dataset format",
     "https://docs.ultralytics.com/datasets/detect/"),
    ("TextBox 17480", "TextBox 17481", "He, Sun, Tang (2011) — Haze removal using the dark channel prior, TPAMI 33",
     "https://doi.org/10.1109/TPAMI.2010.168"),
    ("TextBox 17483", "TextBox 17484", "Hasler & Süsstrunk (2003) — Measuring colourfulness in natural images, SPIE 5007",
     "https://doi.org/10.1117/12.477378"),
]


def slide6(s, video_url: str | None, demo_url: str | None):
    for name, text in REFS.items():
        T(s, name, text)
    for title_box, url_box, title, url in REF_ITEMS:
        T(s, title_box, title)
        ub = shape(s, url_box)
        urls = url.split("   ")
        if len(urls) == 2 and len(list(ub.text_frame.paragraphs[0].runs)) >= 3:
            set_text(ub, [urls[0], "   ", urls[1]])
            runs = ub.text_frame.paragraphs[0].runs
            runs[0].hyperlink.address = urls[0]
            runs[2].hyperlink.address = urls[1]
        else:
            set_text(ub, url)
            ub.text_frame.paragraphs[0].runs[0].hyperlink.address = url
    T(s, "TextBox 17488", "Smart India Hackathon 2026 — Problem Statement SIH26228 (DGIS)")
    T(s, "TextBox 17489", "https://sih.gov.in/")
    shape(s, "TextBox 17489").text_frame.paragraphs[0].runs[0].hyperlink.address = "https://sih.gov.in/"
    T(s, "TextBox 17491", "CVIA Workbench — live demo (Render, public mode)")
    T(s, "TextBox 17492", demo_url or "link to be added after deployment")
    shape(s, "TextBox 17492").text_frame.paragraphs[0].runs[0].hyperlink.address = demo_url
    T(s, "TextBox 17494", "CVIA Workbench — demo video")
    T(s, "TextBox 17495", video_url or "link to be added after recording")
    shape(s, "TextBox 17495").text_frame.paragraphs[0].runs[0].hyperlink.address = video_url
    notes(s, "Twenty-four references grouped by backdoor/poisoning attacks and defences, detection and shift methods, "
             "provenance and cryptography, and data formats / imaging features, plus the hackathon problem statement "
             "and the prototype links.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", required=True, help="the team's SIH 2026 template deck (.pptx)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "presentation" / "SIH26228_VectorZ_CVIA_Workbench.pptx"))
    ap.add_argument("--screenshot", default=None, help="UI screenshot for the 'Working Prototype' panel")
    ap.add_argument("--video-url", default=None)
    ap.add_argument("--demo-url", default=None)
    args = ap.parse_args()
    prs = Presentation(args.template)
    s = list(prs.slides)
    slide1(s[0])
    slide2(s[1], Path(args.screenshot) if args.screenshot else None, args.video_url, args.demo_url)
    slide3(s[2])
    slide4(s[3])
    slide5(s[4])
    slide6(s[5], args.video_url, args.demo_url)
    for sl in s:
        prune_rels(sl)
    prs.core_properties.title = "CVIA Workbench — SIH26228"
    prs.core_properties.keywords = "CVIA Workbench; SIH26228; dataset integrity; model integrity; inference provenance; distribution shift"
    prs.core_properties.comments = "SIH 2026 idea presentation for SIH26228 (MoD / Indian Army DGIS), Team VectorZ."
    prs.core_properties.category = "Smart India Hackathon 2026"
    prs.core_properties.subject = "Trustworthy Computer Vision Integrity Assurance (SIH26228)"
    prs.core_properties.author = "Team VectorZ"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
