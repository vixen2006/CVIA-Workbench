// Image viewer. Views are registered with a spec and referenced from markup via data-view="<key>", so clickable
// thumbnails anywhere (pages, drawer) can open the viewer through one app-level delegated listener.

import { html, arr } from "../util.js";
import { fmtBBox } from "../format.js";
import { openModal } from "./modal.js";
import { imageOverlay } from "./imageOverlay.js";
import { sideBySide } from "./sideBySide.js";
import { detectionList } from "./detections.js";
import { kv } from "./card.js";
import { classColor } from "./palette.js";

const views = new Map();
let counter = 0;

/** Register a view spec, returns the key to put into data-view. */
export function registerView(spec) {
  counter += 1;
  const key = `v${counter}`;
  views.set(key, spec);
  if (views.size > 3000) {
    // bound memory: drop the oldest entries
    const drop = Array.from(views.keys()).slice(0, 1000);
    for (const k of drop) views.delete(k);
  }
  return key;
}

export function clearViews() {
  views.clear();
}

function annotationTable(anns) {
  const list = arr(anns);
  if (!list.length) return "";
  return html`<table class="tbl compact">
    <thead><tr><th>Label</th><th>Box [x, y, w, h]</th><th>Note</th></tr></thead>
    <tbody>${list.map(
      (a) => html`<tr>
        <td><span class="swatch" style="background:${a.highlight ? "var(--highlight)" : classColor(a.label)}"></span>${a.label ?? "—"}${
          a.raw_label !== undefined && a.raw_label !== null && String(a.raw_label) !== String(a.label)
            ? html` <span class="faint small">(raw ${a.raw_label})</span>`
            : ""
        }</td>
        <td class="mono small nowrap">${fmtBBox(a.bbox)}</td>
        <td class="small">${a.note || (a.highlight ? "highlighted" : "")}</td>
      </tr>`,
    )}</tbody>
  </table>`;
}

function singleBody(spec) {
  const meta = arr(spec.meta);
  const findingIds = arr(spec.findingIds);
  return html`<div class="viewer">
    <div>${imageOverlay({ ...spec, display: spec.display || 560, lazy: false, alt: spec.title || "image" })}</div>
    <div class="viewer-legend">
      ${meta.length ? kv(meta) : ""}
      ${arr(spec.regions).length
        ? html`<div><div class="field-label mb-8">Highlighted regions</div>${arr(spec.regions).map(
            (r) => html`<div class="small"><span class="swatch" style="background:var(--alert)"></span>${r.label || "region"} <span class="mono faint">${fmtBBox(r.bbox)}</span></div>`,
          )}</div>`
        : ""}
      ${arr(spec.annotations).length ? html`<div><div class="field-label mb-8">Annotations</div>${annotationTable(spec.annotations)}</div>` : ""}
      ${arr(spec.detections).length ? html`<div><div class="field-label mb-8">Detections</div>${detectionList(spec.detections)}</div>` : ""}
      ${findingIds.length
        ? html`<div><div class="field-label mb-8">Linked findings</div><div class="stack" style="gap:6px">${findingIds.map(
            (id) => html`<button type="button" class="btn btn-sm" data-finding-id="${id}" data-close-modal="1" style="justify-content:flex-start"><span class="mono small">${id}</span></button>`,
          )}</div></div>`
        : ""}
      ${spec.extra || ""}
    </div>
  </div>`;
}

function pairBody(spec) {
  return html`${sideBySide({
    left: spec.left,
    right: spec.right,
    leftTitle: spec.leftTitle,
    rightTitle: spec.rightTitle,
    caption: spec.caption,
    display: spec.display || 480,
    showDetections: !!spec.showDetections,
  })}${spec.extra || ""}`;
}

export function openView(key) {
  const spec = views.get(key);
  if (!spec) return;
  openSpec(spec);
}

export function openSpec(spec) {
  const body = spec.type === "pair" ? pairBody(spec) : singleBody(spec);
  return openModal({ title: spec.title || "Image", kicker: spec.kicker || "Image viewer", body, wide: true });
}
