// SideBySide: two images (each with its own overlay) next to each other, with titles and a caption.

import { html, arr } from "../util.js";
import { imageOverlay } from "./imageOverlay.js";
import { detectionList } from "./detections.js";

/** Normalise an evidence image-data object ({"image_uri", "width", "height", "annotations", "regions"}). */
export function imageSpec(d = {}) {
  if (!d || typeof d !== "object") return { uri: null };
  return {
    uri: d.image_uri ?? d.uri ?? null,
    width: d.width ?? null,
    height: d.height ?? null,
    annotations: arr(d.annotations),
    regions: arr(d.regions),
    detections: arr(d.detections),
    title: d.title ?? d.label ?? "",
    caption: d.caption ?? "",
  };
}

export function sideBySide({ left, right, leftTitle = "", rightTitle = "", caption = "", display = 300, showDetections = false } = {}) {
  const side = (spec, title) => {
    const s = spec || { uri: null };
    return html`<figure class="fig">
      ${title || s.title ? html`<div class="side-title">${title || s.title}</div>` : ""}
      ${imageOverlay({ ...s, display, alt: title || s.title || "evidence image" })}
      ${s.caption ? html`<figcaption>${s.caption}</figcaption>` : ""}
      ${arr(s.annotations).some((a) => a?.highlight && a?.note)
        ? html`<figcaption>${arr(s.annotations)
            .filter((a) => a?.highlight && a?.note)
            .map((a) => html`<span style="display:block"><span class="swatch" style="background:var(--highlight)"></span><strong>${a.label}</strong> — ${a.note}</span>`)}</figcaption>`
        : ""}
      ${showDetections ? detectionList(s.detections) : ""}
    </figure>`;
  };
  return html`<div class="pair">
    ${side(left, leftTitle)}
    ${side(right, rightTitle)}
    ${caption ? html`<div class="pair-caption">${caption}</div>` : ""}
  </div>`;
}
