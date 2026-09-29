// Detection list (label, score, bbox) with class-colour swatches matching the overlay boxes.

import { html, arr, isNum } from "../util.js";
import { fmtNum, fmtBBox } from "../format.js";
import { classColor } from "./palette.js";

export function detectionList(dets, { empty = "No detections" } = {}) {
  const list = arr(dets);
  if (!list.length) return html`<div class="muted small">${empty}</div>`;
  return html`<ul class="det-list">
    ${list.map(
      (d) => html`<li>
        <span><span class="sw" style="background:${classColor(d?.label)}"></span>${d?.label ?? "?"}</span>
        <span class="muted" title="bbox [x, y, w, h]">${isNum(Number(d?.score)) ? fmtNum(Number(d.score), 3) : "—"} · ${fmtBBox(d?.bbox)}</span>
      </li>`,
    )}
  </ul>`;
}
