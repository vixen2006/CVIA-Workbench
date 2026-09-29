// RateBars: rates in [0,1] side by side (e.g. reference vs candidate vs control patch), each labelled.

import { html, isNum, clamp } from "../util.js";
import { fmtPct } from "../format.js";

/** rows: [{label, value (0-1), tone: "accept"|"review"|"quarantine"|"info"|"muted", note}] */
export function rateBars(rows, { title = "", caption = "" } = {}) {
  return html`<figure class="fig" style="margin:0">
    ${title ? html`<figcaption><strong>${title}</strong></figcaption>` : ""}
    <div class="rate-group">
      ${rows.map(
        (r) => html`<div class="rate-row" title="${r.note || r.label}">
          <span>${r.label}</span>
          <div class="bar tone-${r.tone || "info"}"><span style="width:${isNum(r.value) ? (clamp(r.value, 0, 1) * 100).toFixed(2) : 0}%"></span></div>
          <span class="v">${fmtPct(r.value)}</span>
        </div>`,
      )}
    </div>
    ${caption ? html`<div class="muted small mt-8">${caption}</div>` : ""}
  </figure>`;
}
