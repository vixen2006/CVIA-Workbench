// StatTile: a single labelled value (from the API) with an optional sub-line.

import { html } from "../util.js";

export function statTile({ label, value, sub = "", tone = "", inset = false, small = false, title = "" }) {
  const cls = ["stat", inset ? "inset" : "", tone ? `tone-${tone}` : ""].filter(Boolean).join(" ");
  return html`<div class="${cls}" title="${title}">
    <div class="stat-label">${label}</div>
    <div class="stat-value ${small ? "sm" : ""}">${value === null || value === undefined || value === "" ? "—" : value}</div>
    ${sub ? html`<div class="stat-sub">${sub}</div>` : ""}
  </div>`;
}

export function statRow(tiles, cls = "g-tiles") {
  return html`<div class="grid ${cls}">${tiles}</div>`;
}
