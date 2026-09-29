// Finding cards (clickable; open the evidence drawer through the app-level [data-finding-id] listener).

import { html, arr } from "../util.js";
import { fmtNum } from "../format.js";
import { dispositionBadge, severityBadge, statusBadge } from "./badge.js";
import { contributorsOf } from "./evidence.js";

export function findingCard(f) {
  const contribs = contributorsOf(f);
  const nEv = arr(f?.evidence).length;
  const nMs = arr(f?.measurements).length;
  return html`<article class="fcard sev-${f?.severity || "info"}">
    <div class="row gap-8">
      ${severityBadge(f?.severity)} ${dispositionBadge(f?.disposition)}
      ${f?.status && f.status !== "computed" ? statusBadge(f.status) : ""}
      <span class="faint small" style="margin-left:auto" title="Detector confidence">conf. ${fmtNum(f?.confidence, 2)}</span>
    </div>
    <h3><button type="button" class="fcard-link" data-finding-id="${f?.id}">${f?.title || f?.id}</button></h3>
    <p class="reason">${f?.reason || ""}</p>
    <div class="meta">
      <span class="mono">${f?.detector || "—"}</span>
      ${contribs.length ? html`<span>${contribs.join(", ")}</span>` : ""}
      <span>${nMs} measurement${nMs === 1 ? "" : "s"} · ${nEv} evidence item${nEv === 1 ? "" : "s"}</span>
    </div>
  </article>`;
}

export function findingRow(f) {
  return html`<button type="button" class="finding-row" data-finding-id="${f?.id}">
    ${severityBadge(f?.severity)}
    <span style="min-width:0"><span class="t" style="display:block">${f?.title || f?.id}</span><span class="d">${f?.detector || ""}</span></span>
    ${dispositionBadge(f?.disposition)}
  </button>`;
}

export function findingList(findings, { limit = 12, empty = "No findings." } = {}) {
  const list = arr(findings);
  if (!list.length) return html`<div class="muted small">${empty}</div>`;
  const first = list.slice(0, limit);
  const rest = list.slice(limit);
  return html`<div class="stack" style="gap:8px">${first.map(findingRow)}
    ${rest.length ? html`<details class="more"><summary>Show ${rest.length} more</summary><div class="stack" style="gap:8px">${rest.map(findingRow)}</div></details>` : ""}
  </div>`;
}
