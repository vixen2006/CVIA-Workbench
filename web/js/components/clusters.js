// Pattern-cluster and duplicate-cluster cards (shared by the Dataset Audit and Contributor Evidence pages).

import { html, arr, obj, isNum } from "../util.js";
import { fmtNum, fmtP, fmtPct, humanize } from "../format.js";
import { badge, chip } from "./badge.js";
import { kv } from "./card.js";
import { recoveredPattern, patchGrid } from "./patchGrid.js";
import { registerView } from "./viewer.js";
import { thumb } from "./imageOverlay.js";

export function imageIndexOf(audit) {
  const m = new Map();
  for (const iv of arr(audit?.images)) if (iv?.image_id) m.set(iv.image_id, iv);
  return m;
}

/** Register an image-viewer spec for an audit image. */
export function auditImageView(iv, { title = null, regions = [], extraMeta = [] } = {}) {
  if (!iv) return null;
  return registerView({
    title: title || iv.file_name || iv.image_id,
    uri: iv.uri,
    width: iv.width,
    height: iv.height,
    annotations: arr(iv.annotations).map((a) => ({ bbox: a.bbox, label: a.label, raw_label: a.raw_label })),
    regions,
    findingIds: arr(iv.finding_ids),
    meta: [
      ["Image id", html`<span class="mono small">${iv.image_id}</span>`],
      ["Contributor", iv.contributor],
      ["Format", (iv.format || "").toUpperCase()],
      iv.batch ? ["Batch", iv.batch] : null,
      ["Size", isNum(iv.width) && isNum(iv.height) ? `${iv.width} × ${iv.height} px` : "—"],
      ["SHA-256", iv.sha256 ? html`<span class="mono small" title="${iv.sha256}">${iv.sha256.slice(0, 16)}…</span>` : "—"],
      arr(iv.flags).length ? ["Flags", html`<span class="chips">${arr(iv.flags).map((f) => chip(humanize(f), { tone: "review" }))}</span>`] : null,
      ...extraMeta,
    ].filter(Boolean),
  });
}

function contributorBars(dist, { highlight = null } = {}) {
  const entries = Object.entries(obj(dist)).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return html`<div class="muted small">—</div>`;
  const max = Math.max(1, ...entries.map(([, n]) => Number(n) || 0));
  return html`<div class="minibars" style="gap:6px">${entries.map(
    ([c, n]) => html`<div class="minibar" style="grid-template-columns:100px minmax(0,1fr) 40px">
      <span class="name" style="${c === highlight ? "color:var(--accent)" : ""}">${c}</span>
      <div class="bar"><span style="width:${((Number(n) / max) * 100).toFixed(1)}%;background:var(--s1)"></span></div>
      <span class="num right">${fmtNum(Number(n))}</span>
    </div>`,
  )}</div>`;
}

export function patternClusterCard(pc, { imageIndex = null, contributor = null, patchLimit = 16 } = {}) {
  const la = obj(pc?.label_association);
  const dominant = Object.entries(obj(pc?.contributors)).sort((a, b) => b[1] - a[1])[0]?.[0] || null;
  const occ = arr(pc?.occurrences).map((o) => ({
    uri: o?.uri,
    image_id: o?.image_id,
    image_uri: imageIndex?.get(o?.image_id)?.uri || null,
    bbox: o?.bbox,
    similarity: o?.similarity,
    contributor: o?.contributor,
    label: o?.inside_box_label,
  }));
  return html`<section class="card ${pc?.suspicious ? "tone-quarantine" : ""}">
    <div class="card-head">
      <div>
        <div class="card-eyebrow">Repeated-pattern cluster</div>
        <h2 class="h-card">Pattern ${pc?.cluster_id ?? "?"}</h2>
        <div class="sub">${fmtNum(pc?.support_images)} images · ${fmtNum(pc?.n_occurrences)} occurrences${dominant ? ` · dominant source ${dominant}` : ""}</div>
      </div>
      <div class="row gap-8">
        ${pc?.suspicious ? badge("Suspicious", "quarantine", { size: "lg" }) : badge("Not suspicious", "muted", { size: "lg" })}
        ${pc?.finding_id ? html`<button type="button" class="btn btn-sm" data-finding-id="${pc.finding_id}">Open finding</button>` : ""}
      </div>
    </div>
    <div class="card-body stack">
      <div class="grid" style="grid-template-columns:auto minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:start">
        ${recoveredPattern(pc?.recovered_uri, { caption: "Recovered pattern (enlarged)" })}
        <div class="stack gap-8">
          <div>
            <div class="row-between small"><span class="field-label">Suspicion</span><strong class="num">${fmtNum(pc?.suspicion, 2)}</strong></div>
            <div class="bar ${pc?.suspicious ? "tone-quarantine" : "tone-muted"}" style="height:10px;margin-top:4px"><span style="width:${isNum(pc?.suspicion) ? (pc.suspicion * 100).toFixed(1) : 0}%"></span></div>
          </div>
          ${kv([
            ["Tightness", html`${fmtNum(pc?.tightness, 3)} <span class="faint small">mean NCC to medoid</span>`],
            ["Complexity", fmtNum(pc?.complexity, 3)],
            ["Rarity", fmtNum(pc?.rarity, 3)],
            ["Placement", html`${humanize(pc?.placement)} <span class="faint small">(${fmtPct(pc?.inside_box_fraction)} inside a box)</span>`],
            [
              "Label association",
              la.label !== undefined && la.label !== null
                ? html`<strong>${fmtPct(la.fraction)}</strong> inside “${la.label}” boxes vs base rate ${fmtPct(la.base_rate)} · lift <strong>${fmtNum(la.lift, 2)}</strong>`
                : html`<span class="faint">no label association</span>`,
            ],
          ])}
        </div>
        <div class="stack gap-8">
          <div class="field-label">Images per contributor</div>
          ${contributorBars(pc?.contributors, { highlight: contributor || dominant })}
          <div class="small muted">Source concentration <strong style="color:var(--text)">${fmtPct(pc?.source_concentration)}</strong> · binomial enrichment p = <strong style="color:var(--text)">${fmtP(pc?.source_enrichment_p)}</strong></div>
        </div>
      </div>
      ${occ.length
        ? html`<div>
            <div class="field-label mb-8">Occurrences</div>
            ${patchGrid({ patches: occ }, { limit: patchLimit, showRecovered: false, imageIndex })}
          </div>`
        : ""}
    </div>
  </section>`;
}

export function duplicateClusterCard(dc, { imageIndex = null, contributor = null } = {}) {
  const members = arr(dc?.members);
  return html`<section class="card ${dc?.label_conflict ? "tone-review" : ""}">
    <div class="card-head">
      <div>
        <div class="card-eyebrow">${dc?.kind === "exact" ? "Exact-duplicate cluster" : "Near-duplicate cluster"}</div>
        <h2 class="h-card">Cluster ${dc?.cluster_id ?? "?"}</h2>
        <div class="sub">${members.length} images · ${Object.entries(obj(dc?.contributors))
          .map(([c, n]) => `${c} ×${n}`)
          .join(", ")}</div>
      </div>
      <div class="row gap-8">
        ${chip(dc?.kind === "exact" ? "exact" : "near")}
        ${dc?.label_conflict ? badge("Conflicting labels", "review") : badge("Labels consistent", "muted")}
        ${dc?.finding_id ? html`<button type="button" class="btn btn-sm" data-finding-id="${dc.finding_id}">Open finding</button>` : ""}
      </div>
    </div>
    <div class="card-body">
      <div class="gallery" style="grid-template-columns:repeat(auto-fill,minmax(130px,1fr))">
        ${members.map((m) => {
          const iv = imageIndex?.get(m?.image_id);
          const key = iv ? auditImageView(iv, { extraMeta: [["Hamming distance", `${m?.distance ?? "—"} bits to representative`]] }) : null;
          const mine = contributor && m?.contributor === contributor;
          return html`<button type="button" class="gtile ${mine ? "is-selected" : ""}" ${key ? html`data-view="${key}"` : html`disabled`} aria-label="Open ${m?.image_id ?? "image"}">
            ${thumb(iv?.uri, { alt: "" })}
            <span class="row-between small"><strong class="mono">${m?.contributor ?? "—"}</strong><span class="faint" title="Hamming distance to the cluster representative">d=${m?.distance ?? "—"}</span></span>
            <span class="gt-flags">${arr(m?.labels).map((l) => chip(l))}</span>
          </button>`;
        })}
      </div>
    </div>
  </section>`;
}
