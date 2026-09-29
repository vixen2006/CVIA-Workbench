// Evidence rendering for the drawer: measurements (value vs threshold), every Evidence kind per the conventions
// in the cvia/core/schemas.py module docstring, risk impact, affected assets and related findings.

import { html, arr, obj, isNum } from "../util.js";
import { assetUrl, isImageUri } from "../api.js";
import {
  ACCESS_LABEL,
  COMPARATOR_SYMBOL,
  compare,
  fmtNum,
  fmtScore,
  fmtValue,
  humanize,
} from "../format.js";
import { badge, chip, confidenceBadge, dispositionBadge, severityBadge, statusBadge } from "./badge.js";
import { kv, callout } from "./card.js";
import { imageOverlay } from "./imageOverlay.js";
import { imageSpec, sideBySide } from "./sideBySide.js";
import { patchGrid } from "./patchGrid.js";
import { chartEvidence } from "./histogram.js";
import { codeBlock, copyButton } from "./digest.js";
import { simpleTable } from "./dataTable.js";
import { registerView } from "./viewer.js";
import { componentColor } from "./palette.js";

// ------------------------------------------------------------------------------------------ measurements

function meter(value, threshold, met) {
  if (!isNum(value) || !isNum(threshold) || value < 0 || threshold < 0) return "";
  const max = Math.max(value, threshold, 1e-12) * 1.2;
  return html`<div class="meter ${met ? "hit" : ""}" title="value ${fmtNum(value)} vs threshold ${fmtNum(threshold)}">
    <span class="fill" style="width:${((value / max) * 100).toFixed(2)}%"></span>
    <span class="thr" style="left:calc(${((threshold / max) * 100).toFixed(2)}% - 1px)"></span>
  </div>`;
}

export function measurementsTable(measurements) {
  const ms = arr(measurements);
  if (!ms.length) return html`<div class="muted small">No measurements reported.</div>`;
  return html`<div class="table-wrap"><table class="tbl compact">
    <thead><tr><th>Measurement</th><th class="num">Value</th><th>Flag condition</th><th style="width:150px">Value vs threshold</th></tr></thead>
    <tbody>${ms.map((m) => {
      const hasThr = m?.threshold !== null && m?.threshold !== undefined;
      const met = hasThr ? compare(Number(m.value), m.comparator, Number(m.threshold)) : null;
      const unit = m?.unit && m.unit !== "fraction" ? ` ${m.unit}` : "";
      return html`<tr>
        <td><span class="mono small">${m?.name ?? "—"}</span>${m?.description ? html`<div class="cell-sub">${m.description}</div>` : ""}</td>
        <td class="num"><strong>${fmtValue(m?.value)}</strong>${unit ? html`<span class="faint small">${unit}</span>` : ""}</td>
        <td class="nowrap">${hasThr
          ? html`value ${COMPARATOR_SYMBOL[m.comparator] || m.comparator || "vs"} ${fmtValue(m.threshold)}${unit}
              ${met === true ? html` ${badge("met", "review", { title: "The flag condition holds for this value" })}` : met === false ? html` ${badge("not met", "muted")}` : ""}`
          : html`<span class="faint">no threshold</span>`}</td>
        <td>${hasThr ? meter(Number(m.value), Number(m.threshold), met === true) : ""}</td>
      </tr>`;
    })}</tbody>
  </table></div>`;
}

// ------------------------------------------------------------------------------------------ evidence kinds

function evTable(d) {
  const cols = arr(d.columns);
  const rows = arr(d.rows);
  if (!cols.length) return html`<div class="muted small">Empty table.</div>`;
  return simpleTable(
    cols.map((c, i) => ({ label: String(c), num: rows.some((r) => isNum(r?.[i])), render: (r) => fmtCell(r?.[i]) })),
    rows,
  );
}

function fmtCell(v) {
  if (typeof v === "string" && isImageUri(v)) {
    const key = registerView({ title: "Image", uri: v });
    return html`<button type="button" class="btn btn-sm" data-view="${key}">view image</button>`;
  }
  if (typeof v === "string" && /^[0-9a-f]{40,}$/i.test(v)) return html`<span class="mono small" title="${v}">${v.slice(0, 12)}…</span>`;
  return fmtValue(v);
}

function evMetric(d) {
  const items = arr(d.items);
  if (!items.length) return html`<div class="muted small">No metrics.</div>`;
  return simpleTable(
    [
      { label: "Metric", render: (r) => html`<span class="mono small">${r?.name ?? "—"}</span>` },
      { label: "Value", num: true, render: (r) => html`<strong>${fmtValue(r?.value)}</strong>` },
      { label: "Reference", num: true, render: (r) => fmtValue(r?.reference) },
    ],
    items,
  );
}

function evDiff(d) {
  const fields = arr(d.fields);
  const before = d.before;
  const after = d.after;
  if (fields.length && before && typeof before === "object" && after && typeof after === "object") {
    return simpleTable(
      [
        { label: "Field", render: (f) => html`<span class="mono small">${f}</span>` },
        { label: "Before", render: (f) => html`<span class="mono small">${fmtValue(before[f])}</span>` },
        {
          label: "After",
          render: (f) => {
            const changed = JSON.stringify(before[f]) !== JSON.stringify(after[f]);
            return html`<span class="mono small" style="${changed ? "color:var(--fg-quarantine);font-weight:700" : ""}">${fmtValue(after[f])}</span>`;
          },
        },
      ],
      fields,
    );
  }
  const pretty = (v) => {
    try {
      return typeof v === "string" ? v : JSON.stringify(v, null, 2);
    } catch (_) {
      return String(v);
    }
  };
  return html`<div class="grid g2">
    <div><div class="field-label mb-8">Before</div>${codeBlock(pretty(before))}</div>
    <div><div class="field-label mb-8">After</div>${codeBlock(pretty(after))}</div>
  </div>`;
}

/** Caption listing highlighted annotations (with their notes) and alert regions of an evidence image. */
export function overlayLegend(spec) {
  const hl = arr(spec?.annotations).filter((a) => a?.highlight);
  const regions = arr(spec?.regions).filter((r) => r?.label);
  if (!hl.length && !regions.length) return "";
  return html`<div class="small muted stack" style="gap:3px">
    ${hl.map((a) => html`<span><span class="swatch" style="background:var(--highlight)"></span><strong style="color:var(--text)">${a.label}</strong>${a.note ? ` — ${a.note}` : ""}</span>`)}
    ${regions.map((r) => html`<span><span class="swatch" style="background:${(r.style || "alert") === "alert" ? "var(--alert)" : "var(--info)"}"></span>${r.label}</span>`)}
  </div>`;
}

function evImage(d, ev) {
  const spec = imageSpec(d);
  const key = registerView({ ...spec, title: ev?.title || "Evidence image", meta: [] });
  return html`<button type="button" class="thumb-btn" data-view="${key}" aria-label="Open ${ev?.title || "image"} in the image viewer">
    ${imageOverlay({ ...spec, display: 480, alt: ev?.title || "evidence image" })}
  </button>${overlayLegend(spec)}`;
}

export function renderEvidenceBody(ev, opts = {}) {
  const d = obj(ev?.data);
  switch (ev?.kind) {
    case "image":
      return evImage(d, ev);
    case "image_pair": {
      const left = imageSpec(d.left);
      const right = imageSpec(d.right);
      const key = registerView({ type: "pair", title: ev?.title || "Side by side", left, right, caption: d.caption || "" });
      return html`${sideBySide({ left, right, caption: d.caption || "", display: opts.pairDisplay || 320 })}
        <div><button type="button" class="btn btn-sm" data-view="${key}">Enlarge side by side</button></div>`;
    }
    case "patch_grid":
      return patchGrid(d, { limit: opts.patchLimit || 18 });
    case "table":
      return evTable(d);
    case "chart":
      return chartEvidence(d);
    case "metric":
      return evMetric(d);
    case "diff":
      return evDiff(d);
    case "text":
      return html`<p style="white-space:pre-wrap;margin:0">${d.text ?? ""}</p>`;
    case "code":
      return codeBlock(String(d.text ?? ""));
    default: {
      let text = "";
      try {
        text = JSON.stringify(d, null, 2);
      } catch (_) {
        text = String(d);
      }
      return codeBlock(text);
    }
  }
}

export function renderEvidence(ev, opts = {}) {
  return html`<div class="ev">
    <div class="ev-head">
      <div class="ev-title">${ev?.title || humanize(ev?.kind)}</div>
      <div class="ev-kind">${humanize(ev?.kind)}</div>
    </div>
    ${ev?.description ? html`<p class="ev-desc">${ev.description}</p>` : ""}
    ${renderEvidenceBody(ev, opts)}
    ${arr(ev?.assets).length ? html`<div class="chips">${arr(ev.assets).map(assetChip)}</div>` : ""}
  </div>`;
}

// ------------------------------------------------------------------------------------------ assets

export function assetChip(a) {
  if (!a) return "";
  const label = `${a.kind}: ${a.label || a.id}`;
  if (a.uri && isImageUri(a.uri)) {
    const key = registerView({
      title: a.label || a.id,
      uri: a.uri,
      meta: [
        ["Asset", html`<span class="mono small">${a.id}</span>`],
        ["Kind", a.kind],
        ["Contributor", a.contributor || "—"],
      ],
    });
    return html`<button type="button" class="chip" data-view="${key}" style="cursor:zoom-in" title="${a.id}">${label}</button>`;
  }
  if (a.uri && assetUrl(a.uri)) {
    return html`<a class="chip" href="${assetUrl(a.uri)}" target="_blank" rel="noopener" title="${a.id}">${label}</a>`;
  }
  return chip(label, { title: a.id });
}

function assetsTable(assets) {
  const list = arr(assets);
  if (!list.length) return html`<div class="muted small">No assets listed.</div>`;
  return simpleTable(
    [
      { label: "Kind", render: (a) => chip(humanize(a?.kind)) },
      { label: "Asset", render: (a) => html`<span class="mono small wrap-anywhere">${a?.id ?? "—"}</span>${a?.label ? html`<div class="cell-sub">${a.label}</div>` : ""}` },
      { label: "Contributor", render: (a) => a?.contributor ?? "—" },
      {
        label: "Open",
        render: (a) => {
          if (a?.uri && isImageUri(a.uri)) {
            const key = registerView({ title: a.label || a.id, uri: a.uri, meta: [["Asset", html`<span class="mono small">${a.id}</span>`], ["Contributor", a.contributor || "—"]] });
            return html`<button type="button" class="btn btn-sm" data-view="${key}">View image</button>`;
          }
          if (a?.uri && assetUrl(a.uri)) return html`<a class="btn btn-sm" href="${assetUrl(a.uri)}" target="_blank" rel="noopener">Open</a>`;
          return "—";
        },
      },
    ],
    list,
  );
}

// ------------------------------------------------------------------------------------------ finding drawer

export function contributorsOf(f) {
  const s = new Set();
  for (const a of arr(f?.assets)) if (a?.contributor) s.add(a.contributor);
  for (const r of arr(f?.risk_impact)) if (r?.contributor) s.add(r.contributor);
  return Array.from(s);
}

export function findingDrawerContent(f) {
  const head = html`${severityBadge(f?.severity)} ${dispositionBadge(f?.disposition)} ${confidenceBadge(f?.confidence)}
    ${f?.status && f.status !== "computed" ? statusBadge(f.status) : ""}`;
  const ri = arr(f?.risk_impact);
  const riMax = Math.max(1, ...ri.map((r) => (isNum(r?.points) ? r.points : 0)));
  const body = html`
    <section class="drawer-section">
      ${kv([
        ["Detector", html`<span class="mono">${f?.detector ?? "—"}</span> <span class="faint small">v${f?.detector_version ?? "?"}</span>`],
        ["Capability", humanize(f?.capability)],
        ["Access required", f?.access_required ? ACCESS_LABEL[f.access_required] || humanize(f.access_required) : "—"],
        ["Finding id", html`<span class="mono small wrap-anywhere">${f?.id ?? "—"}</span>${copyButton(f?.id, "Copy finding id")}`],
        arr(f?.tags).length ? ["Tags", html`<span class="chips">${arr(f.tags).map((t) => chip(t))}</span>`] : null,
      ])}
    </section>
    ${f?.status && f.status !== "computed"
      ? html`<div class="not-assessed"><strong>${f.status === "error" ? "ERROR" : "NOT ASSESSED"}</strong> — ${f.reason || "no reason recorded"}</div>`
      : ""}
    <section class="drawer-section">
      <h3>Why this was flagged</h3>
      <p style="margin:0;font-size:15.5px">${f?.reason || "No reason recorded."}</p>
    </section>
    <section class="drawer-section">
      <h3>Measurements</h3>
      ${measurementsTable(f?.measurements)}
    </section>
    <section class="drawer-section">
      <h3>Evidence (${arr(f?.evidence).length})</h3>
      <div class="stack">${arr(f?.evidence).length ? arr(f.evidence).map((ev) => renderEvidence(ev)) : html`<div class="muted small">No evidence items attached.</div>`}</div>
    </section>
    ${ri.length
      ? html`<section class="drawer-section">
          <h3>Risk impact</h3>
          <div class="stack" style="gap:8px">${ri.map(
            (r) => html`<div class="minibar" style="grid-template-columns:120px 170px minmax(0,1fr) 70px">
              <span class="name">${r?.contributor ?? "—"}</span>
              <span class="small"><span class="swatch" style="background:${componentColor(r?.component)}"></span>${humanize(r?.component)}</span>
              <div class="bar"><span style="width:${isNum(r?.points) ? ((r.points / riMax) * 100).toFixed(1) : 0}%;background:${componentColor(r?.component)}"></span></div>
              <span class="num right"><strong>+${fmtScore(r?.points)}</strong> pts</span>
            </div>`,
          )}</div>
          <div class="muted small mt-8">Points this finding's component contributes to the contributor's 0–100 risk score.</div>
        </section>`
      : ""}
    <section class="drawer-section">
      <h3>Affected assets (${arr(f?.assets).length})</h3>
      ${assetsTable(f?.assets)}
    </section>
    ${arr(f?.related).length
      ? html`<section class="drawer-section">
          <h3>Related findings</h3>
          <div class="chips">${arr(f.related).map((id) => html`<button type="button" class="chip mono" data-finding-id="${id}">${id}</button>`)}</div>
        </section>`
      : ""}
    ${f?.capability === "dataset" && /pattern|backdoor|trigger/i.test(`${f?.detector} ${arr(f?.tags).join(" ")}`)
      ? callout(html`Poisoning and backdoor findings are <strong>evidence-based suspicion</strong>, not proof: they report measured, reproducible anomalies that warrant review.`, { tone: "muted" })
      : ""}
  `;
  return {
    kicker: `${humanize(f?.capability)} finding`,
    title: f?.title || f?.id || "Finding",
    head,
    body,
  };
}
