// Page 7 — Assurance Report (GET /api/reports/{run_id}, GET /api/audit-log, downloads).

import { html, setHTML, $, arr, obj, isNum } from "../util.js";
import { api, urls } from "../api.js";
import { registerFindings } from "../state.js";
import { setParam } from "../router.js";
import {
  ACCESS_LABEL,
  DISPOSITION_RANK,
  SEVERITIES,
  SEVERITY_RANK,
  fmtNum,
  fmtScore,
  fmtTime,
  fmtValue,
  humanize,
  scenarioLabel,
} from "../format.js";
import { badge, bandBadge, chip, dispositionBadge, severityBadge, statusBadge } from "../components/badge.js";
import { card, kv, pageHead, callout } from "../components/card.js";
import { codeBlock, commandLine, digest } from "../components/digest.js";
import { emptyState, loading } from "../components/emptyState.js";
import { mountTable, simpleTable } from "../components/dataTable.js";
import { openDrawer } from "../components/drawer.js";
import { icons } from "../components/icons.js";
import { riskGauge } from "../components/riskGauge.js";

const SECTION_ORDER = ["dataset", "model", "provenance", "shift"];
const SECTION_PAGE = { dataset: "dataset", model: "model", provenance: "inference", shift: "shift" };
const HEX64 = /^[0-9a-f]{64}$/i;

function metricValue(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string" && HEX64.test(v)) return digest(v);
  if (Array.isArray(v) && v.every((x) => x === null || ["number", "string", "boolean"].includes(typeof x))) {
    return v.map((x) => fmtValue(x)).join(", ") || "—";
  }
  if (typeof v === "object") {
    const entries = Object.entries(v);
    if (entries.length && entries.length <= 8 && entries.every(([, x]) => x === null || ["number", "string", "boolean"].includes(typeof x))) {
      return entries.map(([k, x]) => `${humanize(k)} ${fmtValue(x)}`).join(" · ");
    }
    let s = "";
    try {
      s = JSON.stringify(v);
    } catch (_) {
      s = String(v);
    }
    return html`<span class="mono small" title="${s}">${s.length > 90 ? `${s.slice(0, 90)}…` : s}</span>`;
  }
  return fmtValue(v);
}

function sectionCard(key, sec) {
  if (!sec) return "";
  const metrics = Object.entries(obj(sec.key_metrics));
  return html`<section class="card ${sec.status === "computed" && sec.disposition ? `tone-${sec.disposition}` : ""}">
    <div class="card-head">
      <div><div class="card-eyebrow">${humanize(key)}</div><h2 class="h-card">${sec.title}</h2></div>
      <div class="row gap-8">${sec.status === "computed" ? dispositionBadge(sec.disposition) : statusBadge(sec.status, sec.not_assessed_reason || "")}</div>
    </div>
    <div class="card-body stack">
      ${sec.status !== "computed"
        ? html`<div class="not-assessed"><strong>${sec.status === "error" ? "ERROR" : "NOT ASSESSED"}</strong> — ${sec.not_assessed_reason || "no reason recorded"}</div>`
        : ""}
      <p style="margin:0">${sec.summary}</p>
      ${metrics.length ? html`<div class="chips">${metrics.map(([k, v]) => html`<span class="chip" title="${k}">${humanize(k)} <b>${metricValue(v)}</b></span>`)}</div>` : ""}
      <div><a class="btn btn-sm" href="#/${SECTION_PAGE[key] || "overview"}">Open ${humanize(SECTION_PAGE[key] || key)} ${icons.arrowRight()}</a></div>
    </div>
  </section>`;
}

/** Flatten a nested object into [path, value] rows (depth-limited). */
function flatten(o, prefix = "", depth = 0, out = []) {
  if (o === null || o === undefined || typeof o !== "object" || depth > 4) {
    out.push([prefix, o]);
    return out;
  }
  const entries = Array.isArray(o) ? o.map((v, i) => [String(i), v]) : Object.entries(o);
  if (!entries.length) out.push([prefix, Array.isArray(o) ? "[]" : "{}"]);
  for (const [k, v] of entries) flatten(v, prefix ? `${prefix}.${k}` : k, depth + 1, out);
  return out;
}

function flatTable(o) {
  const rows = flatten(o);
  if (!rows.length) return html`<span class="muted">—</span>`;
  return simpleTable(
    [
      { label: "Field", render: (r) => html`<span class="mono small">${r[0]}</span>` },
      { label: "Value", render: (r) => (typeof r[1] === "string" && HEX64.test(r[1]) ? digest(r[1], { full: true }) : html`<span class="wrap-anywhere">${fmtValue(r[1])}</span>`) },
    ],
    rows,
  );
}

function digestRows(d) {
  // {component: {sha256, computed_by}} or {component: {batch: {sha256, computed_by}}}
  const rows = [];
  const walk = (node, path) => {
    if (node && typeof node === "object" && typeof node.sha256 === "string") rows.push({ path, sha: node.sha256, by: node.computed_by });
    else if (node && typeof node === "object") for (const [k, v] of Object.entries(node)) walk(v, path ? `${path} · ${k}` : k);
  };
  walk(obj(d), "");
  return rows;
}

function coverage(list) {
  const items = arr(list);
  if (!items.length) return html`<span class="muted">No coverage information.</span>`;
  const counts = { supported: 0, partial: 0, unsupported: 0 };
  for (const c of items) counts[c.status] = (counts[c.status] || 0) + 1;
  const tone = { supported: "accept", partial: "review", unsupported: "quarantine" };
  const groups = new Map();
  for (const c of items) {
    if (!groups.has(c.capability)) groups.set(c.capability, []);
    groups.get(c.capability).push(c);
  }
  return html`<div class="stack">
    <div class="row gap-8">${Object.entries(counts).map(([k, n]) => badge(`${n} ${k}`, tone[k] || "muted", { size: "lg" }))}</div>
    ${Array.from(groups.entries()).map(
      ([cap, rows]) => html`<div class="cov-group">
        <h3 class="mb-8">${humanize(cap)}</h3>
        ${simpleTable(
          [
            { label: "Attack class", render: (c) => html`<strong>${c.attack_class}</strong>` },
            { label: "Status", render: (c) => badge(c.status, tone[c.status] || "muted") },
            { label: "Detectors", render: (c) => (arr(c.detectors).length ? html`<span class="chips">${arr(c.detectors).map((d) => chip(d, { mono: true }))}</span>` : "—") },
            { label: "Access", render: (c) => (c.access_required ? ACCESS_LABEL[c.access_required] || humanize(c.access_required) : "—") },
            { label: "Notes", render: (c) => html`<span class="small">${c.notes}</span>` },
          ],
          rows,
        )}
      </div>`,
    )}
  </div>`;
}

function auditEntryDrawer(e) {
  let text = "";
  try {
    text = JSON.stringify(e, null, 2);
  } catch (_) {
    text = String(e);
  }
  openDrawer({
    kicker: "Audit-log entry",
    title: `#${e.sequence} · ${e.event}`,
    head: html`${chip(e.subject, { mono: true })}`,
    body: html`<section class="drawer-section">${kv([
        ["Timestamp", fmtTime(e.timestamp)],
        ["Event", html`<span class="mono">${e.event}</span>`],
        ["Subject", html`<span class="mono small">${e.subject}</span>`],
        ["Entry hash", digest(e.entry_hash, { full: true })],
        ["Previous hash", digest(e.prev_hash, { full: true })],
        ["Key id", html`<span class="mono">${e.key_id}</span>`],
      ])}</section>
      <section class="drawer-section"><h3>Details (input and result digests)</h3>${flatTable(e.details)}</section>
      <section class="drawer-section"><h3>Signed entry</h3>${codeBlock(text)}</section>`,
  });
}

export async function render(ctx) {
  const { el, state, params } = ctx;
  const runs = arr(state.runs).filter((r) => r.report_id || r.status === "done");
  const runId = params.get("run") || state.run?.run_id || null;
  if (!runId) {
    setHTML(
      el,
      html`${pageHead({ step: 7, title: "Assurance Report" })}${emptyState({
        title: "No assurance report yet",
        message: "Every scenario run ends with a signed assurance report that consolidates the dataset, model, provenance and shift results with their evidence, coverage and limitations.",
      })}`,
    );
    return;
  }
  const report = await ctx.load.report(runId);
  if (!ctx.isCurrent()) return;
  registerFindings(report.findings, { page: "report" });
  const run = report.run || {};
  const sig = report.signature;
  const repro = obj(report.reproducibility);
  const digests = digestRows(repro.result_digests);

  setHTML(
    el,
    html`<div class="stack-lg">
      ${pageHead({
        step: 7,
        title: "Assurance Report",
        lede: "The signed, self-contained record of this run: what was assessed, what was found, what could not be assessed, and how to reproduce and verify it.",
        meta: html`<span>Report ${digest(report.report_id, { head: 20, tail: 4 })}</span><span>${fmtTime(report.generated_at)}</span>
          <span>${report.tool?.name || "cvia"} ${report.tool?.version || ""} · ${report.tool?.mode || ""}</span>`,
        aside: html`<div class="stack" style="gap:8px;align-items:flex-end">
          ${runs.length > 1
            ? html`<div class="row"><label class="field-label" for="rp-run">Run</label><select class="input" id="rp-run">${runs.map(
                (r) => html`<option value="${r.run_id}" ${r.run_id === runId ? html`selected` : ""}>${scenarioLabel(r)} · ${fmtTime(r.created_at, { seconds: false })}</option>`,
              )}</select></div>`
            : ""}
          <div class="row gap-8">
            <a class="btn btn-sm" href="${urls.reportFile(runId, "report.json")}" download>${icons.download()} report.json</a>
            <a class="btn btn-sm" href="${urls.reportFile(runId, "report.html")}" download>${icons.download()} report.html</a>
            <a class="btn btn-sm btn-primary" href="${urls.reportFile(runId, "bundle.zip")}" download>${icons.download()} bundle.zip</a>
          </div>
        </div>`,
      })}

      <section class="card tone-${report.overall_disposition || "muted"}">
        <div class="card-body">
          <div class="report-hero">
            <div class="stack" style="gap:10px;align-items:flex-start">
              <span class="field-label">Overall disposition</span>
              ${dispositionBadge(report.overall_disposition, { size: "xl" })}
              <span class="small muted">${scenarioLabel(run)}</span>
            </div>
            <div>
              <h2 style="font-size:22px">${report.headline}</h2>
              ${arr(report.key_points).length ? html`<ul class="key-points">${arr(report.key_points).map((p) => html`<li>${p}</li>`)}</ul>` : ""}
            </div>
          </div>
        </div>
      </section>

      <div class="grid g2">
        ${card({
          title: "Findings by severity",
          body: html`<div class="sev-counts">${SEVERITIES.map(
            (s) => html`<div class="sev-count sev-${s}"><div class="n">${isNum(obj(report.severity_counts)[s]) ? fmtNum(report.severity_counts[s]) : "—"}</div><div class="l">${s}</div></div>`,
          )}</div>`,
        })}
        ${card({
          title: "Findings by disposition",
          body: html`<div class="row gap-8">${Object.entries(obj(report.disposition_counts))
            .sort((a, b) => (DISPOSITION_RANK[b[0]] ?? 0) - (DISPOSITION_RANK[a[0]] ?? 0))
            .map(([k, n]) => html`<span class="row gap-8" style="margin-right:12px">${dispositionBadge(k, { size: "lg" })}<strong style="font-size:22px" class="num">${fmtNum(n)}</strong></span>`)}</div>`,
        })}
      </div>

      <div class="grid g2">${SECTION_ORDER.map((k) => sectionCard(k, obj(report.sections)[k]))}</div>

      ${card({ title: "Contributors", sub: "Per-contributor risk from the dataset audit", body: html`<div id="rp-contrib"></div>` })}
      ${card({ title: "All findings", sub: "Click a row to open its evidence", body: html`<div id="rp-findings"></div>` })}
      ${arr(report.tamper_tests).length ? card({ title: "Provenance self-tests", sub: "Tamper attacks applied to copies of the log", body: html`<div id="rp-tamper"></div>` }) : ""}
      ${card({
        title: "Access assumptions",
        sub: "What access each conclusion relied on",
        body: simpleTable(
          [
            { label: "Asset", render: (a) => html`<strong>${a.asset}</strong>` },
            { label: "Access level", render: (a) => chip(ACCESS_LABEL[a.access_level] || humanize(a.access_level)) },
            { label: "Justification", render: (a) => a.justification },
          ],
          arr(report.access_assumptions),
          { empty: "No access assumptions recorded." },
        ),
      })}
      ${card({ title: "Coverage matrix", sub: "Which attack classes this workbench addresses, and how completely", body: coverage(report.coverage) })}
      <div class="grid g2">
        ${card({ title: "Unsupported conditions", body: arr(report.unsupported_conditions).length ? html`<ul class="bullets">${arr(report.unsupported_conditions).map((u) => html`<li>${u}</li>`)}</ul>` : html`<span class="muted">None listed.</span>` })}
        ${card({ title: "Limitations", body: arr(report.limitations).length ? html`<ul class="bullets">${arr(report.limitations).map((u) => html`<li>${u}</li>`)}</ul>` : html`<span class="muted">None listed.</span>` })}
      </div>

      ${card({
        title: "Reproducibility",
        sub: repro.result_digest_method || "Inputs, parameters and result digests needed to reproduce this run",
        body: html`<div class="stack">
          <div><div class="field-label mb-8">Commands</div><div class="stack" style="gap:8px">${arr(repro.commands).length ? arr(repro.commands).map((c) => commandLine(c)) : html`<span class="muted">No commands recorded.</span>`}</div></div>
          ${digests.length
            ? html`<div><div class="field-label mb-8">Result digests</div>${simpleTable(
                [
                  { label: "Component", render: (r) => html`<strong>${r.path}</strong>` },
                  { label: "SHA-256", render: (r) => digest(r.sha, { full: true }) },
                  { label: "Computed by", render: (r) => r.by || "—" },
                ],
                digests,
              )}</div>`
            : ""}
          <div class="grid g2">
            <div><div class="field-label mb-8">Inputs</div>${flatTable(repro.inputs)}</div>
            <div class="stack">
              <div><div class="field-label mb-8">Runtime</div>${flatTable(repro.runtime)}</div>
              ${repro.signature_scheme ? html`<div><div class="field-label mb-8">Signature scheme</div>${flatTable(repro.signature_scheme)}</div>` : ""}
            </div>
          </div>
          <details class="more"><summary>Analysis parameters (JSON)</summary>${codeBlock(JSON.stringify(repro.parameters ?? {}, null, 2))}</details>
        </div>`,
      })}

      ${card({ title: "Audit log", sub: "Signed, hash-chained record of every workbench action", actions: html`<span id="rp-log-badge"></span>`, body: html`<div id="rp-log">${loading("Loading the audit log…")}</div>` })}

      ${card({
        title: "Report signature",
        body: sig
          ? html`<div class="sig-block">
              ${kv([
                ["Algorithm", sig.alg],
                ["Key id", html`<span class="mono">${sig.key_id}</span>`],
                ["Signed digest", digest(sig.signed_digest, { full: true })],
                ["Signature", html`<span class="mono small wrap-anywhere">${sig.value}</span>`],
                ["Audit-log head", digest(report.audit_log_head, { full: true })],
              ])}
              <div class="stack" style="gap:8px">${badge("Signed", "accent", { size: "lg" })}
                <details class="more"><summary>Public key (PEM)</summary>${codeBlock(sig.public_key_pem || "")}</details></div>
            </div>
            ${callout(html`The signature covers the canonical JSON of the whole report except the signature block. Verify it offline with the commands above, or with OpenSSL inside the exported bundle.`, { tone: "muted" })}`
          : html`<div class="not-assessed"><strong>UNSIGNED</strong> — this report carries no signature.</div>`,
      })}
    </div>`,
  );

  const sel = $("#rp-run", el);
  if (sel)
    sel.addEventListener("change", () => {
      setParam("run", sel.value);
      ctx.rerender();
    });

  mountTable($("#rp-contrib", el), {
    columns: [
      { key: "contributor", label: "Contributor", render: (c) => html`<a class="mono" href="#/contributors?c=${encodeURIComponent(c.contributor)}"><strong>${c.contributor}</strong></a>` },
      { key: "risk_score", label: "Risk", num: true, render: (c) => html`<span class="row" style="gap:10px;justify-content:flex-end">${riskGauge(c.risk_score, c.band, { size: 44, stroke: 6, label: "" })}<strong>${fmtScore(c.risk_score)}</strong></span>` },
      { key: "band", label: "Band", value: (c) => ({ low: 0, elevated: 1, high: 2 })[c.band] ?? 0, render: (c) => bandBadge(c.band) },
      { key: "disposition", label: "Disposition", value: (c) => DISPOSITION_RANK[c.disposition] ?? 0, render: (c) => dispositionBadge(c.disposition) },
      { key: "n_images", label: "Images", num: true, render: (c) => fmtNum(c.n_images) },
      { key: "flagged_images", label: "Flagged", num: true, render: (c) => fmtNum(c.flagged_images) },
      { key: "summary", label: "Summary", sortable: false, render: (c) => html`<span class="small">${c.summary}</span>` },
    ],
    rows: arr(report.contributors),
    initialSort: { key: "risk_score", dir: "desc" },
    compact: true,
    emptyText: "No contributors in this report.",
  });

  mountTable($("#rp-findings", el), {
    columns: [
      { key: "severity", label: "Severity", value: (f) => SEVERITY_RANK[f.severity] ?? 0, render: (f) => severityBadge(f.severity) },
      { key: "capability", label: "Area", render: (f) => humanize(f.capability) },
      { key: "title", label: "Finding", render: (f) => html`<div class="cell-title">${f.title}</div><div class="cell-sub mono">${f.detector}</div>` },
      { key: "disposition", label: "Disposition", value: (f) => DISPOSITION_RANK[f.disposition] ?? 0, render: (f) => dispositionBadge(f.disposition) },
      { key: "confidence", label: "Confidence", num: true, render: (f) => fmtNum(f.confidence, 2) },
      { key: "status", label: "Status", render: (f) => (f.status === "computed" ? html`<span class="faint small">computed</span>` : statusBadge(f.status)) },
    ],
    rows: arr(report.findings),
    filter: true,
    filterPlaceholder: "Filter findings…",
    onRowClick: (f) => ctx.openFinding(f),
    rowLabel: (f) => `Open finding ${f.title}`,
    initialSort: { key: "severity", dir: "desc" },
    maxHeight: 560,
    compact: true,
    emptyText: "No findings in this report.",
  });

  const tEl = $("#rp-tamper", el);
  if (tEl)
    mountTable(tEl, {
      columns: [
        { key: "title", label: "Test", render: (t) => html`<div class="cell-title">${t.title}</div><div class="cell-sub mono">${t.kind}</div>` },
        { key: "target_sequence", label: "Target", num: true, render: (t) => (t.target_sequence === null || t.target_sequence === undefined ? "—" : `#${t.target_sequence}`) },
        { key: "expected_failure", label: "Expected failure", render: (t) => html`<span class="mono small">${t.expected_failure}</span>` },
        {
          key: "detected",
          label: "Result",
          value: (t) => (t.detected ? 1 : 0),
          render: (t) =>
            t.kind === "none"
              ? t.verification?.valid
                ? badge("control passes", "accept")
                : badge("control fails", "quarantine")
              : t.detected
                ? badge("detected", "accept")
                : badge("not detected", "quarantine"),
        },
        { key: "reasons", label: "Reasons", sortable: false, render: (t) => (arr(t.detected_reasons).length ? html`<span class="small">${arr(t.detected_reasons).join("; ")}</span>` : "—") },
      ],
      rows: arr(report.tamper_tests),
      compact: true,
    });

  // live audit log with chain verification (falls back to the entries embedded in the report)
  const logEl = $("#rp-log", el);
  const logBadge = $("#rp-log-badge", el);
  let entries = arr(report.audit_log);
  let verified = null;
  let detail = "";
  let source = "embedded in the report";
  try {
    const log = await api.auditLog();
    entries = arr(log?.entries);
    verified = log?.verified;
    detail = log?.detail || "";
    source = "live audit log";
  } catch (_) {
    /* keep the report's embedded copy */
  }
  if (!ctx.isCurrent() || !document.contains(logEl)) return;
  setHTML(
    logBadge,
    verified === true
      ? badge("Chain verified", "accept", { size: "lg", title: detail })
      : verified === false
        ? badge("Chain INVALID", "quarantine", { size: "lg", title: detail })
        : badge("Not verified here", "muted", { size: "lg" }),
  );
  setHTML(logEl, html`${detail ? html`<p class="muted small">${detail}</p>` : ""}<p class="faint small">Source: ${source} · ${entries.length} entries · click an entry for its details and digests.</p><div id="rp-log-t"></div>`);
  mountTable($("#rp-log-t", logEl), {
    columns: [
      { key: "sequence", label: "Seq", num: true },
      { key: "timestamp", label: "Time", render: (e) => html`<span class="small">${fmtTime(e.timestamp)}</span>` },
      { key: "event", label: "Event", render: (e) => html`<span class="mono small">${e.event}</span>` },
      { key: "subject", label: "Subject", render: (e) => html`<span class="mono small">${e.subject}</span>` },
      { key: "entry_hash", label: "Entry hash", render: (e) => digest(e.entry_hash, { head: 8, tail: 4 }) },
      { key: "prev_hash", label: "Prev hash", render: (e) => digest(e.prev_hash, { head: 8, tail: 4 }) },
    ],
    rows: entries,
    onRowClick: (e) => auditEntryDrawer(e),
    rowLabel: (e) => `Open audit-log entry ${e.sequence}`,
    initialSort: { key: "sequence", dir: "asc" },
    maxHeight: 420,
    compact: true,
    emptyText: "The audit log is empty.",
  });
}

