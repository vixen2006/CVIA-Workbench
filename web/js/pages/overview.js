// Page 1 — Overview: mission, capability status of the latest run, pipeline diagram, run summary, environment.

import { html, setHTML, arr, obj, isNum, $ } from "../util.js";
import { ApiError } from "../api.js";
import { registerFindings } from "../state.js";
import { BAND_TONE, SEVERITIES, shortHash, fmtNum, fmtScore, fmtSec, fmtTime, humanize, scenarioLabel, DISPOSITION_LABEL, STATUS_LABEL } from "../format.js";
import { badge, dispositionBadge, bandBadge, statusBadge } from "../components/badge.js";
import { card, kv } from "../components/card.js";
import { digest } from "../components/digest.js";
import { icons } from "../components/icons.js";
import { emptyState } from "../components/emptyState.js";
import { TONE_COLOR } from "../components/palette.js";
import { mountOrb } from "../components/orb.js";

const CAPS = [
  {
    id: "dataset",
    section: "dataset",
    page: "dataset",
    title: "Dataset integrity",
    icon: icons.database,
    text: "Structural validation, exact and near duplicates, cross-contributor label consistency, out-of-distribution images and repeated trigger-like patterns, aggregated into per-contributor risk.",
  },
  {
    id: "model",
    section: "model",
    page: "model",
    title: "Model integrity",
    icon: icons.cpu,
    text: "Artifact identity against the approved registry, interface and graph checks, parameter diff, behavioural fingerprint on a fixed battery and a probe with the trigger recovered from the data.",
  },
  {
    id: "provenance",
    section: "provenance",
    page: "inference",
    title: "Inference provenance",
    icon: icons.signature,
    text: "Each inference is an Ed25519-signed, hash-chained record. Verification detects altered outputs, swapped models, changed configurations, replays and deleted records.",
  },
  {
    id: "shift",
    section: "shift",
    page: "shift",
    title: "Distribution shift",
    icon: icons.waves,
    text: "Calibrated MMD test of incoming batches against a declared clean reference, with interpretable drift attribution and separate manipulation indicators.",
  },
  {
    id: "assurance",
    section: null,
    page: "report",
    title: "Analyst assurance",
    icon: icons.report,
    text: "A signed assurance report with dispositions, evidence, coverage and limitations, plus reproduction commands; every step is recorded in a signed audit-log chain.",
  },
];

const dispTone = (d) => (d === "accept" || d === "review" || d === "quarantine" ? d : "muted");

function metricsLine(km) {
  const entries = Object.entries(obj(km))
    .filter(([, v]) => v === null || ["number", "string", "boolean"].includes(typeof v))
    .slice(0, 3);
  if (!entries.length) return "";
  return html`<div class="chips">${entries.map(
    ([k, v]) =>
      html`<span class="chip" title="${k}: ${String(v)}">${humanize(k)} <b>${typeof v === "number" ? fmtNum(v) : typeof v === "string" && /^[0-9a-f]{40,}$/i.test(v) ? shortHash(v, 8, 4) : String(v)}</b></span>`,
  )}</div>`;
}

function capStatus(cap, run, report) {
  if (!run) return html`<span class="faint">Not yet run.</span>`;
  if (cap.id === "assurance") {
    if (!report) return run.report_id ? html`<span>Report ${run.report_id} generated.</span>` : html`<span class="faint">No report in this run.</span>`;
    return html`<div class="row gap-8">${dispositionBadge(report.overall_disposition)} ${report.signature ? badge("Signed", "accent", { title: `Ed25519 · key ${report.signature.key_id}` }) : badge("Unsigned", "review")}</div>
      <span>${arr(report.findings).length} findings · ${arr(report.audit_log).length} audit-log entries</span>`;
  }
  const sec = report?.sections?.[cap.section];
  if (!sec) {
    const has = cap.id === "dataset" ? run.dataset_audit_id : cap.id === "model" ? run.model_comparison_id : cap.id === "provenance" ? run.provenance_log_id : arr(run.shift_ids).length;
    return has ? html`<span>Results available — open the page for details.</span>` : html`<span class="faint">Not part of this run.</span>`;
  }
  return html`<div class="row gap-8">
      ${sec.status === "computed" ? dispositionBadge(sec.disposition) : statusBadge(sec.status, sec.not_assessed_reason || "")}
    </div>
    <span style="display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden">${sec.status === "computed" ? sec.summary : sec.not_assessed_reason || sec.summary}</span>
    ${sec.status === "computed" ? metricsLine(sec.key_metrics) : ""}`;
}

function nodeClass(section) {
  if (!section) return "";
  if (section.status !== "computed") return "na";
  return section.disposition === "accept" ? "ready" : section.disposition || "";
}

function pipeline(run, report) {
  const s = report?.sections || {};
  const nodes = [
    { t: "Contributors", sub: "COCO / YOLO submissions", cls: run ? "ready" : "", st: run ? "loaded" : "—" },
    { t: "Dataset audit", sub: "per-contributor risk", cls: nodeClass(s.dataset), st: s.dataset ? (s.dataset.status === "computed" ? DISPOSITION_LABEL[s.dataset.disposition] : STATUS_LABEL[s.dataset.status]) : run?.dataset_audit_id ? "done" : "—" },
    { t: "Model checks", sub: "identity · behaviour", cls: nodeClass(s.model), st: s.model ? (s.model.status === "computed" ? DISPOSITION_LABEL[s.model.disposition] : STATUS_LABEL[s.model.status]) : run?.model_comparison_id ? "done" : "—" },
    { t: "Signed inference", sub: "Ed25519 · hash chain", cls: nodeClass(s.provenance), st: s.provenance ? (s.provenance.status === "computed" ? DISPOSITION_LABEL[s.provenance.disposition] : STATUS_LABEL[s.provenance.status]) : run?.provenance_log_id ? "done" : "—" },
    { t: "Shift", sub: "calibrated MMD", cls: nodeClass(s.shift), st: s.shift ? (s.shift.status === "computed" ? DISPOSITION_LABEL[s.shift.disposition] : STATUS_LABEL[s.shift.status]) : arr(run?.shift_ids).length ? "done" : "—" },
    { t: "Assurance report", sub: "signed · reproducible", cls: report ? (report.overall_disposition === "accept" ? "ready" : report.overall_disposition) : "", st: report ? DISPOSITION_LABEL[report.overall_disposition] : run?.report_id ? "done" : "—" },
  ];
  const W = 1200;
  const nw = 168;
  const gap = (W - nodes.length * nw) / (nodes.length - 1);
  const y = 18;
  const h = 92;
  return html`<svg viewBox="0 0 ${W} 130" role="img" aria-label="Assurance pipeline: ${nodes.map((n) => `${n.t} (${n.st})`).join(", ")}">
    ${nodes.map((n, i) => {
      const x = i * (nw + gap);
      const arrow =
        i < nodes.length - 1
          ? html`<path class="p-arrow" d="M${x + nw + 4} ${y + h / 2} H${x + nw + gap - 10}"/><path class="p-arrow-head" d="M${x + nw + gap - 10} ${y + h / 2 - 5} l8 5 -8 5z"/>`
          : "";
      const stColor = n.cls === "ready" ? "var(--fg-accept)" : n.cls === "review" ? "var(--fg-review)" : n.cls === "quarantine" ? "var(--fg-quarantine)" : "var(--muted)";
      return html`<g class="p-node ${n.cls}">
        <rect x="${x}" y="${y}" width="${nw}" height="${h}" rx="12" stroke-width="2"/>
        <text class="p-num" x="${x + 14}" y="${y + 24}">${String(i + 1).padStart(2, "0")}</text>
        <text class="p-title" x="${x + 14}" y="${y + 46}">${n.t}</text>
        <text class="p-sub" x="${x + 14}" y="${y + 64}">${n.sub}</text>
        <text class="p-sub" x="${x + 14}" y="${y + 82}" style="fill:${stColor};font-weight:700">${n.st}</text>
      </g>${arrow}`;
    })}
  </svg>`;
}

function contributorBars(contribs) {
  const list = arr(contribs)
    .slice()
    .sort((a, b) => (b?.risk_score || 0) - (a?.risk_score || 0));
  if (!list.length) return html`<div class="muted small">No contributor risk in this run.</div>`;
  return html`<div class="minibars">${list.map(
    (c) => html`<a class="minibar" href="#/contributors?c=${encodeURIComponent(c.contributor)}" style="text-decoration:none;color:inherit">
      <span class="name">${c.contributor}</span>
      <div class="bar"><span style="width:${isNum(c.risk_score) ? Math.min(100, c.risk_score).toFixed(1) : 0}%;background:${TONE_COLOR[BAND_TONE[c.band]] || "var(--faint)"}"></span></div>
      <span class="num right"><strong>${fmtScore(c.risk_score)}</strong></span>
      ${bandBadge(c.band)}
    </a>`,
  )}</div>`;
}

function severityCounts(counts) {
  const c = obj(counts);
  return html`<div class="sev-counts">${SEVERITIES.map(
    (s) => html`<div class="sev-count sev-${s}"><div class="n">${isNum(c[s]) ? fmtNum(c[s]) : "—"}</div><div class="l">${s}</div></div>`,
  )}</div>`;
}

export async function render(ctx) {
  const { el, state } = ctx;
  const run = state.run;
  let report = null;
  let audit = null;
  let reportError = null;
  if (run) {
    try {
      report = await ctx.load.report(run.run_id);
      registerFindings(report?.findings, { page: "report" });
    } catch (err) {
      reportError = err;
      if (run.dataset_audit_id) {
        try {
          audit = await ctx.load.audit(run.dataset_audit_id);
          registerFindings(audit?.findings, { page: "dataset" });
        } catch (_) {
          audit = null;
        }
      }
    }
  }
  if (!ctx.isCurrent()) return;

  const meta = state.meta || {};
  const health = state.health || {};
  const capsById = new Map(arr(meta.capabilities).map((c) => [c?.id, c]));
  const scenarios = arr(meta.scenarios);

  const verdict = report?.overall_disposition || run?.overall_disposition || null;
  const hero = html`<section class="hero">
    <div>
      <div class="eyebrow">Step 1 of 7 · Overview</div>
      <h1 id="page-title" tabindex="-1"><span class="wordmark">CVIA</span>Trustworthy integrity assurance for multi-contributor CV pipelines</h1>
      <p class="mission">CVIA Workbench audits contributed datasets, supplied models and signed inference outputs with one evidence-based framework: every finding states what was measured, the value, the threshold and why it matters — and anything that cannot be assessed is reported as <strong>not assessed</strong>, never guessed.</p>
    </div>
    <div class="hero-orb" id="hero-orb">
      <span class="orb-wordmark" aria-hidden="true">CVIA</span>
      ${run ? html`<span class="orb-label">${DISPOSITION_LABEL[verdict] || "latest run"}</span>` : html`<span class="orb-label">no run yet</span>`}
    </div>
  </section>`;

  const capCards = html`<div class="grid g5">${CAPS.map((cap) => {
    const m = capsById.get(cap.id);
    return html`<a class="cap-card" href="#/${cap.page}">
      <div class="row gap-8"><span class="cap-ico">${cap.icon()}</span><h3>${m?.title || cap.title}</h3></div>
      <p>${m?.description || cap.text}</p>
      <div class="cap-status">${capStatus(cap, run, report)}</div>
    </a>`;
  })}</div>`;

  const pipe = card({
    title: "Assurance pipeline",
    sub: run ? `Status of each stage in the latest run (${scenarioLabel(run)})` : "Each stage lights up once a scenario has been run",
    body: html`<div class="pipeline">${pipeline(run, report)}</div>`,
  });

  let summary;
  if (!run) {
    summary = emptyState({
      title: "No scenario has been run yet",
      message:
        "The clean scenario is a baseline that contains only benign defects. The attack scenario injects a poisoned contributor, a modified model update, records signed by an unapproved model and manipulated incoming batches — then see what the workbench finds from the data alone.",
    });
  } else {
    const contribs = report?.contributors || audit?.contributors || [];
    summary = html`<div class="split">
      ${card({
        title: "Latest run summary",
        sub: `${scenarioLabel(run)} · ${fmtTime(run.created_at)}`,
        actions: html`<a class="btn btn-sm" href="#/report">Open report ${icons.arrowRight()}</a>`,
        body: html`<div class="stack">
          <div class="row gap-8">${dispositionBadge(report?.overall_disposition || run.overall_disposition, { size: "lg" })}
            ${run.status !== "done" ? badge(humanize(run.status), run.status === "error" ? "quarantine" : "accent") : ""}</div>
          <p style="font-size:17px;margin:0;font-weight:600">${report?.headline || run.headline || "No headline recorded."}</p>
          ${arr(report?.key_points).length ? html`<ul class="bullets">${arr(report.key_points).slice(0, 4).map((p) => html`<li>${p}</li>`)}</ul>` : ""}
          ${reportError && !(reportError instanceof ApiError && reportError.status === 404)
            ? html`<div class="muted small">Report not available: ${reportError.message}</div>`
            : ""}
          ${report ? html`<div><div class="field-label mb-8">Findings by severity</div>${severityCounts(report.severity_counts)}</div>` : ""}
          ${kv([
            ["Run id", digest(run.run_id, { head: 18, tail: 4 })],
            ["Scenario", scenarioLabel(run)],
            ["Runtime", fmtSec(run.runtime_s)],
          ])}
        </div>`,
      })}
      ${card({
        title: "Contributor risk",
        sub: "0–100 risk per contributor, from the dataset audit",
        actions: html`<a class="btn btn-sm" href="#/contributors">Evidence ${icons.arrowRight()}</a>`,
        body: contributorBars(contribs),
      })}
    </div>`;
  }

  const assets = health.assets;
  const env = card({
    title: "Environment",
    sub: "Reported by the workbench API",
    body: kv([
      ["Mode", meta.mode ? html`${meta.mode === "public" ? badge("Public demo", "review") : badge("Local", "accent")}` : "—"],
      ["Offline", meta.offline === true ? "Yes — no network resources are used at runtime" : meta.offline === false ? "No" : "—"],
      ["Signing key", meta.public_key?.key_id ? digest(meta.public_key.key_id, { head: 16, tail: 0 }) : "—"],
      [
        "Asset manifest",
        !health.status
          ? "—"
          : !assets
            ? html`${badge("verifying", "muted")}`
            : html`${assets.ok ? badge("verified", "accept") : badge("mismatch", "quarantine")} ${isNum(assets.checked) ? html`<span class="muted small">${fmtNum(assets.checked)} files</span>` : ""} ${assets.digest ? digest(assets.digest) : ""}`,
      ],
      ["Tool", meta.tool ? `${meta.tool.name || "cvia"} ${meta.tool.version || ""}` : "—"],
      ["PyTorch adapter", meta.torch ? `${meta.torch.installed ? "installed" : "not installed"} · ${meta.torch.allowed ? "allowed" : "disabled"}` : "—"],
      ["Reference set", meta.reference ? html`${meta.reference.name} · ${fmtNum(meta.reference.n_images)} images` : "—"],
    ]),
  });

  const scen = scenarios.length
    ? card({
        title: "Demo scenarios",
        sub: "Bundled synthetic data; which contributor is attacked is decided by the seed, never hard-coded into the detectors",
        body: html`<div class="stack">${scenarios.map(
          (s) => html`<div class="row-between" style="align-items:flex-start;gap:16px">
            <div style="flex:1;min-width:240px"><strong>${s.title || s.id}</strong><div class="muted small">${s.description || ""}</div></div>
            <button type="button" class="btn ${s.id === "attack" ? "btn-attack" : ""}" data-run-scenario="${s.id}">${icons.play()} Run</button>
          </div>`,
        )}</div>`,
      })
    : "";

  setHTML(
    el,
    html`<div class="stack-lg">
      ${hero}
      ${capCards}
      ${pipe}
      ${summary}
      <div class="grid g2">${env}${scen}</div>
    </div>`,
  );
  const orbHost = $("#hero-orb", el);
  if (orbHost) {
    const orb = mountOrb(orbHost, { tone: dispTone(verdict) });
    if (verdict && verdict !== "accept") orb.pulse();
  }
}
