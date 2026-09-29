// Page 3 — Contributor Evidence: per-contributor risk (gauge, attribution) and the evidence behind it.

import { html, setHTML, $, arr, obj } from "../util.js";
import { registerFindings } from "../state.js";
import { setParam } from "../router.js";
import { SEVERITY_RANK, fmtNum, fmtScore, fmtTime, fmtValue, humanize, COMPARATOR_SYMBOL, scenarioLabel } from "../format.js";
import { bandBadge, chip, dispositionBadge, severityBadge } from "../components/badge.js";
import { card, pageHead, callout } from "../components/card.js";
import { riskGauge } from "../components/riskGauge.js";
import { attributionBar } from "../components/attributionBar.js";
import { emptyState, loading } from "../components/emptyState.js";
import { sideBySide, imageSpec } from "../components/sideBySide.js";
import { contributorsOf } from "../components/evidence.js";
import { findingList } from "../components/findingCard.js";
import { mountTable } from "../components/dataTable.js";
import { imageIndexOf, patternClusterCard, duplicateClusterCard } from "../components/clusters.js";
import { patchGrid } from "../components/patchGrid.js";
import { registerView } from "../components/viewer.js";
import { thumb } from "../components/imageOverlay.js";
import { componentColor } from "../components/palette.js";

function contributorCard(c, selected) {
  return html`<button type="button" class="ccard" data-contrib="${c.contributor}" aria-pressed="${selected ? "true" : "false"}">
    <div class="c-top">
      ${riskGauge(c.risk_score, c.band, { size: 78 })}
      <div class="stack" style="gap:6px;min-width:0">
        <span class="c-name">${c.contributor}</span>
        <span class="row gap-4" style="gap:6px">${bandBadge(c.band)}</span>
        ${dispositionBadge(c.disposition)}
      </div>
    </div>
    <div class="c-meta">${fmtNum(c.n_images)} images · ${fmtNum(c.n_annotations)} annotations · ${fmtNum(c.flagged_images)} flagged</div>
    <div class="chips">${arr(c.formats).map((f) => chip(String(f).toUpperCase()))}${arr(c.batches).length ? chip(`${arr(c.batches).length} batch${arr(c.batches).length === 1 ? "" : "es"}`, { title: arr(c.batches).join(", ") }) : ""}</div>
  </button>`;
}

function statChips(stats) {
  const entries = Object.entries(obj(stats)).filter(([, v]) => v === null || ["number", "string", "boolean"].includes(typeof v));
  if (!entries.length) return "";
  const chipOf = ([k, v]) => html`<span class="chip" title="${k}">${humanize(k)} <b>${fmtValue(v)}</b></span>`;
  const first = entries.slice(0, 6);
  const rest = entries.slice(6);
  return html`<div class="chips">${first.map(chipOf)}</div>${
    rest.length ? html`<details class="more"><summary>All statistics (${entries.length})</summary><div class="chips">${rest.map(chipOf)}</div></details>` : ""
  }`;
}

function componentsDetail(c) {
  const comps = arr(c.components)
    .slice()
    .sort((a, b) => (b.points || 0) - (a.points || 0));
  if (!comps.length) return "";
  return html`<div class="stack">${comps.map(
    (k) => html`<div class="ev" style="border-left:4px solid ${componentColor(k.name)}">
      <div class="ev-head"><div class="ev-title">${k.label || k.name}</div><div class="num"><strong>${fmtScore(k.points)}</strong> <span class="faint small">pts</span></div></div>
      <p class="ev-desc">${k.summary || ""}</p>
      <div class="small muted">strength s = <strong style="color:var(--text)">${fmtNum(k.strength, 3)}</strong> · weight w = <strong style="color:var(--text)">${fmtNum(k.weight, 2)}</strong></div>
      ${statChips(k.stats)}
      ${arr(k.finding_ids).length
        ? html`<div class="chips">${arr(k.finding_ids).slice(0, 4).map((id) => html`<button type="button" class="chip mono" data-finding-id="${id}" title="Open finding">${id}</button>`)}${
            arr(k.finding_ids).length > 4 ? html`<span class="chip">+${arr(k.finding_ids).length - 4} more</span>` : ""
          }</div>`
        : ""}
    </div>`,
  )}</div>`;
}

function firstMeasure(f) {
  const m = arr(f.measurements).find((x) => x.threshold !== null && x.threshold !== undefined) || arr(f.measurements)[0];
  if (!m) return "—";
  const thr = m.threshold !== null && m.threshold !== undefined ? ` ${COMPARATOR_SYMBOL[m.comparator] || "vs"} ${fmtValue(m.threshold)}` : "";
  return html`<span class="mono small">${m.name}</span> <strong>${fmtValue(m.value)}</strong><span class="faint">${thr}</span>`;
}

function imageOfFinding(f, imageIndex) {
  for (const ev of arr(f.evidence)) {
    if (ev.kind === "image" && ev.data?.image_uri) return imageSpec(ev.data);
    if (ev.kind === "image_pair" && ev.data?.left?.image_uri) return imageSpec(ev.data.left);
  }
  const a = arr(f.assets).find((x) => x.kind === "image");
  if (a) {
    const iv = imageIndex.get(a.id);
    if (iv) return { uri: iv.uri, width: iv.width, height: iv.height, annotations: arr(iv.annotations) };
    if (a.uri) return { uri: a.uri };
  }
  return null;
}

async function crossRun(ctx, contributor, currentAudit) {
  const runs = arr(ctx.state.runs).filter((r) => r.status === "done" && r.dataset_audit_id);
  const clean = runs.find((r) => r.scenario === "clean");
  const attack = runs.find((r) => r.scenario === "attack");
  if (!clean || !attack) return null;
  const get = (r) => (r.dataset_audit_id === currentAudit.audit_id ? Promise.resolve(currentAudit) : ctx.load.audit(r.dataset_audit_id));
  const [a1, a2] = await Promise.all([get(clean), get(attack)]);
  const pick = (a) => arr(a?.contributors).find((c) => c.contributor === contributor) || null;
  return [
    { run: clean, c: pick(a1) },
    { run: attack, c: pick(a2) },
  ];
}

function crossRunCard(rows, contributor) {
  return card({
    title: "Same contributor across runs",
    sub: `${contributor}'s risk in the latest clean run and the latest attack run`,
    body: html`<div class="run-compare">${rows.map(
      ({ run, c }) => html`<div class="stat inset">
        <div class="row" style="gap:14px">
          ${c ? riskGauge(c.risk_score, c.band, { size: 70 }) : ""}
          <div class="stack" style="gap:4px">
            <span class="stat-label">${scenarioLabel(run)}</span>
            ${c ? html`<span class="row gap-8">${bandBadge(c.band)} ${dispositionBadge(c.disposition)}</span>` : html`<span class="muted">Contributor not present in this run.</span>`}
            <span class="small faint">${fmtTime(run.created_at, { seconds: false })}</span>
          </div>
        </div>
      </div>`,
    )}</div>`,
  });
}

function renderDetail(ctx, target, audit, c, imageIndex) {
  const findings = arr(audit.findings)
    .filter((f) => contributorsOf(f).includes(c.contributor))
    .sort((a, b) => (SEVERITY_RANK[b.severity] ?? 0) - (SEVERITY_RANK[a.severity] ?? 0));

  // suspicious samples: image_pair evidence of this contributor's findings
  const pairs = [];
  for (const f of findings) for (const ev of arr(f.evidence)) if (ev.kind === "image_pair") pairs.push({ f, ev });

  const clusters = arr(audit.pattern_clusters).filter((pc) => obj(pc.contributors)[c.contributor] > 0);
  const gridsFromFindings = [];
  if (!clusters.length) {
    const seen = new Set();
    for (const f of findings)
      for (const ev of arr(f.evidence))
        if (ev.kind === "patch_grid" && !seen.has(ev.data?.recovered_uri || ev.title)) {
          seen.add(ev.data?.recovered_uri || ev.title);
          gridsFromFindings.push({ f, ev });
        }
  }
  const labelFindings = findings.filter((f) => /label/i.test(f.detector));
  const dcs = arr(audit.duplicate_clusters).filter((dc) => obj(dc.contributors)[c.contributor] > 0);
  const oodFindings = findings.filter((f) => /ood|out.of.distribution/i.test(`${f.detector} ${arr(f.tags).join(" ")}`));

  setHTML(
    target,
    html`<div class="stack-lg">
      <div class="split">
        ${card({
          eyebrow: "Selected contributor",
          title: c.contributor,
          sub: c.summary,
          actions: html`${bandBadge(c.band, { size: "lg" })} ${dispositionBadge(c.disposition, { size: "lg" })}`,
          body: html`<div class="stack">
            <div class="row" style="gap:20px;align-items:center">
              ${riskGauge(c.risk_score, c.band, { size: 112, stroke: 11 })}
              <div class="stack" style="gap:6px">
                <div class="muted small">Risk = 100 · (1 − Π(1 − w·s)) over the components; points attribute the score to each component and sum to the risk.</div>
                <div class="small">confidence <strong>${fmtNum(c.confidence, 2)}</strong> · ${fmtNum(c.flagged_images)} of ${fmtNum(c.n_images)} images flagged</div>
              </div>
            </div>
            ${attributionBar(c.components, { total: c.risk_score })}
          </div>`,
        })}
        ${card({ title: "Risk components", sub: "What each component measured for this contributor", body: componentsDetail(c) || html`<span class="muted">No components reported.</span>` })}
      </div>
      <div id="cx-cross"></div>
      ${pairs.length
        ? card({
            title: "Suspicious samples, side by side",
            sub: "Given label and image evidence from this contributor's findings",
            body: html`<div class="pairs">${pairs.slice(0, 8).map(
              ({ f, ev }) => html`<div class="ev">
                <div class="ev-head"><div class="ev-title">${ev.title}</div>${severityBadge(f.severity)}</div>
                ${sideBySide({ left: imageSpec(ev.data?.left), right: imageSpec(ev.data?.right), caption: ev.data?.caption || ev.description || "", display: 240 })}
                <div><button type="button" class="btn btn-sm" data-finding-id="${f.id}">Open finding</button></div>
              </div>`,
            )}</div>${pairs.length > 8 ? html`<div class="muted small mt-8">${pairs.length - 8} more pairs are in the individual findings.</div>` : ""}`,
          })
        : ""}
      ${clusters.length
        ? html`<div class="stack">${clusters.map((pc) => patternClusterCard(pc, { imageIndex, contributor: c.contributor, patchLimit: 12 }))}</div>`
        : gridsFromFindings.length
          ? card({
              title: "Repeated visual evidence",
              body: html`<div class="stack">${gridsFromFindings.map(({ f, ev }) => html`<div class="ev"><div class="ev-head"><div class="ev-title">${ev.title}</div><button type="button" class="btn btn-sm" data-finding-id="${f.id}">Open finding</button></div>${patchGrid(ev.data, { contributor: c.contributor, imageIndex })}</div>`)}</div>`,
            })
          : ""}
      ${labelFindings.length ? card({ title: "Label conflicts", sub: "Cross-contributor label consistency findings (click a row for the evidence)", body: html`<div id="cx-labels"></div>` }) : ""}
      ${dcs.length
        ? html`<div class="stack">${card({ title: "Duplicate clusters", sub: `${dcs.length} cluster${dcs.length === 1 ? "" : "s"} include images from ${c.contributor}`, body: html`<div class="stack">${dcs.map((dc) => duplicateClusterCard(dc, { imageIndex, contributor: c.contributor }))}</div>` })}</div>`
        : ""}
      ${oodFindings.length
        ? card({
            title: "Out-of-distribution images",
            sub: "Images far from the declared reference distribution (calibrated threshold)",
            body: html`<div class="gallery" style="grid-template-columns:repeat(auto-fill,minmax(170px,1fr))">${oodFindings.map((f) => {
              const img = imageOfFinding(f, imageIndex);
              return html`<button type="button" class="gtile is-flagged" data-finding-id="${f.id}" aria-label="Open finding ${f.title}">
                ${thumb(img?.uri, { alt: "" })}
                <span class="small">${firstMeasure(f)}</span>
                <span class="gt-name" title="${f.title}">${f.title}</span>
              </button>`;
            })}</div>`,
          })
        : ""}
      ${card({ title: `All findings for ${c.contributor}`, sub: `${findings.length} finding${findings.length === 1 ? "" : "s"}`, body: findingList(findings, { limit: 10, empty: "No findings reference this contributor." }) })}
    </div>`,
  );

  const lt = $("#cx-labels", target);
  if (lt) {
    mountTable(lt, {
      columns: [
        {
          key: "img",
          label: "Image",
          sortable: false,
          render: (f) => {
            const img = imageOfFinding(f, imageIndex);
            if (!img?.uri) return "—";
            const key = registerView({ ...img, title: f.title, findingIds: [f.id] });
            return html`<button type="button" class="thumb-btn" data-view="${key}" aria-label="View image" style="width:64px">${thumb(img.uri, { alt: "" })}</button>`;
          },
        },
        { key: "title", label: "Finding", render: (f) => html`<div class="cell-title">${f.title}</div><div class="cell-sub mono">${f.detector}</div>` },
        { key: "severity", label: "Severity", value: (f) => SEVERITY_RANK[f.severity] ?? 0, render: (f) => severityBadge(f.severity) },
        { key: "m", label: "Key measurement", sortable: false, render: (f) => firstMeasure(f) },
        { key: "confidence", label: "Confidence", num: true, render: (f) => fmtNum(f.confidence, 2) },
      ],
      rows: labelFindings,
      onRowClick: (f) => ctx.openFinding(f),
      rowLabel: (f) => `Open finding ${f.title}`,
      compact: true,
    });
  }

  crossRun(ctx, c.contributor, audit)
    .then((rows) => {
      const slot = $("#cx-cross", target);
      if (rows && slot && ctx.isCurrent()) setHTML(slot, crossRunCard(rows, c.contributor));
    })
    .catch(() => {
      /* optional panel: runs from before a reset may have been evicted */
    });
}

export async function render(ctx) {
  const { el, state, params } = ctx;
  const auditId = params.get("audit") || state.run?.dataset_audit_id;
  if (!auditId) {
    setHTML(
      el,
      html`${pageHead({ step: 3, title: "Contributor Evidence" })}${emptyState({
        title: "No contributor results in the current run",
        message: "Run a scenario to score every contributor. The attack scenario shows how one poisoned source is singled out by evidence, not by name.",
      })}`,
    );
    return;
  }
  const audit = await ctx.load.audit(auditId);
  if (!ctx.isCurrent()) return;
  registerFindings(audit.findings, { page: "contributors" });
  const imageIndex = imageIndexOf(audit);
  const contribs = arr(audit.contributors)
    .slice()
    .sort((a, b) => (b.risk_score || 0) - (a.risk_score || 0));
  if (!contribs.length) {
    setHTML(el, html`${pageHead({ step: 3, title: "Contributor Evidence" })}${emptyState({ title: "The audit reports no contributors", scenario: null })}`);
    return;
  }
  let selected = contribs.find((c) => c.contributor === params.get("c")) || contribs[0];

  setHTML(
    el,
    html`<div class="stack-lg">
      ${pageHead({
        step: 3,
        title: "Contributor Evidence",
        lede: "Contributors ranked by risk. Every score is attributed to measurable components, and every component links to the findings and images behind it.",
        meta: html`<span>Audit ${audit.audit_id}</span><span>${contribs.length} contributors</span>`,
      })}
      <div class="contrib-cards" role="group" aria-label="Contributors sorted by risk" id="cx-cards">${contribs.map((c) => contributorCard(c, c === selected))}</div>
      ${callout(html`Scores are <strong>evidence-based suspicion</strong>: a high score means measurable anomalies are concentrated in this source relative to the others, which warrants review — it is not proof of intent.`, { tone: "muted" })}
      <div id="cx-detail">${loading()}</div>
    </div>`,
  );
  const detail = $("#cx-detail", el);
  const select = (id, focusCard = false) => {
    selected = contribs.find((c) => c.contributor === id) || selected;
    for (const b of el.querySelectorAll("[data-contrib]")) b.setAttribute("aria-pressed", b.getAttribute("data-contrib") === selected.contributor ? "true" : "false");
    setParam("c", selected.contributor);
    renderDetail(ctx, detail, audit, selected, imageIndex);
    if (focusCard) detail.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  $("#cx-cards", el).addEventListener("click", (ev) => {
    const b = ev.target instanceof Element ? ev.target.closest("[data-contrib]") : null;
    if (b) select(b.getAttribute("data-contrib"));
  });
  select(selected.contributor);
}

