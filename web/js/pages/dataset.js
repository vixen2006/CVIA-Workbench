// Page 2 — Dataset Audit (GET /api/audits/{run.dataset_audit_id}).

import { html, setHTML, $, arr, obj, uniq, debounce } from "../util.js";
import { registerFindings } from "../state.js";
import { setParam } from "../router.js";
import { SEVERITY_RANK, fmtNum, fmtSec, fmtTime, humanize } from "../format.js";
import { badge, chip, statusBadge } from "../components/badge.js";
import { card, pageHead } from "../components/card.js";
import { statTile } from "../components/statTile.js";
import { digest, codeBlock } from "../components/digest.js";
import { emptyState } from "../components/emptyState.js";
import { mountTable } from "../components/dataTable.js";
import { mountTabs } from "../components/tabs.js";
import { findingCard } from "../components/findingCard.js";
import { contributorsOf } from "../components/evidence.js";
import { imageIndexOf, patternClusterCard, duplicateClusterCard, auditImageView } from "../components/clusters.js";
import { thumb } from "../components/imageOverlay.js";
import { uploadForm, bindUpload, uploadLimitHint } from "../components/upload.js";
import { stepper } from "../components/stepper.js";
import { toast, toastError } from "../components/toast.js";
import { api, pollJob } from "../api.js";
import { navigate } from "../router.js";

function header(audit) {
  return pageHead({
    step: 2,
    title: "Dataset Audit",
    lede: "Each contribution is audited from its pixels, annotations and metadata. Contributors are compared with each other and with the declared clean reference; a source can never vouch for itself.",
    meta: html`<span>Audit ${digest(audit.audit_id, { head: 20, tail: 4 })}</span>
      <span>${audit.dataset?.name || "dataset"}</span>
      <span>${fmtTime(audit.created_at)}</span>
      <span>runtime ${fmtSec(audit.runtime_s)}</span>
      <span>manifest ${digest(audit.dataset?.manifest_sha256)}</span>`,
  });
}

function stats(audit) {
  const images = arr(audit.images);
  const flagged = images.filter((i) => arr(i.flags).length || arr(i.finding_ids).length).length;
  const pcs = arr(audit.pattern_clusters);
  const suspicious = pcs.filter((p) => p.suspicious).length;
  const dcs = arr(audit.duplicate_clusters);
  const ds = audit.dataset || {};
  return html`<div class="grid g-tiles">
    ${statTile({ label: "Images", value: fmtNum(ds.n_images), sub: `${arr(ds.contributors).length} contributors` })}
    ${statTile({ label: "Annotations", value: fmtNum(ds.n_annotations), sub: `${arr(ds.categories).length} classes` })}
    ${statTile({ label: "Findings", value: fmtNum(arr(audit.findings).length), sub: `${arr(audit.detectors).length} detector runs` })}
    ${statTile({ label: "Flagged images", value: images.length ? fmtNum(flagged) : "—", sub: images.length ? `of ${fmtNum(images.length)} listed` : "", tone: flagged ? "review" : "" })}
    ${statTile({ label: "Pattern clusters", value: fmtNum(pcs.length), sub: `${suspicious} suspicious`, tone: suspicious ? "quarantine" : "" })}
    ${statTile({ label: "Duplicate clusters", value: fmtNum(dcs.length), sub: `${dcs.filter((d) => d.label_conflict).length} with label conflicts` })}
    ${statTile({ label: "Candidate triggers", value: fmtNum(arr(audit.candidate_triggers).length), sub: "for model probing", tone: arr(audit.candidate_triggers).length ? "review" : "" })}
  </div>`;
}

function mapChips(m) {
  const entries = Object.entries(obj(m));
  if (!entries.length) return html`<span class="faint">—</span>`;
  return html`<span class="chips">${entries.map(
    ([raw, canon]) => html`<span class="chip map-chip" title="raw ${raw} → canonical ${canon}">${raw}<span class="arrow">→</span><b>${canon}</b></span>`,
  )}</span>`;
}

function mountSubmissions(el, audit) {
  mountTable(el, {
    columns: [
      { key: "contributor", label: "Contributor", render: (s) => html`<strong class="mono nowrap" title="${s.path || ""}">${s.contributor}</strong>` },
      { key: "format", label: "Format", render: (s) => chip((s.format || "").toUpperCase()) },
      { key: "n_images", label: "Images", num: true, render: (s) => fmtNum(s.n_images) },
      { key: "n_annotations", label: "Annotations", num: true, render: (s) => fmtNum(s.n_annotations) },
      { key: "category_map", label: "Class mapping (raw → canonical)", sortable: false, render: (s) => mapChips(s.category_map) },
      { key: "n_issues", label: "Issues", num: true, render: (s) => (s.n_issues ? badge(String(s.n_issues), "review") : html`<span class="faint">0</span>`) },
    ],
    rows: arr(audit.dataset?.submissions),
    emptyText: "No submissions listed.",
    compact: true,
  });
}

function mountDetectors(el, audit) {
  mountTable(el, {
    columns: [
      { key: "detector", label: "Detector", render: (d) => html`<span class="mono">${d.detector}</span> <span class="faint small">v${d.version}</span>` },
      { key: "status", label: "Status", render: (d) => statusBadge(d.status, d.notes) },
      { key: "runtime_s", label: "Runtime", num: true, render: (d) => fmtSec(d.runtime_s) },
      { key: "n_findings", label: "Findings", num: true, render: (d) => fmtNum(d.n_findings) },
      {
        key: "notes",
        label: "Notes / parameters",
        sortable: false,
        render: (d) => html`${d.notes ? html`<div class="small">${d.notes}</div>` : ""}${
          Object.keys(obj(d.parameters)).length
            ? html`<details class="more"><summary>parameters</summary>${codeBlock(JSON.stringify(d.parameters, null, 2))}</details>`
            : ""
        }`,
      },
    ],
    rows: arr(audit.detectors),
    emptyText: "No detector runs recorded.",
    compact: true,
  });
}

// ------------------------------------------------------------------------------------------ findings tab

function renderFindingsTab(panel, audit, params) {
  const findings = arr(audit.findings);
  const severities = uniq(findings.map((f) => f.severity)).sort((a, b) => (SEVERITY_RANK[b] ?? 0) - (SEVERITY_RANK[a] ?? 0));
  const detectors = uniq(findings.map((f) => f.detector)).sort();
  const contributors = uniq(findings.flatMap((f) => contributorsOf(f))).sort();
  const pre = { sev: params.get("severity") || "", det: params.get("detector") || "", con: params.get("contributor") || "" };
  setHTML(
    panel,
    html`<div class="filters" role="search">
        <div class="field"><label for="f-sev">Severity</label>
          <select class="input" id="f-sev"><option value="">All severities</option>${severities.map((s) => html`<option value="${s}" ${s === pre.sev ? html`selected` : ""}>${humanize(s)}</option>`)}</select></div>
        <div class="field"><label for="f-det">Detector</label>
          <select class="input" id="f-det"><option value="">All detectors</option>${detectors.map((d) => html`<option value="${d}" ${d === pre.det ? html`selected` : ""}>${d}</option>`)}</select></div>
        <div class="field"><label for="f-con">Contributor</label>
          <select class="input" id="f-con"><option value="">All contributors</option>${contributors.map((c) => html`<option value="${c}" ${c === pre.con ? html`selected` : ""}>${c}</option>`)}</select></div>
        <div class="field search"><label for="f-q">Search</label>
          <input class="input" id="f-q" type="search" placeholder="Title, reason, detector, asset…"/></div>
        <span class="table-count" id="f-count" aria-live="polite"></span>
      </div>
      <div class="findings-grid" id="f-list"></div>`,
  );
  const list = $("#f-list", panel);
  const apply = () => {
    const sev = $("#f-sev", panel).value;
    const det = $("#f-det", panel).value;
    const con = $("#f-con", panel).value;
    const q = $("#f-q", panel).value.trim().toLowerCase();
    const out = findings.filter((f) => {
      if (sev && f.severity !== sev) return false;
      if (det && f.detector !== det) return false;
      if (con && !contributorsOf(f).includes(con)) return false;
      if (q) {
        const hay = `${f.title} ${f.reason} ${f.detector} ${f.id} ${arr(f.assets).map((a) => `${a.id} ${a.label || ""}`).join(" ")} ${arr(f.tags).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    $("#f-count", panel).textContent = `${out.length} of ${findings.length} findings`;
    setHTML(
      list,
      out.length
        ? html`${out.map(findingCard)}`
        : html`<div class="muted" style="grid-column:1/-1">${findings.length ? "No findings match the filters." : "The audit produced no findings."}</div>`,
    );
  };
  for (const id of ["#f-sev", "#f-det", "#f-con"]) $(id, panel).addEventListener("change", apply);
  $("#f-q", panel).addEventListener("input", debounce(apply, 120));
  apply();
}

// ------------------------------------------------------------------------------------------ gallery tab

function renderGalleryTab(panel, audit) {
  const images = arr(audit.images);
  if (!images.length) {
    setHTML(panel, html`<div class="muted">The audit result lists no images.</div>`);
    return;
  }
  const contributors = uniq(images.map((i) => i.contributor)).sort();
  const flags = uniq(images.flatMap((i) => arr(i.flags))).sort();
  const anyFlagged = images.some((i) => arr(i.flags).length || arr(i.finding_ids).length);
  setHTML(
    panel,
    html`<div class="filters">
        <div class="field"><label for="g-con">Contributor</label>
          <select class="input" id="g-con"><option value="">All contributors</option>${contributors.map((c) => html`<option value="${c}">${c}</option>`)}</select></div>
        <div class="field"><label for="g-flag">Flag</label>
          <select class="input" id="g-flag"><option value="">Any</option>${flags.map((f) => html`<option value="${f}">${humanize(f)}</option>`)}</select></div>
        <label class="checkbox" style="margin-bottom:8px"><input type="checkbox" id="g-only" ${anyFlagged ? html`checked` : ""}/> Flagged images only</label>
        <span class="table-count" id="g-count" aria-live="polite"></span>
      </div>
      <div class="gallery" id="g-grid"></div>
      <div class="row mt-16" style="justify-content:center"><button type="button" class="btn" id="g-more" hidden>Show more</button></div>`,
  );
  let limit = 96;
  const grid = $("#g-grid", panel);
  const more = $("#g-more", panel);
  const apply = () => {
    const con = $("#g-con", panel).value;
    const flag = $("#g-flag", panel).value;
    const only = $("#g-only", panel).checked;
    const out = images.filter(
      (i) =>
        (!con || i.contributor === con) &&
        (!flag || arr(i.flags).includes(flag)) &&
        (!only || arr(i.flags).length || arr(i.finding_ids).length),
    );
    $("#g-count", panel).textContent = `${Math.min(limit, out.length)} of ${out.length} images shown`;
    setHTML(
      grid,
      out.length
        ? html`${out.slice(0, limit).map((iv) => {
            const key = auditImageView(iv);
            const flagged = arr(iv.flags).length || arr(iv.finding_ids).length;
            return html`<button type="button" class="gtile ${flagged ? "is-flagged" : ""}" data-view="${key}" aria-label="Open ${iv.file_name || iv.image_id}">
              ${thumb(iv.uri, { alt: "" })}
              <span class="row-between small"><strong class="mono">${iv.contributor}</strong><span class="faint">${arr(iv.annotations).length} boxes</span></span>
              <span class="gt-name" title="${iv.image_id}">${iv.file_name || iv.image_id}</span>
              ${arr(iv.flags).length ? html`<span class="gt-flags">${arr(iv.flags).slice(0, 3).map((f) => chip(humanize(f), { tone: "review" }))}</span>` : ""}
            </button>`;
          })}`
        : html`<div class="muted" style="grid-column:1/-1">No images match the filters.</div>`,
    );
    more.hidden = out.length <= limit;
  };
  for (const id of ["#g-con", "#g-flag", "#g-only"]) $(id, panel).addEventListener("change", () => {
    limit = 96;
    apply();
  });
  more.addEventListener("click", () => {
    limit += 96;
    apply();
  });
  apply();
}

// ------------------------------------------------------------------------------------------ upload

function uploadCard() {
  return card({
    title: "Audit your own collection",
    sub: "A .zip of COCO or YOLO submissions (one folder per contributor); audited against the bundled declared reference",
    body: uploadForm({
      id: "ds-up",
      accept: ".zip,application/zip",
      label: "Collection archive (.zip)",
      button: "Upload and audit",
      hint: uploadLimitHint(),
      extra: html`<div class="field"><label for="ds-up-name">Name (optional)</label><input class="input" id="ds-up-name" type="text" maxlength="80" placeholder="e.g. contractor delivery 14-Oct"/></div>`,
    }),
  });
}

function bindUploadCard(root) {
  bindUpload(root, "ds-up", async (file, form) => {
    const status = form.querySelector("[data-upload-status]");
    try {
      const job = await api.uploadAudit(file, $("#ds-up-name", form)?.value?.trim() || "");
      const final = await pollJob(job, { onUpdate: (j) => document.contains(status) && setHTML(status, stepper(j.steps, { label: "Audit steps" })) });
      if (final.status === "done" && final.result?.audit_id) {
        toast("The uploaded collection has been audited.", { title: "Audit complete", tone: "accept" });
        navigate("dataset", { audit: final.result.audit_id });
      } else if (final.status === "error") {
        toast(final.error || "The audit job failed.", { title: "Audit failed", tone: "quarantine", timeout: 9000 });
      }
    } catch (err) {
      toastError(err, "Upload failed");
    }
  });
}

// ------------------------------------------------------------------------------------------ page

export async function render(ctx) {
  const { el, state, params } = ctx;
  const auditId = params.get("audit") || state.run?.dataset_audit_id;
  if (!auditId) {
    setHTML(
      el,
      html`<div class="stack-lg">${pageHead({ step: 2, title: "Dataset Audit" })}${emptyState({
        title: "No dataset audit in the current run",
        message: "Run a scenario from the top bar. The audit examines every contributor's images and annotations and explains each finding with measurements and evidence.",
      })}${uploadCard()}</div>`,
    );
    bindUploadCard(el);
    return;
  }
  const audit = await ctx.load.audit(auditId);
  if (!ctx.isCurrent()) return;
  registerFindings(audit.findings, { page: "dataset" });
  const imageIndex = imageIndexOf(audit);
  const pcs = arr(audit.pattern_clusters)
    .slice()
    .sort((a, b) => Number(b.suspicious) - Number(a.suspicious) || (b.suspicion || 0) - (a.suspicion || 0));
  const dcs = arr(audit.duplicate_clusters)
    .slice()
    .sort((a, b) => Number(b.label_conflict) - Number(a.label_conflict) || arr(b.members).length - arr(a.members).length);

  setHTML(
    el,
    html`<div class="stack-lg">
      ${header(audit)}
      ${stats(audit)}
      <div class="split">
        ${card({ title: "Submissions", sub: "Per-contributor format, size and class mapping onto the canonical categories", body: html`<div id="ds-subs"></div>` })}
        <div class="stack">
          ${card({
            title: "Declared clean reference",
            sub: "Used to calibrate the out-of-distribution threshold",
            body: audit.reference
              ? html`<div class="row-between"><strong>${audit.reference.name}</strong><span>${fmtNum(audit.reference.n_images)} images</span></div><div class="mt-8">${digest(audit.reference.manifest_sha256, { label: "manifest" })}</div>`
              : html`<span class="muted">No reference set was supplied; out-of-distribution checks compare each contributor with the pooled data of the others.</span>`,
          })}
          ${card({
            title: "Candidate triggers",
            sub: "Patterns recovered from the data and handed to the model probe",
            body: arr(audit.candidate_triggers).length
              ? html`<div class="stack" style="gap:10px">${arr(audit.candidate_triggers).map(
                  (t) => html`<div class="row" style="gap:14px;align-items:center">
                    <div class="recovered-frame" style="padding:6px">${thumb(t.uri, { alt: "recovered trigger", pixelated: true, cls: "trig-thumb" })}</div>
                    <div class="stack" style="gap:3px"><strong class="mono">${t.trigger_id}</strong>
                      <span class="small muted">${arr(t.size).join("×")} px · ${humanize(t.placement)}${t.target_label ? ` · associated label “${t.target_label}”` : ""}</span>
                      <span class="small">${digest(t.pixels_sha256, { label: "pixels" })}</span></div>
                  </div>`,
                )}</div>`
              : html`<span class="muted">No candidate trigger was recovered.</span>`,
          })}
        </div>
      </div>
      ${card({ title: "Detector runs", sub: "Each detector reports its status, runtime, findings and parameters", body: html`<div id="ds-dets"></div>` })}
      <section class="card"><div class="card-body" id="ds-tabs"></div></section>
      ${uploadCard()}
    </div>`,
  );
  bindUploadCard(el);
  mountSubmissions($("#ds-subs", el), audit);
  mountDetectors($("#ds-dets", el), audit);
  mountTabs(
    $("#ds-tabs", el),
    [
      { id: "findings", label: "Findings", count: arr(audit.findings).length },
      { id: "patterns", label: "Repeated patterns", count: pcs.length },
      { id: "duplicates", label: "Duplicate clusters", count: dcs.length },
      { id: "gallery", label: "Image gallery", count: arr(audit.images).length },
    ],
    {
      active: params.get("tab") || "findings",
      onChange: (id, panel) => {
        setParam("tab", id === "findings" ? null : id);
        if (id === "findings") renderFindingsTab(panel, audit, params);
        else if (id === "gallery") renderGalleryTab(panel, audit);
        else if (id === "patterns")
          setHTML(
            panel,
            pcs.length
              ? html`<div class="stack">${pcs.map((pc) => patternClusterCard(pc, { imageIndex }))}</div>`
              : html`<div class="muted">No repeated-pattern clusters were found (pattern mining is reported in the detector runs above).</div>`,
          );
        else if (id === "duplicates")
          setHTML(
            panel,
            dcs.length
              ? html`<div class="stack">${dcs.map((dc) => duplicateClusterCard(dc, { imageIndex }))}</div>`
              : html`<div class="muted">No duplicate clusters were found.</div>`,
          );
      },
    },
  );
}
