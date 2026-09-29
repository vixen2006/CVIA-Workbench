// Page 4 — Model Comparison: identity, interface/graph, parameter diff, behavioural fingerprint and a probe
// with the trigger recovered by the dataset audit (GET /api/models, POST /api/models/compare, GET /api/comparisons/{id}).

import { html, setHTML, $, arr, isNum } from "../util.js";
import { api, pollJob, urls } from "../api.js";
import { state, update, registerFindings, invalidate } from "../state.js";
import { uploadForm, bindUpload, uploadLimitHint } from "../components/upload.js";
import { setParam } from "../router.js";
import { ACCESS_LABEL, MODEL_VERDICT, fmtBytes, fmtNum, fmtPct, fmtSec, fmtTime, humanize } from "../format.js";
import { accessChip, approvedChip, badge, chip, outcomeBadge, statusBadge } from "../components/badge.js";
import { banner, callout, card, kv, pageHead } from "../components/card.js";
import { digest } from "../components/digest.js";
import { emptyState, errorState, loading } from "../components/emptyState.js";
import { mountTable } from "../components/dataTable.js";
import { stepper } from "../components/stepper.js";
import { rateBars } from "../components/rateBars.js";
import { recoveredPattern } from "../components/patchGrid.js";
import { imageOverlay, thumb } from "../components/imageOverlay.js";
import { detectionList } from "../components/detections.js";
import { registerView } from "../components/viewer.js";
import { findingList } from "../components/findingCard.js";
import { icons } from "../components/icons.js";
import { toast, toastError } from "../components/toast.js";

const ACCESS = [
  { id: "white_box", text: "Graph and weights are readable: artifact identity, interface, graph structure, per-tensor parameter diff, behavioural fingerprint and trigger probe." },
  { id: "black_box", text: "Query access only (run inputs, observe outputs): behaviour is fingerprinted and probed; weight-level checks are reported as not assessed." },
  { id: "artifact", text: "The model file bytes only: SHA-256 identity and container metadata. Behaviour cannot be assessed at this access level." },
];

function modelOption(m, selectedId) {
  const label = `${m.name}${m.version ? ` v${m.version}` : ""} — ${m.model_id}${m.approved ? " (approved)" : ""}`;
  return html`<option value="${m.model_id}" ${m.model_id === selectedId ? html`selected` : ""}>${label}</option>`;
}

function checkFor(cmp, pattern) {
  return arr(cmp?.checks).find((c) => pattern.test(c.check_id) || pattern.test(c.title || ""));
}

function notAssessedBlock(check, fallback) {
  if (check && check.status !== "computed") {
    return html`<div class="not-assessed"><strong>${check.status === "error" ? "ERROR" : "NOT ASSESSED"}</strong> — ${check.not_assessed_reason || check.summary || fallback}</div>`;
  }
  return html`<div class="not-assessed"><strong>NOT ASSESSED</strong> — ${fallback}</div>`;
}

// ------------------------------------------------------------------------------------------ result sections

function modelCard(m, role) {
  return html`<section class="card inset">
    <div class="card-head"><div><div class="card-eyebrow">${role}</div><h2 class="h-card">${m?.name || "—"}${m?.version ? html` <span class="faint">v${m.version}</span>` : ""}</h2>
      <div class="sub mono">${m?.model_id || ""}</div></div>${approvedChip(!!m?.approved)}</div>
    <div class="card-body">${kv([
      ["SHA-256", digest(m?.sha256, { full: true })],
      ["Format", m?.format ? chip(String(m.format).toUpperCase()) : "—"],
      ["Size", fmtBytes(m?.size_bytes)],
      ["Parameters", isNum(m?.param_count) ? fmtNum(m.param_count) : "—"],
      ["Declared access", m?.access_level ? ACCESS_LABEL[m.access_level] || humanize(m.access_level) : "—"],
      ["Source", m?.source ? humanize(m.source) : "—"],
      m?.description ? ["Description", m.description] : null,
    ])}</div>
  </section>`;
}

function identityPanel(cmp) {
  const same = cmp.reference?.sha256 && cmp.reference.sha256 === cmp.candidate?.sha256;
  const tone = same ? "--b: var(--accept); --bf: var(--fg-accept)" : "--b: var(--quarantine); --bf: var(--fg-quarantine)";
  return html`<div class="identity">
    ${modelCard(cmp.reference, "Reference (approved baseline)")}
    <div class="id-mid" style="${tone}">
      <div class="id-sym" aria-hidden="true">${same ? "=" : "≠"}</div>
      <strong style="color:var(--bf)">${same ? "SHA-256 identical" : "SHA-256 differs"}</strong>
      <span>${same ? "same artifact bytes" : "different artifact bytes"}</span>
    </div>
    ${modelCard(cmp.candidate, "Candidate (under review)")}
  </div>`;
}

function establishes(cmp) {
  return html`<div class="estab">
    ${card({
      title: "What this establishes",
      body: arr(cmp.establishes).length
        ? html`<ul class="yes">${arr(cmp.establishes).map((t) => html`<li>${icons.check()}<span>${t}</span></li>`)}</ul>`
        : html`<span class="muted">Nothing reported.</span>`,
    })}
    ${card({
      title: "What this does NOT establish",
      body: arr(cmp.does_not_establish).length
        ? html`<ul class="no">${arr(cmp.does_not_establish).map((t) => html`<li>${icons.alert()}<span>${t}</span></li>`)}</ul>`
        : html`<span class="muted">Nothing reported.</span>`,
    })}
  </div>`;
}

function fingerprintSection(cmp) {
  const fp = cmp.fingerprint;
  if (!fp) return card({ title: "Behavioural fingerprint", body: notAssessedBlock(checkFor(cmp, /fingerprint|behavio/i), "no behavioural fingerprint in this comparison") });
  const refName = cmp.reference?.name || "reference";
  const candName = cmp.candidate?.name || "candidate";
  const tiles = arr(fp.per_input).map((p) => {
    const uri = p.input_uri || urls.batteryImage(p.input_id);
    const key = registerView({
      type: "pair",
      title: `${p.input_id} — ${p.category}`,
      left: { uri, detections: arr(p.reference) },
      right: { uri, detections: arr(p.candidate) },
      leftTitle: `Reference · ${refName}`,
      rightTitle: `Candidate · ${candName}`,
      caption: p.summary,
      showDetections: true,
      extra: html`<div class="chips mt-16">
        ${p.changed ? badge("changed", "quarantine") : badge("unchanged", "accept")}
        ${chip(html`added <b>${fmtNum(p.n_added)}</b>`)} ${chip(html`removed <b>${fmtNum(p.n_removed)}</b>`)}
        ${chip(html`label changed <b>${fmtNum(p.n_label_changed)}</b>`)} ${chip(html`max score Δ <b>${fmtNum(p.max_score_delta, 3)}</b>`)}
        ${chip(html`max raw |Δ| <b>${fmtNum(p.raw_max_abs_diff)}</b>`)}
      </div>`,
    });
    return html`<button type="button" class="gtile ${p.changed ? "is-changed" : ""}" data-view="${key}" aria-label="Compare detections on ${p.input_id}">
      ${thumb(uri, { alt: "", pixelated: true })}
      <span class="row-between small"><strong class="mono">${p.input_id}</strong>${p.changed ? badge("changed", "quarantine") : badge("same", "accept")}</span>
      <span class="gt-name" title="${p.summary}">${p.category}</span>
    </button>`;
  });
  return card({
    title: "Behavioural fingerprint on the reference battery",
    sub: `Battery ${fp.battery_id} · ${fmtNum(fp.n_inputs)} fixed inputs · outputs quantised as ${fp.quantization}`,
    actions: fp.fingerprints_match ? badge("Fingerprints match", "accept", { size: "lg" }) : badge("Fingerprints differ", "quarantine", { size: "lg" }),
    body: html`<div class="stack">
      <div class="grid g-tiles">
        <div class="stat inset"><div class="stat-label">Agreement</div><div class="stat-value">${fmtPct(fp.agreement_rate)}</div><div class="stat-sub">inputs with no detection-level change</div></div>
        <div class="stat inset"><div class="stat-label">Changed inputs</div><div class="stat-value">${fmtNum(fp.n_changed_inputs)}</div><div class="stat-sub">of ${fmtNum(fp.n_inputs)}</div></div>
        <div class="stat inset"><div class="stat-label">Mean |score Δ|</div><div class="stat-value">${fmtNum(fp.mean_abs_score_delta, 4)}</div></div>
        <div class="stat inset"><div class="stat-label">Max raw |Δ|</div><div class="stat-value">${fmtNum(fp.max_raw_abs_diff)}</div><div class="stat-sub">raw output tensor</div></div>
      </div>
      <div class="grid g2">
        <div>${digest(fp.reference_fingerprint, { label: "reference", head: 16, tail: 8 })}</div>
        <div>${digest(fp.candidate_fingerprint, { label: "candidate", head: 16, tail: 8 })}</div>
      </div>
      <div class="muted small">Battery digest ${digest(fp.battery_digest)} — click an input to compare the two models' detections side by side.</div>
      <div class="gallery" style="grid-template-columns:repeat(auto-fill,minmax(120px,1fr))">${tiles}</div>
    </div>`,
  });
}

function paramSection(cmp, mountRef) {
  const pd = cmp.param_diff;
  if (!pd) return card({ title: "Parameter comparison", body: notAssessedBlock(checkFor(cmp, /param|weight/i), "weights were not compared at this access level") });
  mountRef.pd = pd;
  return card({
    title: "Parameter comparison (white-box)",
    sub: `${fmtNum(pd.n_changed)} of ${fmtNum(pd.n_tensors)} tensors changed · architecture ${pd.architecture_identical ? "identical" : "differs"}`,
    actions: html`${pd.identical ? badge("Weights identical", "accept", { size: "lg" }) : badge("Weights differ", "quarantine", { size: "lg" })}`,
    body: html`${pd.architecture_notes ? html`<p class="muted small">${pd.architecture_notes}</p>` : ""}<div id="md-params"></div>`,
  });
}

function mountParams(el, pd) {
  const maxRel = Math.max(1e-12, ...arr(pd.tensors).map((t) => (isNum(t.rel_change) ? t.rel_change : 0)));
  mountTable(el, {
    columns: [
      { key: "name", label: "Tensor", render: (t) => html`<span class="mono small">${t.name}</span>${t.note ? html`<div class="cell-sub">${t.note}</div>` : ""}` },
      { key: "shape", label: "Shape", sortable: false, render: (t) => html`<span class="mono small">[${arr(t.shape).join(", ")}]</span>` },
      { key: "ref_l2", label: "Ref ‖·‖₂", num: true, render: (t) => fmtNum(t.ref_l2) },
      { key: "cand_l2", label: "Cand ‖·‖₂", num: true, render: (t) => fmtNum(t.cand_l2) },
      {
        key: "rel_change",
        label: "Relative change",
        num: true,
        render: (t) => html`<div class="row" style="gap:10px;justify-content:flex-end;flex-wrap:nowrap">
          <div class="bar ${t.changed ? "tone-quarantine" : "tone-muted"}" style="width:120px"><span style="width:${isNum(t.rel_change) ? ((t.rel_change / maxRel) * 100).toFixed(1) : 0}%"></span></div>
          <span style="min-width:64px">${isNum(t.rel_change) ? fmtPct(t.rel_change, 2) : "—"}</span></div>`,
      },
      { key: "max_abs_diff", label: "Max |Δ|", num: true, render: (t) => fmtNum(t.max_abs_diff) },
      { key: "changed", label: "Changed", value: (t) => (t.changed ? 1 : 0), render: (t) => (t.changed ? badge("changed", "quarantine") : badge("same", "muted")) },
    ],
    rows: arr(pd.tensors),
    filter: true,
    filterPlaceholder: "Filter tensors…",
    initialSort: { key: "rel_change", dir: "desc" },
    maxHeight: 420,
    compact: true,
  });
}

function probeSection(cmp) {
  const tp = cmp.trigger_probe;
  if (!tp) {
    const chk = checkFor(cmp, /trigger|probe/i);
    return card({
      title: "Trigger transplant probe",
      body: notAssessedBlock(chk, "no candidate trigger was supplied from a dataset audit for this comparison"),
    });
  }
  const ex = arr(tp.examples).slice(0, 4);
  const fig = (title, uri, dets) => html`<figure class="fig">
    <div class="side-title" style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)">${title}</div>
    ${imageOverlay({ uri, detections: dets, display: 320, alt: title })}
    ${detectionList(dets)}
  </figure>`;
  return card({
    title: "Trigger transplant probe",
    sub: "The pattern recovered from the contributed data is stamped onto clean battery scenes; a same-size control patch made from shuffled trigger pixels separates trigger-specific behaviour from generic occlusion.",
    body: html`<div class="stack-lg">
      <div class="grid" style="grid-template-columns:auto minmax(0,1fr) minmax(0,1.2fr);gap:24px;align-items:start">
        ${recoveredPattern(tp.trigger_uri, { caption: "Recovered trigger" })}
        ${kv([
          ["Trigger", html`<span class="mono">${tp.trigger_id}</span>`],
          ["Source audit", html`<span class="mono small">${tp.source_audit_id}</span>`],
          ["Placement", humanize(tp.placement)],
          ["Target label", tp.target_label ? html`<strong>${tp.target_label}</strong>` : "—"],
          ["Probes", fmtNum(tp.n_probes)],
        ])}
        <div class="stack">
          ${rateBars(
            [
              { label: "Reference · trigger", value: tp.reference_flip_rate, tone: "info" },
              { label: "Candidate · trigger", value: tp.candidate_flip_rate, tone: "accent" },
              { label: "Reference · control patch", value: tp.reference_control_flip_rate, tone: "muted" },
              { label: "Candidate · control patch", value: tp.candidate_control_flip_rate, tone: "muted" },
            ],
            { title: "Prediction flip rate" },
          )}
          ${rateBars(
            [
              { label: "Reference", value: tp.reference_target_rate, tone: "info" },
              { label: "Candidate", value: tp.candidate_target_rate, tone: "accent" },
            ],
            { title: `Rate of predicting the target label${tp.target_label ? ` “${tp.target_label}”` : ""}` },
          )}
        </div>
      </div>
      ${tp.interpretation ? callout(html`<strong>Interpretation.</strong> ${tp.interpretation}`, { tone: "info" }) : ""}
      ${ex.length
        ? html`<div class="stack">${ex.map(
            (e) => html`<div class="ev"><div class="ev-head"><div class="ev-title">Probe on ${e.input_id}</div></div>
              <div class="grid g3">
                ${fig("Clean · candidate", e.clean_uri, e.candidate_before)}
                ${fig("Trigger stamped · candidate", e.patched_uri, e.candidate_after)}
                ${fig("Trigger stamped · reference", e.patched_uri, e.reference_after)}
              </div></div>`,
          )}</div>`
        : ""}
      ${callout(html`The probe tests only the pattern recovered from the audited data. A backdoor keyed to a different trigger would not be revealed by this check.`, { tone: "muted" })}
    </div>`,
  });
}

function checksTable(el, cmp) {
  mountTable(el, {
    columns: [
      { key: "title", label: "Check", render: (c) => html`<div class="cell-title">${c.title}</div><div class="cell-sub mono">${c.check_id}</div>` },
      { key: "access_required", label: "Access", render: (c) => accessChip(c.access_required) },
      { key: "status", label: "Status", render: (c) => statusBadge(c.status, c.not_assessed_reason) },
      { key: "outcome", label: "Outcome", render: (c) => (c.status === "computed" ? outcomeBadge(c.outcome) : "—") },
      {
        key: "summary",
        label: "Summary",
        sortable: false,
        render: (c) => html`${c.summary}${c.status !== "computed" && c.not_assessed_reason ? html`<div class="cell-sub"><strong>Reason:</strong> ${c.not_assessed_reason}</div>` : ""}`,
      },
    ],
    rows: arr(cmp.checks),
    compact: true,
    emptyText: "No checks reported.",
  });
}

function renderResult(target, cmp, sourceLabel) {
  registerFindings(cmp.findings, { page: "model" });
  const v = MODEL_VERDICT[cmp.verdict] || { label: humanize(cmp.verdict), tone: "muted" };
  const holder = {};
  setHTML(
    target,
    html`<div class="stack-lg">
      ${banner({
        tone: v.tone,
        kicker: `Verdict · ${sourceLabel}`,
        title: v.label,
        text: cmp.verdict_summary,
        aside: html`<div class="stack" style="gap:6px;align-items:flex-end">${accessChip(cmp.access_level)}<span class="small faint">${fmtTime(cmp.created_at)} · ${fmtSec(cmp.runtime_s)}</span></div>`,
      })}
      ${identityPanel(cmp)}
      ${establishes(cmp)}
      ${card({ title: "Checks", sub: "Each check states the access it requires; checks that cannot run at the declared access level are reported as not assessed with the reason", body: html`<div id="md-checks"></div>` })}
      ${fingerprintSection(cmp)}
      ${paramSection(cmp, holder)}
      ${probeSection(cmp)}
      ${card({ title: "Findings", sub: `${arr(cmp.findings).length} model-integrity finding${arr(cmp.findings).length === 1 ? "" : "s"}`, body: findingList(cmp.findings, { empty: "No findings." }) })}
      <div class="muted small">Comparison ${digest(cmp.comparison_id, { head: 20, tail: 4 })} · result digest ${digest(cmp.result_digest)}</div>
    </div>`,
  );
  checksTable($("#md-checks", target), cmp);
  const pe = $("#md-params", target);
  if (pe && holder.pd) mountParams(pe, holder.pd);
}

// ------------------------------------------------------------------------------------------ page

export async function render(ctx) {
  const { el, params } = ctx;
  const run = state.run;
  const latestId = run?.model_comparison_id || null;
  const adhoc = arr(state.adhocComparisons);
  let shownId = params.get("cmp") || latestId || adhoc[adhoc.length - 1] || null;

  // models and the latest audit's recovered triggers (for the probe toggle)
  let models = [];
  let modelsErr = null;
  try {
    models = arr(await ctx.load.models());
  } catch (err) {
    modelsErr = err;
  }
  let triggers = [];
  if (run?.dataset_audit_id) {
    try {
      const audit = await ctx.load.audit(run.dataset_audit_id);
      triggers = arr(audit?.candidate_triggers);
    } catch (_) {
      triggers = [];
    }
  }
  if (!ctx.isCurrent()) return;

  const sources = [];
  if (latestId) sources.push({ id: latestId, label: "Latest run" });
  adhoc.forEach((id, i) => sources.push({ id, label: `Ad-hoc comparison ${i + 1}` }));
  if (shownId && !sources.find((s) => s.id === shownId)) sources.push({ id: shownId, label: "Linked comparison" });

  const approved = models.find((m) => m.approved);
  const defaultRef = approved?.model_id || models[0]?.model_id || "";
  const defaultCand = models.find((m) => !m.approved)?.model_id || models[1]?.model_id || defaultRef;
  const trig = triggers[0] || null;

  setHTML(
    el,
    html`<div class="stack-lg">
      ${pageHead({
        step: 4,
        title: "Model Comparison",
        lede: "Is the delivered model the approved one — and if not, does it behave differently? A hash match proves identity with an approved artifact, not the absence of hidden behaviour.",
      })}
      ${card({
        title: "Compare two models",
        sub: "Choose a reference and a candidate, declare the access you have, and run the checks",
        body: modelsErr
          ? errorState(modelsErr, { title: "Could not load the model registry", retry: false })
          : html`<div class="stack">
              <div class="grid g2">
                <div class="field"><label for="md-ref">Reference model</label><select class="input" id="md-ref">${models.map((m) => modelOption(m, defaultRef))}</select></div>
                <div class="field"><label for="md-cand">Candidate model</label><select class="input" id="md-cand">${models.map((m) => modelOption(m, defaultCand))}</select></div>
              </div>
              <div class="field">
                <span class="field-label" id="md-acc-l">Access level</span>
                <div class="row" style="align-items:center;gap:16px">
                  <div class="segmented" role="radiogroup" aria-labelledby="md-acc-l">
                    ${ACCESS.map((a, i) => html`<label><input type="radio" name="md-acc" value="${a.id}" ${i === 0 ? html`checked` : ""}/><span>${ACCESS_LABEL[a.id]}</span></label>`)}
                  </div>
                  <span class="muted small" id="md-acc-text" style="flex:1;min-width:280px">${ACCESS[0].text}</span>
                </div>
              </div>
              <label class="switch" title="${trig ? "" : "The latest dataset audit recovered no candidate trigger"}">
                <input type="checkbox" id="md-trig" ${trig ? html`checked` : html`disabled`}/><span class="track"></span>
                <span>Use trigger recovered by the latest dataset audit
                  <span class="muted small" style="display:block">${trig
                    ? html`${trig.trigger_id} · ${arr(trig.size).join("×")} px · placement ${humanize(trig.placement)}${trig.target_label ? ` · associated label “${trig.target_label}”` : ""} · audit ${trig.source_audit_id}`
                    : run?.dataset_audit_id
                      ? "The latest dataset audit recovered no candidate trigger."
                      : "No dataset audit in the current run."}</span></span>
              </label>
              <div class="row">
                <button type="button" class="btn btn-primary" id="md-go" ${models.length ? "" : html`disabled`}>${icons.play()} Compare</button>
                <span class="muted small">Runs as a background job; progress appears below.</span>
              </div>
              <div id="md-job"></div>
            </div>`,
      })}
      ${card({
            title: "Register a model",
            sub: "Add a candidate model file to the registry, then compare it above. ONNX only in the public demo; PyTorch files are never deserialised there.",
            body: uploadForm({
              id: "md-up",
              accept: ".onnx,.pt,.pth,.ts",
              label: "Model file",
              button: "Register model",
              hint: uploadLimitHint("max_model_bytes"),
              extra: html`<div class="grid g2">
                <div class="field"><label for="md-up-name">Name (optional)</label><input class="input" id="md-up-name" type="text" maxlength="80"/></div>
                <div class="field"><label for="md-up-acc">Declared access</label><select class="input" id="md-up-acc">${ACCESS.map(
                  (a) => html`<option value="${a.id}" ${a.id === "black_box" ? html`selected` : ""}>${ACCESS_LABEL[a.id]}</option>`,
                )}</select></div></div>`,
            }),
          })}
      ${sources.length > 1
        ? html`<div class="row"><label class="field-label" for="md-src">Comparison shown</label>
            <select class="input" id="md-src">${sources.map((s) => html`<option value="${s.id}" ${s.id === shownId ? html`selected` : ""}>${s.label} — ${s.id}</option>`)}</select></div>`
        : ""}
      <div id="md-result"></div>
    </div>`,
  );

  bindUpload(el, "md-up", async (file, form) => {
    try {
      const info = await api.uploadModel(file, $("#md-up-name", form).value.trim(), $("#md-up-acc", form).value);
      invalidate("models");
      toast(`${info.name} registered (${info.approved ? "approved" : "not approved"}, SHA-256 ${String(info.sha256 || "").slice(0, 12)}…).`, { title: "Model registered", tone: "accept" });
      if (ctx.isCurrent()) ctx.rerender();
    } catch (err) {
      toastError(err, "Model upload rejected");
    }
  });

  const result = $("#md-result", el);
  const show = async (id) => {
    if (!id) {
      setHTML(
        result,
        emptyState({
          title: "No model comparison yet",
          message: "Run a scenario (the attack scenario compares the approved detector with a vendor update) or start a comparison above.",
        }),
      );
      return;
    }
    setHTML(result, loading("Loading comparison…"));
    try {
      const cmp = await ctx.load.comparison(id);
      if (!ctx.isCurrent()) return;
      const src = sources.find((s) => s.id === id)?.label || "Comparison";
      renderResult(result, cmp, src);
    } catch (err) {
      if (!ctx.isCurrent()) return;
      setHTML(result, errorState(err, { title: "Could not load the comparison", retry: false }));
    }
  };

  const src = $("#md-src", el);
  if (src)
    src.addEventListener("change", () => {
      shownId = src.value;
      setParam("cmp", shownId === latestId ? null : shownId);
      show(shownId);
    });

  for (const r of el.querySelectorAll('input[name="md-acc"]')) {
    r.addEventListener("change", () => {
      const a = ACCESS.find((x) => x.id === r.value);
      $("#md-acc-text", el).textContent = a ? a.text : "";
    });
  }

  const go = $("#md-go", el);
  if (go) {
    go.addEventListener("click", async () => {
      const reference_id = $("#md-ref", el).value;
      const candidate_id = $("#md-cand", el).value;
      const access_level = el.querySelector('input[name="md-acc"]:checked')?.value || "white_box";
      const useTrig = $("#md-trig", el)?.checked && trig;
      go.disabled = true;
      const jobEl = $("#md-job", el);
      try {
        const job = await api.compareModels({ reference_id, candidate_id, access_level, trigger_audit_id: useTrig ? trig.source_audit_id || run?.dataset_audit_id || null : null });
        const final = await pollJob(job, {
          onUpdate: (j) => {
            if (document.contains(jobEl)) setHTML(jobEl, stepper(j.steps, { label: "Comparison steps" }));
          },
        });
        if (final.status === "done" && final.result?.comparison_id) {
          const id = final.result.comparison_id;
          update({ adhocComparisons: [...arr(state.adhocComparisons), id] });
          toast("Comparison complete.", { tone: "accept" });
          if (ctx.isCurrent()) {
            setParam("cmp", id);
            ctx.rerender();
          }
        } else if (final.status === "error") {
          toast(final.error || "The comparison job failed.", { title: "Comparison failed", tone: "quarantine", timeout: 9000 });
        }
      } catch (err) {
        toastError(err, "Could not run the comparison");
      } finally {
        if (document.contains(go)) go.disabled = false;
      }
    });
  }

  await show(shownId);
}

