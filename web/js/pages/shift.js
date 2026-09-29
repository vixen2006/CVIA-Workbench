// Page 6 — Shift Assessment: calibrated distribution-shift test of incoming batches against the declared clean
// reference, with drift attribution and separate manipulation indicators (GET /api/shift/sets, POST /api/shift/assess,
// GET /api/shift/{id}).

import { html, setHTML, $, arr, obj, isNum } from "../util.js";
import { api, pollJob } from "../api.js";
import { state, update, registerFindings } from "../state.js";
import { setParam } from "../router.js";
import { SHIFT_VERDICT, fmtNum, fmtP, fmtPct, fmtSec, fmtTime, humanize } from "../format.js";
import { badge, chip, shiftVerdictBadge } from "../components/badge.js";
import { banner, callout, card, kv, pageHead } from "../components/card.js";
import { digest } from "../components/digest.js";
import { emptyState, errorState, loading } from "../components/emptyState.js";
import { mountTable } from "../components/dataTable.js";
import { histogram, quantileStrip } from "../components/histogram.js";
import { sideBySide } from "../components/sideBySide.js";
import { stepper } from "../components/stepper.js";
import { findingList } from "../components/findingCard.js";
import { thumb } from "../components/imageOverlay.js";
import { icons } from "../components/icons.js";
import { toast, toastError } from "../components/toast.js";
import { uploadForm, bindUpload, uploadLimitHint } from "../components/upload.js";

function batchCard(b, selected) {
  const prev = arr(b.preview).slice(0, 4);
  while (prev.length < 4) prev.push(null);
  return html`<button type="button" class="bcard" data-batch="${b.name}" aria-pressed="${selected ? "true" : "false"}">
    <div class="previews">${prev.map((u) => (u ? thumb(u, { alt: "" }) : html`<div class="ph"></div>`))}</div>
    <div class="b-title">${b.title || b.name}</div>
    <div class="b-meta"><span class="mono">${b.name}</span><span>${fmtNum(b.n_images)} images</span></div>
  </button>`;
}

function nullChart(r) {
  // prefer the null-distribution histogram the assessor attached as chart evidence
  for (const f of arr(r.findings))
    for (const ev of arr(f.evidence))
      if (ev.kind === "chart" && ev.data?.type === "hist")
        return histogram({
          labels: ev.data.labels,
          values: ev.data.values,
          threshold: isNum(ev.data.threshold) ? ev.data.threshold : r.score?.threshold,
          observed: r.score?.value,
          unit: ev.data.unit || "",
          title: ev.title || "Null distribution of the statistic (reference sub-batches)",
          thresholdLabel: "calibrated threshold",
          observedLabel: "this batch",
        });
  const q = obj(r.calibration?.null_quantiles);
  if (Object.keys(q).length)
    return quantileStrip({ quantiles: q, threshold: r.score?.threshold, observed: r.score?.value, title: "Null distribution quantiles (reference sub-batches)" });
  return html`<div class="muted small">The result carries no null-distribution data to plot.</div>`;
}

function scoreCard(r) {
  const s = r.score || {};
  const c = r.calibration || {};
  const over = isNum(s.value) && isNum(s.threshold) && s.value > s.threshold;
  return card({
    title: "Shift statistic vs calibrated threshold",
    sub: s.statistic || "",
    body: html`<div class="stack">
      <div class="score-big">
        <div><div class="sl">This batch</div><div class="sv" style="color:${over ? "var(--fg-review)" : "var(--text)"}">${fmtNum(s.value)}</div></div>
        <div><div class="sl">Threshold</div><div class="sv">${fmtNum(s.threshold)}</div></div>
        <div><div class="sl">p-value</div><div class="sv">${fmtP(s.p_value)}</div></div>
        <div><div class="sl">95% CI</div><div class="sv" style="font-size:22px">[${fmtNum(s.ci_low)}, ${fmtNum(s.ci_high)}]</div></div>
      </div>
      ${nullChart(r)}
      ${kv([
        ["Calibration", c.method || "—"],
        ["Null samples", fmtNum(c.n_null)],
        ["False-alarm target", isNum(c.false_alarm_target) ? fmtPct(c.false_alarm_target) : "—"],
        ["Batch size", fmtNum(c.batch_size)],
        ["Permutations", fmtNum(s.n_permutations)],
        ["Kernel bandwidth", fmtNum(s.bandwidth)],
      ])}
    </div>`,
  });
}

function attributionCard(r) {
  const list = arr(r.attribution)
    .slice()
    .sort((a, b) => (b.strength || 0) - (a.strength || 0));
  return card({
    title: "Attribution",
    sub: "Which interpretable factors explain the shift",
    body: html`<div class="stack">
      ${list.length
        ? html`<div class="stack" style="gap:12px">${list.map(
            (a) => html`<div>
              <div class="row-between"><strong>${a.factor}</strong><span class="num">${fmtNum(a.strength, 2)}</span></div>
              <div class="bar tone-info" style="height:10px;margin:5px 0"><span style="width:${isNum(a.strength) ? (Math.min(1, Math.max(0, a.strength)) * 100).toFixed(1) : 0}%"></span></div>
              <div class="muted small">${a.evidence}</div>
            </div>`,
          )}</div>`
        : html`<div class="muted">No factor attribution for this batch.</div>`}
      ${r.uncertainty ? callout(html`<strong>Uncertainty.</strong> ${r.uncertainty}`, { tone: "muted" }) : ""}
    </div>`,
  });
}

function mountIndicators(el, r) {
  mountTable(el, {
    columns: [
      { key: "label", label: "Indicator", render: (i) => html`<div class="cell-title">${i.label || i.name}</div><div class="cell-sub">${i.description}</div>` },
      { key: "kind", label: "Kind", render: (i) => (i.kind === "manipulation" ? badge("manipulation", "review") : badge("drift", "info")) },
      { key: "value", label: "Value", num: true, render: (i) => html`<strong>${fmtNum(i.value)}</strong>` },
      { key: "null_mean", label: "Null mean", num: true, render: (i) => fmtNum(i.null_mean) },
      { key: "threshold", label: "Threshold", num: true, render: (i) => fmtNum(i.threshold) },
      { key: "triggered", label: "Triggered", value: (i) => (i.triggered ? 1 : 0), render: (i) => (i.triggered ? badge("triggered", i.kind === "manipulation" ? "quarantine" : "review") : badge("no", "muted")) },
    ],
    rows: arr(r.indicators),
    compact: true,
    emptyText: "No indicators reported.",
  });
}

function mountFeatures(el, r) {
  const feats = arr(r.features);
  const maxE = Math.max(1, ...feats.map((f) => (isNum(f.effect_size) ? Math.abs(f.effect_size) : 0)));
  mountTable(el, {
    columns: [
      { key: "name", label: "Feature", render: (f) => html`<div class="cell-title mono small">${f.name}</div><div class="cell-sub">${f.description}</div>` },
      { key: "group", label: "Group", render: (f) => chip(humanize(f.group)) },
      { key: "ref_mean", label: "Reference mean ± sd", num: true, render: (f) => html`${fmtNum(f.ref_mean)} <span class="faint">± ${fmtNum(f.ref_std)}</span>` },
      { key: "batch_mean", label: "Batch mean", num: true, render: (f) => fmtNum(f.batch_mean) },
      {
        key: "effect_size",
        label: "Effect size (sd)",
        num: true,
        value: (f) => (isNum(f.effect_size) ? Math.abs(f.effect_size) : null),
        render: (f) => {
          const e = isNum(f.effect_size) ? f.effect_size : 0;
          const w = (Math.min(Math.abs(e), maxE) / maxE) * 50;
          const left = e < 0 ? 50 - w : 50;
          return html`<div class="row" style="gap:10px;justify-content:flex-end;flex-wrap:nowrap">
            <div class="diverge" style="width:150px" title="standardised mean difference ${fmtNum(e)}"><span class="mid"></span><span class="fill ${f.shifted ? "flag" : ""}" style="left:${left.toFixed(2)}%;width:${w.toFixed(2)}%"></span></div>
            <span style="min-width:56px">${fmtNum(f.effect_size, 2)}</span></div>`;
        },
      },
      { key: "ks_stat", label: "KS vs threshold", num: true, render: (f) => html`${fmtNum(f.ks_stat, 3)} <span class="faint">/ ${fmtNum(f.ks_threshold, 3)}</span>` },
      { key: "shifted", label: "Shifted", value: (f) => (f.shifted ? 1 : 0), render: (f) => (f.shifted ? badge("shifted", "review") : badge("no", "muted")) },
    ],
    rows: feats,
    filter: true,
    filterPlaceholder: "Filter features…",
    initialSort: { key: "effect_size", dir: "desc" },
    maxHeight: 460,
    compact: true,
    emptyText: "No per-feature statistics reported.",
  });
}

function examples(r) {
  const ex = arr(r.examples);
  if (!ex.length) return "";
  return card({
    title: "Examples",
    sub: "Most atypical frames of this batch next to their nearest reference image",
    body: html`<div class="pairs" style="grid-template-columns:repeat(auto-fill,minmax(640px,1fr))">${ex.slice(0, 8).map(
      (e) => html`<div class="ev">
        ${sideBySide({
          left: { uri: e.uri },
          right: { uri: e.nearest_reference_uri },
          leftTitle: `Batch frame · ${e.image_id}`,
          rightTitle: "Nearest reference image",
          caption: html`score <strong>${fmtNum(e.score)}</strong> — ${e.reason}`,
          display: 320,
        })}
      </div>`,
    )}</div>`,
  });
}

async function answerKey(target, batchName) {
  setHTML(target, loading("Loading the answer key…"));
  try {
    const key = await api.scenarioKey("shift");
    const entry = obj(obj(key?.batches)[batchName]);
    setHTML(
      target,
      html`<div class="answer-key">
        <div class="ak-label">Answer key — never used by the assessor</div>
        ${Object.keys(entry).length
          ? html`<div class="mt-8" style="font-size:16px">Scenario ground truth for <span class="mono">${batchName}</span>: <strong>${humanize(entry.truth)}</strong>${
              arr(entry.stamped_frames).length ? html` · ${arr(entry.stamped_frames).length} frames stamped with a patch` : ""
            }</div>`
          : html`<div class="mt-8 muted">The answer key has no entry for ${batchName} (uploaded or generated batch).</div>`}
        ${key?.WARNING ? html`<div class="small muted mt-8">${key.WARNING}</div>` : ""}
      </div>`,
    );
  } catch (err) {
    setHTML(target, errorState(err, { title: "Could not load the answer key", retry: false }));
  }
}

function renderResult(target, r, sourceLabel) {
  registerFindings(r.findings, { page: "shift" });
  const v = SHIFT_VERDICT[r.verdict] || { label: humanize(r.verdict), tone: "muted" };
  setHTML(
    target,
    html`<div class="stack-lg">
      ${banner({
        tone: v.tone,
        kicker: `${sourceLabel} · ${r.batch?.name || "batch"}${r.batch_description ? ` — ${r.batch_description}` : ""}`,
        title: v.label,
        text: r.verdict_summary,
        aside: html`<div class="stack" style="gap:6px;align-items:flex-end"><span class="small muted">${fmtNum(r.batch?.n_images)} images vs ${fmtNum(r.reference?.n_images)} reference</span><span class="small faint">${fmtTime(r.created_at)} · ${fmtSec(r.runtime_s)}</span></div>`,
      })}
      ${callout(html`<strong>Drift is not an attack; manipulation indicators warrant review, not a conclusion.</strong> Environmental change (haze, low light, a new sensor or terrain) shifts the data without anyone tampering with it; the manipulation indicators look for signs of a deliberate, coherent alteration.`, { tone: "info" })}
      <div class="split">${scoreCard(r)}${attributionCard(r)}</div>
      ${card({ title: "Indicators", sub: "Each indicator is calibrated on reference sub-batches of the same size", body: html`<div id="sh-ind"></div>` })}
      ${card({ title: "Per-feature shift", sub: "Interpretable image features, standardised against the reference", body: html`<div id="sh-feat"></div>` })}
      ${examples(r)}
      ${card({ title: "Findings", body: findingList(r.findings, { empty: "No findings for this batch." }) })}
      <div class="stack">
        <label class="switch"><input type="checkbox" id="sh-key"/><span class="track"></span><span>Reveal scenario ground truth <span class="muted small">(answer key — never used by the assessor)</span></span></label>
        <div id="sh-key-box"></div>
      </div>
      <div class="muted small">Shift ${digest(r.shift_id, { head: 20, tail: 4 })} · batch manifest ${digest(r.batch?.manifest_sha256)} · result digest ${digest(r.result_digest)}</div>
    </div>`,
  );
  mountIndicators($("#sh-ind", target), r);
  mountFeatures($("#sh-feat", target), r);
  const toggle = $("#sh-key", target);
  const box = $("#sh-key-box", target);
  toggle.addEventListener("change", () => {
    if (toggle.checked) answerKey(box, r.batch?.name);
    else setHTML(box, html``);
  });
}

export async function render(ctx) {
  const { el, params } = ctx;
  const run = state.run;
  let sets = null;
  let setsErr = null;
  try {
    sets = await ctx.load.shiftSets();
  } catch (err) {
    setsErr = err;
  }
  const runIds = arr(run?.shift_ids);
  const adhoc = arr(state.adhocShifts);
  const known = [...runIds.map((id) => ({ id, src: "Latest run" })), ...adhoc.map((id) => ({ id, src: "Ad-hoc assessment" }))];
  const summaries = await Promise.all(known.map((k) => ctx.load.shift(k.id).then((r) => ({ ...k, r })).catch(() => ({ ...k, r: null }))));
  if (!ctx.isCurrent()) return;

  const batches = arr(sets?.batches);
  let shownId = params.get("shift") || runIds[0] || adhoc[adhoc.length - 1] || null;
  let selectedBatch = batches[0]?.name || null;
  const shownSummary = summaries.find((s) => s.id === shownId)?.r;
  if (shownSummary?.batch?.name && batches.find((b) => b.name === shownSummary.batch.name)) selectedBatch = shownSummary.batch.name;

  setHTML(
    el,
    html`<div class="stack-lg">
      ${pageHead({
        step: 6,
        title: "Shift Assessment",
        lede: "Does an incoming batch still look like the declared clean reference? A calibrated two-sample test answers how different; interpretable features and indicators answer why.",
      })}
      <div class="split">
        ${card({
          title: "Declared clean reference",
          body: sets?.reference
            ? html`<div class="row-between"><strong>${sets.reference.name}</strong><span>${fmtNum(sets.reference.n_images)} images</span></div><div class="mt-8">${digest(sets.reference.manifest_sha256, { label: "manifest" })}</div>`
            : setsErr
              ? errorState(setsErr, { title: "Could not load the reference and batches", retry: false })
              : html`<span class="muted">—</span>`,
        })}
        ${card({
          title: "Assessments",
          sub: "Results from the latest run and from this session",
          body: summaries.length
            ? html`<div class="chips" id="sh-results">${summaries.map(
                (s) => html`<button type="button" class="chip" data-shift="${s.id}" style="cursor:pointer;${s.id === shownId ? "border-color:var(--accent);color:var(--text)" : ""}">
                  <b>${s.r?.batch?.name || s.id}</b> ${s.r ? shiftVerdictBadge(s.r.verdict) : badge("unavailable", "muted")} <span class="faint">${s.src}</span></button>`,
              )}</div>`
            : html`<span class="muted">No assessments yet — run a scenario or assess a batch below.</span>`,
        })}
      </div>
      ${card({
        title: "Incoming batches",
        sub: "Select a batch to assess it against the declared clean reference",
        body: batches.length
          ? html`<div class="stack">
              <div class="batch-cards" id="sh-batches" role="group" aria-label="Incoming batches">${batches.map((b) => batchCard(b, b.name === selectedBatch))}</div>
              <div class="row"><button type="button" class="btn btn-primary" id="sh-go">${icons.play()} Assess selected batch</button>
                <span class="muted small" id="sh-sel">${selectedBatch ? `Selected: ${batches.find((b) => b.name === selectedBatch)?.title || selectedBatch}` : ""}</span></div>
              <div id="sh-job"></div>
            </div>`
          : html`<span class="muted">No incoming batches are available.</span>`,
      })}
      ${card({
        title: "Assess your own batch",
        sub: "A .zip of images, compared with the same declared clean reference",
        body: uploadForm({ id: "sh-up", accept: ".zip,application/zip", label: "Image batch (.zip)", button: "Upload and assess", hint: uploadLimitHint() }),
      })}
      <div id="sh-result"></div>
    </div>`,
  );

  const result = $("#sh-result", el);
  const show = async (id) => {
    if (!id) {
      setHTML(result, emptyState({ title: "No shift assessment selected", message: "Run a scenario (clean: two batches, attack: two batches including a manipulated one), or pick a batch above and assess it." }));
      return;
    }
    setHTML(result, loading("Loading assessment…"));
    try {
      const r = await ctx.load.shift(id);
      if (!ctx.isCurrent()) return;
      renderResult(result, r, known.find((k) => k.id === id)?.src || "Assessment");
    } catch (err) {
      if (ctx.isCurrent()) setHTML(result, errorState(err, { title: "Could not load the assessment", retry: false }));
    }
  };

  const resultsEl = $("#sh-results", el);
  if (resultsEl)
    resultsEl.addEventListener("click", (ev) => {
      const b = ev.target instanceof Element ? ev.target.closest("[data-shift]") : null;
      if (!b) return;
      shownId = b.getAttribute("data-shift");
      for (const x of resultsEl.querySelectorAll("[data-shift]")) x.style.borderColor = x === b ? "var(--accent)" : "";
      setParam("shift", shownId);
      show(shownId);
    });

  const bEl = $("#sh-batches", el);
  if (bEl)
    bEl.addEventListener("click", (ev) => {
      const b = ev.target instanceof Element ? ev.target.closest("[data-batch]") : null;
      if (!b) return;
      selectedBatch = b.getAttribute("data-batch");
      for (const x of bEl.querySelectorAll("[data-batch]")) x.setAttribute("aria-pressed", x === b ? "true" : "false");
      $("#sh-sel", el).textContent = `Selected: ${batches.find((x) => x.name === selectedBatch)?.title || selectedBatch}`;
    });

  const go = $("#sh-go", el);
  if (go)
    go.addEventListener("click", async () => {
      if (!selectedBatch) return;
      go.disabled = true;
      const jobEl = $("#sh-job", el);
      try {
        const job = await api.assessShift(selectedBatch);
        const final = await pollJob(job, {
          onUpdate: (j) => {
            if (document.contains(jobEl)) setHTML(jobEl, stepper(j.steps, { label: "Assessment steps" }));
          },
        });
        if (final.status === "done" && final.result?.shift_id) {
          update({ adhocShifts: [...arr(state.adhocShifts), final.result.shift_id] });
          toast("Shift assessment complete.", { tone: "accept" });
          if (ctx.isCurrent()) {
            setParam("shift", final.result.shift_id);
            ctx.rerender();
          }
        } else if (final.status === "error") {
          toast(final.error || "The assessment job failed.", { title: "Assessment failed", tone: "quarantine", timeout: 9000 });
        }
      } catch (err) {
        toastError(err, "Could not assess the batch");
      } finally {
        if (document.contains(go)) go.disabled = false;
      }
    });

  bindUpload(el, "sh-up", async (file, form) => {
    const status = form.querySelector("[data-upload-status]");
    try {
      const job = await api.assessShiftUpload(file);
      const final = await pollJob(job, { onUpdate: (j) => document.contains(status) && setHTML(status, stepper(j.steps, { label: "Assessment steps" })) });
      if (final.status === "done" && final.result?.shift_id) {
        update({ adhocShifts: [...arr(state.adhocShifts), final.result.shift_id] });
        toast("The uploaded batch has been assessed.", { title: "Assessment complete", tone: "accept" });
        if (ctx.isCurrent()) {
          setParam("shift", final.result.shift_id);
          ctx.rerender();
        }
      } else if (final.status === "error") {
        toast(final.error || "The assessment job failed.", { title: "Assessment failed", tone: "quarantine", timeout: 9000 });
      }
    } catch (err) {
      toastError(err, "Upload failed");
    }
  });

  await show(shownId);
}
