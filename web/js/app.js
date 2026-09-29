// CVIA Workbench UI bootstrap: shell (sidebar, top bar, run progress), hash routing, scenario jobs,
// and app-level delegated handlers (copy, evidence drawer, image viewer, scenario buttons).

import { html, setHTML, on, $, storeGet, storeSet, sessionGet, sessionSet, copyText, isNum } from "./util.js";
import { api, ApiError, pollJob } from "./api.js";
import { state, update, subscribe, refreshRuns, clearCache, stepAvailability, getFinding, registerFindings, load } from "./state.js";
import { ROUTES, parseHash, navigate, setParam } from "./router.js";
import { fmtPct, fmtSec, fmtTime, scenarioLabel, shortHash, SCENARIO_LABEL } from "./format.js";
import { badge, dispositionBadge } from "./components/badge.js";
import { icons } from "./components/icons.js";
import { stepper } from "./components/stepper.js";
import { toast, toastError } from "./components/toast.js";
import { confirmModal } from "./components/modal.js";
import { openDrawer, closeDrawer, isDrawerOpen } from "./components/drawer.js";
import { findingDrawerContent } from "./components/evidence.js";
import { openView, clearViews } from "./components/viewer.js";
import { loading, errorState } from "./components/emptyState.js";

import * as overview from "./pages/overview.js";
import * as dataset from "./pages/dataset.js";
import * as contributors from "./pages/contributors.js";
import * as model from "./pages/model.js";
import * as inference from "./pages/inference.js";
import * as shift from "./pages/shift.js";
import * as report from "./pages/report.js";

const PAGES = { overview, dataset, contributors, model, inference, shift, report };
const JOB_KEY = "cvia.scenarioJob";

let renderToken = 0;
let currentPage = null;
let renderedKey = ""; // page + query (without the drawer's finding param) of the last full render
let themePreferenceSet = false;

function routeKey(page, params) {
  const p = new URLSearchParams(params);
  p.delete("finding");
  p.sort();
  return `${page}?${p.toString()}`;
}

// ------------------------------------------------------------------------------------------ theme

function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t);
  const btn = $("#theme-toggle");
  if (btn) {
    setHTML(btn, t === "dark" ? icons.sun() : icons.moon());
    btn.setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
    btn.title = btn.getAttribute("aria-label");
  }
}

function initTheme() {
  const savedTheme = storeGet("cvia.theme");
  themePreferenceSet = savedTheme === "dark" || savedTheme === "light";
  const systemTheme = typeof matchMedia === "function" ? matchMedia("(prefers-color-scheme: light)") : null;
  applyTheme(themePreferenceSet ? savedTheme : systemTheme?.matches ? "light" : "dark");
  if (systemTheme?.addEventListener) {
    systemTheme.addEventListener("change", (ev) => {
      if (!themePreferenceSet) applyTheme(ev.matches ? "light" : "dark");
    });
  }
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    themePreferenceSet = true;
    storeSet("cvia.theme", next);
    applyTheme(next);
  });
}

// ------------------------------------------------------------------------------------------ shell rendering

function renderNav() {
  const avail = stepAvailability(state.run);
  const running = state.job && (state.job.status === "running" || state.job.status === "queued");
  const runningKeys = new Set(
    running ? (state.job.steps || []).filter((s) => s.status === "running").map((s) => s.key) : [],
  );
  const errorKeys = new Set(
    state.job && state.job.status === "error" ? (state.job.steps || []).filter((s) => s.status === "error").map((s) => s.key) : [],
  );
  const { page } = parseHash();
  setHTML(
    $("#nav"),
    html`${ROUTES.map((r) => {
      const isRunning = r.jobSteps.some((k) => runningKeys.has(k));
      const isError = r.jobSteps.some((k) => errorKeys.has(k));
      const cls = isRunning ? "is-running" : isError ? "is-error" : avail[r.id] ? "is-ready" : "";
      const statusText = isRunning ? "running" : isError ? "failed" : avail[r.id] ? "results available" : "no results in the current run";
      return html`<li><a href="#/${r.id}" ${r.id === page ? html`aria-current="page"` : ""}>
        <span class="nav-num">${r.step}</span><span>${r.label}</span>
        <span class="dot ${cls}" title="${statusText}"><span class="sr-only">(${statusText})</span></span>
      </a></li>`;
    })}`,
  );
}

function renderTopbarStatus() {
  const m = state.meta;
  const h = state.health;
  const parts = [];
  if (state.apiDown) {
    parts.push(badge("API unreachable", "quarantine", { size: "lg" }));
  } else if (!m && state.metaError) {
    parts.push(badge("API error", "quarantine", { size: "lg", title: state.metaError.message || "" }));
  } else if (m) {
    const pub = m.mode === "public";
    parts.push(
      badge(pub ? "PUBLIC DEMO" : m.offline ? "LOCAL · OFFLINE" : "LOCAL", pub ? "review" : "accent", {
        size: "lg",
        title: pub
          ? "Internet-facing demo: tight input limits, PyTorch execution disabled, ephemeral storage"
          : "Local workbench: runs offline / air-gapped",
      }),
    );
  } else {
    parts.push(badge("Connecting…", "muted", { size: "lg" }));
  }
  const assets = h?.assets;
  if (h) {
    if (!assets) parts.push(badge("Assets: verifying…", "muted", { size: "lg", title: "Bundled asset manifest verification is running" }));
    else if (assets.ok)
      parts.push(
        badge("Assets verified", "accept", {
          size: "lg",
          title: `Bundled asset manifest verified${isNum(assets.checked) ? ` (${assets.checked} files)` : ""}${assets.digest ? ` · manifest digest ${assets.digest}` : ""}`,
        }),
      );
    else parts.push(badge("Asset check failed", "quarantine", { size: "lg", title: "One or more bundled assets do not match the manifest" }));
  }
  const keyId = m?.public_key?.key_id;
  if (keyId) {
    parts.push(
      html`<span class="digest" title="Ed25519 signing key id ${keyId}"><span class="lbl">Signing key</span><span class="val">${keyId}</span><button type="button" class="copy-btn" data-copy="${keyId}" aria-label="Copy signing key id">${icons.copy()}</button></span>`,
    );
  }
  if (m?.tool?.version) parts.push(html`<span class="faint small">v${m.tool.version}</span>`);
  setHTML($("#topbar-status"), html`${parts}`);

  const banner = $("#api-banner");
  if (state.apiDown) {
    banner.hidden = false;
    setHTML(banner, html`The workbench API is not reachable. Start it with <code>python -m cvia serve</code>, then reload this page.`);
  } else banner.hidden = true;

  const busy = !!state.job && (state.job.status === "running" || state.job.status === "queued");
  for (const id of ["#run-clean", "#run-attack", "#reset"]) {
    const b = $(id);
    b.disabled = busy || state.apiDown;
  }
}

function renderSidebarFoot() {
  const r = state.run;
  setHTML(
    $("#sidebar-foot"),
    html`<div class="run-mini">
      <div class="row" style="justify-content:space-between"><span class="field-label">Latest run</span>${r ? dispositionBadge(r.overall_disposition) : ""}</div>
      ${r
        ? html`<div style="margin-top:6px"><strong>${scenarioLabel(r)}</strong></div>
            <div class="small">${fmtTime(r.created_at, { seconds: false })}</div>
            <div class="small mono" title="${r.run_id}">${shortHash(r.run_id, 14, 4)}</div>`
        : html`<div style="margin-top:6px">No run yet. Use <strong>Run Clean</strong> or <strong>Run Attack Scenario</strong>.</div>`}
    </div>`,
  );
}

function renderRunstrip() {
  const el = $("#runstrip");
  const job = state.job;
  if (!job) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const running = job.status === "running" || job.status === "queued";
  const scen = SCENARIO_LABEL[state.jobScenario] || "Scenario run";
  const total = (job.steps || []).reduce((s, x) => s + (isNum(x.duration_s) ? x.duration_s : 0), 0);
  const statusLine = running
    ? `${job.status === "queued" ? "Queued" : "Running"} · ${fmtPct(job.progress, 0)}`
    : job.status === "done"
      ? `Completed · ${fmtSec(total)} of step time`
      : `Failed${job.error ? ` · ${job.error}` : ""}`;
  setHTML(
    el,
    html`<div class="runstrip-title">
        <strong>${scen}${state.jobSeed !== null && state.jobSeed !== undefined ? ` · seed ${state.jobSeed}` : ""}</strong>
        <span>${statusLine}</span>
      </div>
      ${stepper(job.steps, { label: "Scenario run steps" })}
      <div>${running ? html`<span class="spinner" aria-hidden="true"></span>` : html`<button type="button" class="btn btn-ghost btn-icon" data-dismiss-run aria-label="Hide run progress">${icons.close()}</button>`}</div>`,
  );
}

function renderShell() {
  renderNav();
  renderTopbarStatus();
  renderSidebarFoot();
  renderRunstrip();
}

// ------------------------------------------------------------------------------------------ findings drawer

export function openFinding(finding, { updateUrl = true } = {}) {
  if (!finding) return;
  registerFindings([finding]);
  const c = findingDrawerContent(finding);
  openDrawer({
    ...c,
    onClose: () => setParam("finding", null),
  });
  if (updateUrl) setParam("finding", finding.id);
}

function openFindingById(id, { quiet = false } = {}) {
  const entry = getFinding(id);
  if (entry) {
    openFinding(entry.finding);
    return true;
  }
  if (!quiet) toast(`Finding ${id} is not part of the results loaded on this page.`, { title: "Finding not found", tone: "review" });
  return false;
}

// ------------------------------------------------------------------------------------------ routing

async function route() {
  const { page, params } = parseHash();
  const findingParam = params.get("finding");
  if (page === currentPage && document.body.dataset.rendered === page && routeKey(page, params) === renderedKey) {
    // same view, only the drawer's deep-link parameter changed (back/forward or a pasted deep link)
    if (findingParam) openFindingById(findingParam);
    else if (isDrawerOpen()) closeDrawer({ silent: true });
    return;
  }
  await renderPage(page, params);
}

async function renderPage(page = parseHash().page, params = parseHash().params) {
  const token = ++renderToken;
  currentPage = page;
  renderedKey = routeKey(page, params);
  delete document.body.dataset.rendered;
  if (isDrawerOpen()) closeDrawer({ silent: true });
  clearViews();
  renderNav();
  const main = $("#main");
  const mod = PAGES[page];
  const r = ROUTES.find((x) => x.id === page);
  document.title = `${r ? r.label : "CVIA"} · CVIA Workbench`;
  setHTML(main, loading("Loading…"));
  const ctx = {
    el: main,
    page,
    params,
    state,
    api,
    load,
    isCurrent: () => token === renderToken,
    openFinding,
    rerender: () => renderPage(page, parseHash().params),
    navigate,
    runScenario,
  };
  try {
    await mod.render(ctx);
  } catch (err) {
    if (token !== renderToken) return;
    console.error(err);
    setHTML(main, errorState(err));
    const retry = main.querySelector('[data-action="retry"]');
    if (retry) retry.addEventListener("click", () => renderPage(page, parseHash().params));
    if (err instanceof ApiError) toastError(err);
  }
  if (token !== renderToken) return;
  document.body.dataset.rendered = page;
  const fid = parseHash().params.get("finding");
  if (fid) openFindingById(fid);
}

// ------------------------------------------------------------------------------------------ scenario jobs

function readSeed() {
  const raw = ($("#seed").value || "").trim();
  if (!raw) return { ok: true, seed: null };
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0 || n > 2 ** 31 - 1) return { ok: false };
  return { ok: true, seed: n };
}

async function followJob(job, scenario, seed) {
  update({ job, jobScenario: scenario, jobSeed: seed });
  sessionSet(JOB_KEY, JSON.stringify({ id: job.job_id, scenario, seed }));
  let final;
  try {
    final = await pollJob(job, { onUpdate: (j) => update({ job: j }) });
  } catch (err) {
    toastError(err, "Lost contact with the running job");
    return;
  }
  sessionSet(JOB_KEY, null);
  if (final.status === "done") {
    clearCache();
    try {
      await refreshRuns();
    } catch (err) {
      toastError(err);
    }
    const r = state.run;
    toast(r?.headline || "Results are ready on every page.", {
      title: `${SCENARIO_LABEL[scenario] || "Scenario"} complete`,
      tone: r?.overall_disposition === "quarantine" ? "quarantine" : r?.overall_disposition === "review" ? "review" : "accept",
      timeout: 7000,
    });
    renderPage(currentPage || parseHash().page, parseHash().params);
  } else if (final.status === "error") {
    toast(final.error || "The scenario job failed.", { title: "Scenario run failed", tone: "quarantine", timeout: 9000 });
  }
}

export async function runScenario(scenario) {
  if (state.job && (state.job.status === "running" || state.job.status === "queued")) {
    toast("A scenario run is already in progress.", { tone: "review" });
    return;
  }
  const s = readSeed();
  if (!s.ok) {
    toast("Seed must be a non-negative whole number, or blank for the bundled demo data.", { title: "Invalid seed", tone: "review" });
    $("#seed").focus();
    return;
  }
  let job;
  try {
    job = await api.runScenario(scenario, s.seed);
  } catch (err) {
    toastError(err, err?.code === "job_busy" ? "Another job is running" : "Could not start the scenario");
    return;
  }
  followJob(job, scenario, s.seed);
}

async function resumeJob() {
  const raw = sessionGet(JOB_KEY);
  if (!raw) return;
  try {
    const saved = JSON.parse(raw);
    const job = await api.job(saved.id);
    if (job && (job.status === "running" || job.status === "queued")) followJob(job, saved.scenario, saved.seed ?? null);
    else sessionSet(JOB_KEY, null);
  } catch (_) {
    sessionSet(JOB_KEY, null);
  }
}

async function resetDemo() {
  const ok = await confirmModal({
    title: "Reset the demo?",
    message:
      "This clears all runs, results, inference logs, evidence artefacts and the audit log held by the workbench. The signing key is kept. This cannot be undone.",
    confirmLabel: "Reset demo",
    danger: true,
  });
  if (!ok) return;
  try {
    await api.reset();
  } catch (err) {
    toastError(err, "Reset failed");
    return;
  }
  clearCache();
  update({ job: null, adhocComparisons: [], adhocShifts: [] });
  sessionSet(JOB_KEY, null);
  try {
    await refreshRuns();
  } catch (err) {
    toastError(err);
  }
  toast("All runs and results were cleared. The signing key was kept.", { title: "Demo reset", tone: "accept" });
  renderPage(currentPage || "overview", parseHash().params);
}

// ------------------------------------------------------------------------------------------ environment

async function loadEnvironment() {
  try {
    const [meta, health] = await Promise.all([api.meta(), api.health()]);
    update({ meta, health, apiDown: false, metaError: null });
  } catch (err) {
    update({ apiDown: err instanceof ApiError && err.status === 0, metaError: err });
    if (!(err instanceof ApiError && err.status === 0)) toastError(err, "Could not load workbench metadata");
  }
  try {
    await refreshRuns();
  } catch (err) {
    if (!(err instanceof ApiError && err.status === 0)) toastError(err, "Could not load runs");
  }
}

let healthTimer = null;
function scheduleHealth() {
  clearTimeout(healthTimer);
  const waitingAssets = !state.health || !state.health.assets;
  healthTimer = setTimeout(
    async () => {
      try {
        const health = await api.health();
        const wasDown = state.apiDown;
        update({ health, apiDown: false });
        if (wasDown) {
          await loadEnvironment();
          renderPage(currentPage || parseHash().page, parseHash().params);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 0) update({ apiDown: true });
      }
      scheduleHealth();
    },
    waitingAssets || state.apiDown ? 3000 : 30000,
  );
}

// ------------------------------------------------------------------------------------------ global handlers

function installGlobalHandlers() {
  // skip link: focus the main region without changing the route hash
  const skip = document.querySelector(".skip-link");
  if (skip)
    skip.addEventListener("click", (ev) => {
      ev.preventDefault();
      $("#main").focus();
    });
  $("#run-clean").addEventListener("click", () => runScenario("clean"));
  $("#run-attack").addEventListener("click", () => runScenario("attack"));
  $("#reset").addEventListener("click", resetDemo);

  const menu = $("#menu-toggle");
  menu.addEventListener("click", () => {
    const sb = $("#sidebar");
    const open = !sb.classList.contains("menu-open");
    sb.classList.toggle("menu-open", open);
    menu.setAttribute("aria-expanded", open ? "true" : "false");
  });
  on($("#nav"), "click", "a", () => {
    $("#sidebar").classList.remove("menu-open");
    menu.setAttribute("aria-expanded", "false");
  });

  on(document, "click", "[data-copy]", async (ev, el) => {
    ev.preventDefault();
    ev.stopPropagation();
    const ok = await copyText(el.getAttribute("data-copy") || "");
    toast(ok ? "Copied to the clipboard." : "Copy failed — select the text and copy it manually.", {
      tone: ok ? "accept" : "review",
      timeout: 2200,
    });
  });
  on(document, "click", "[data-run-scenario]", (ev, el) => {
    ev.preventDefault();
    runScenario(el.getAttribute("data-run-scenario"));
  });
  on(document, "click", "[data-finding-id]", (ev, el) => {
    ev.preventDefault();
    const modal = el.closest(".modal-wrap");
    if (modal) {
      const close = modal.querySelector("[data-modal-close]");
      if (close) close.click();
    }
    openFindingById(el.getAttribute("data-finding-id"));
  });
  on(document, "click", "[data-view]", (ev, el) => {
    ev.preventDefault();
    openView(el.getAttribute("data-view"));
  });
  on(document, "click", "[data-dismiss-run]", () => {
    update({ job: null });
  });

  // Overlay images: fix the SVG viewBox from the natural size when the API did not provide it; mark failures.
  document.addEventListener(
    "load",
    (ev) => {
      const img = ev.target;
      if (!(img instanceof HTMLImageElement) || !img.hasAttribute("data-ov-img")) return;
      const svg = img.parentElement && img.parentElement.querySelector("svg[data-autobox]");
      if (svg && img.naturalWidth && img.naturalHeight) {
        svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
        svg.removeAttribute("data-autobox");
      }
    },
    true,
  );
  document.addEventListener(
    "error",
    (ev) => {
      const img = ev.target;
      if (!(img instanceof HTMLImageElement)) return;
      img.classList.add("is-broken");
      img.alt = img.alt || "image unavailable";
      if (img.parentElement && img.parentElement.classList.contains("ov")) img.parentElement.classList.add("broken");
    },
    true,
  );

  window.addEventListener("hashchange", route);
}

// ------------------------------------------------------------------------------------------ boot

async function boot() {
  initTheme();
  installGlobalHandlers();
  subscribe(() => renderShell());
  renderShell();
  await loadEnvironment();
  scheduleHealth();
  resumeJob();
  await renderPage();
}

boot();
