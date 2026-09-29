// Application state: environment facts, the latest run, the current scenario job, and per-session caches of
// API results. Nothing here is ever synthesised — it only holds what the API returned.

import { api, ApiError } from "./api.js";

const listeners = new Set();

export const state = {
  meta: null, // GET /api/meta
  health: null, // GET /api/health
  apiDown: false,
  run: null, // latest RunSummary (GET /api/runs/latest) or null
  runs: [], // GET /api/runs (newest first)
  job: null, // current / last scenario JobStatus in this session
  jobScenario: null,
  jobStartedAt: null,
  adhocComparisons: [], // comparison ids created from the Model page in this session
  adhocShifts: [], // shift ids created from the Shift page in this session
};

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function update(patch) {
  Object.assign(state, patch);
  for (const fn of listeners) {
    try {
      fn(state);
    } catch (err) {
      console.error(err); // a broken listener must not break the others
    }
  }
}

// ------------------------------------------------------------------------------------------ result cache

const cache = new Map();

/** Memoise an API loader per key; failed loads are evicted so they can be retried. */
export function cached(key, loader) {
  if (!cache.has(key)) {
    const p = loader().catch((err) => {
      cache.delete(key);
      throw err;
    });
    cache.set(key, p);
  }
  return cache.get(key);
}

export function invalidate(key) {
  cache.delete(key);
}

export function clearCache() {
  cache.clear();
  findings.clear();
}

export const load = {
  audit: (id) => cached(`audit:${id}`, () => api.audit(id)),
  comparison: (id) => cached(`cmp:${id}`, () => api.comparison(id)),
  shift: (id) => cached(`shift:${id}`, () => api.shift(id)),
  report: (runId) => cached(`report:${runId}`, () => api.report(runId)),
  models: () => cached("models", () => api.models()),
  battery: () => cached("battery", () => api.battery()),
  shiftSets: () => cached("shiftSets", () => api.shiftSets()),
};

// ------------------------------------------------------------------------------------------ findings registry

const findings = new Map();

/** Register findings so any view (and deep links) can open them in the evidence drawer. */
export function registerFindings(list, context = {}) {
  if (!Array.isArray(list)) return;
  for (const f of list) {
    if (f && typeof f.id === "string") findings.set(f.id, { finding: f, context });
  }
}

export function getFinding(id) {
  return findings.get(id) || null;
}

// ------------------------------------------------------------------------------------------ runs

export async function refreshRuns() {
  let run = null;
  let runs = [];
  try {
    run = await api.latestRun();
  } catch (err) {
    if (!(err instanceof ApiError) || err.status !== 404) throw err;
  }
  try {
    const r = await api.runs();
    runs = Array.isArray(r) ? r : [];
  } catch (_) {
    runs = run ? [run] : [];
  }
  update({ run, runs });
  return run;
}

/** Which workflow steps have results in the current (latest) run. */
export function stepAvailability(run) {
  return {
    overview: !!run,
    dataset: !!run?.dataset_audit_id,
    contributors: !!run?.dataset_audit_id,
    model: !!run?.model_comparison_id,
    inference: !!run?.provenance_log_id,
    shift: Array.isArray(run?.shift_ids) && run.shift_ids.length > 0,
    report: !!run?.report_id,
  };
}
