// Thin, centralised data-access layer for the CVIA Workbench API (docs/dev/API_CONTRACT.md).
// Every request the UI makes goes through this module, so integration fixes happen in one place.
// Response bodies are the pydantic models of cvia/core/schemas.py, returned unchanged.

import { sleep } from "./util.js";

/** API origin prefix. The UI is served by the same FastAPI app, so this stays "" (same origin). */
export const API_BASE = "";

export class ApiError extends Error {
  constructor(status, code, message, detail = null) {
    super(message || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = code || `http_${status}`;
    this.detail = detail;
  }
}

async function parseError(res) {
  let body = null;
  try {
    body = await res.json();
  } catch (_) {
    body = null;
  }
  // Contract envelope: {"error": {"code", "message"}}
  if (body && body.error && typeof body.error === "object") {
    return new ApiError(res.status, body.error.code, body.error.message, body);
  }
  // FastAPI default shapes ({"detail": "..."} or {"detail": [{msg, loc}]}) as a fallback.
  if (body && body.detail !== undefined) {
    const d = body.detail;
    const msg = Array.isArray(d)
      ? d.map((x) => `${(x.loc || []).join(".")}: ${x.msg}`).join("; ")
      : typeof d === "string"
        ? d
        : JSON.stringify(d);
    return new ApiError(res.status, `http_${res.status}`, msg, body);
  }
  return new ApiError(res.status, `http_${res.status}`, `${res.status} ${res.statusText || "request failed"}`, body);
}

async function request(method, path, { json, form, signal } = {}) {
  const init = { method, headers: { Accept: "application/json" }, cache: "no-store", signal };
  if (json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(json);
  } else if (form !== undefined) {
    init.body = form;
  }
  let res;
  try {
    res = await fetch(API_BASE + path, init);
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    throw new ApiError(0, "network_error", "The workbench API is not reachable.");
  }
  if (!res.ok) throw await parseError(res);
  if (res.status === 204) return null;
  const type = res.headers.get("content-type") || "";
  if (!type.includes("json")) return res.text();
  return res.json();
}

const get = (path, opts) => request("GET", path, opts);

function formOf(fields) {
  const fd = new FormData();
  for (const [k, v] of Object.entries(fields)) {
    if (v === null || v === undefined || v === "") continue;
    if (v instanceof Blob) fd.append(k, v, v.name || k);
    else fd.append(k, String(v));
  }
  return fd;
}
const post = (path, json, opts = {}) => request("POST", path, { ...opts, json });
const enc = encodeURIComponent;

/** GET that maps 404 to null (e.g. "no run yet"). */
async function getOrNull(path) {
  try {
    return await get(path);
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

export const api = {
  // system
  health: () => get("/api/health"),
  meta: () => get("/api/meta"),
  reset: () => post("/api/reset", {}),

  // scenarios, jobs, runs
  runScenario: (scenario, seed = null) => post(`/api/scenarios/${enc(scenario)}/run`, { seed }),
  job: (jobId) => get(`/api/jobs/${enc(jobId)}`),
  runs: () => get("/api/runs"),
  latestRun: () => getOrNull("/api/runs/latest"),
  run: (runId) => get(`/api/runs/${enc(runId)}`),

  // dataset audit
  audit: (auditId) => get(`/api/audits/${enc(auditId)}`),

  // models
  models: () => get("/api/models"),
  compareModels: ({ reference_id, candidate_id, access_level, trigger_audit_id = null }) =>
    post("/api/models/compare", { reference_id, candidate_id, access_level, trigger_audit_id }),
  comparison: (id) => get(`/api/comparisons/${enc(id)}`),
  battery: () => get("/api/battery"),

  // provenance
  provenance: () => get("/api/provenance"),
  infer: ({ model_id, battery_id }) => post("/api/provenance/infer", { model_id, battery_id }),
  verify: (records = null) => post("/api/provenance/verify", { records }),
  tamper: (kind, target_sequence = null) => post("/api/provenance/tamper", { kind, target_sequence }),

  // shift
  shiftSets: () => get("/api/shift/sets"),
  assessShift: (batch) => post("/api/shift/assess", { batch }),
  shift: (id) => get(`/api/shift/${enc(id)}`),

  // uploads (multipart; the browser sets the boundary)
  uploadAudit: (file, name = "") => request("POST", "/api/audits", { form: formOf({ file, name }) }),
  uploadModel: (file, name = "", access_level = "black_box") =>
    request("POST", "/api/models", { form: formOf({ file, name, access_level }) }),
  assessShiftUpload: (file) => request("POST", "/api/shift/assess", { form: formOf({ file }) }),
  verifyUpload: (file) => request("POST", "/api/provenance/verify", { form: formOf({ file }) }),

  // reports & audit log
  report: (runId) => get(`/api/reports/${enc(runId)}`),
  auditLog: () => get("/api/audit-log"),
  scenarioKey: (name) => get(`/api/scenario-keys/${enc(name)}`),
};

/** Download / link targets (plain URLs used in <a href download>). */
export const urls = {
  provenanceExport: () => `${API_BASE}/api/provenance/export`,
  publicKey: () => `${API_BASE}/api/provenance/public_key.pem`,
  reportFile: (runId, file) => `${API_BASE}/api/reports/${enc(runId)}/${file}`,
  batteryImage: (inputId) => `${API_BASE}/api/battery/${enc(inputId)}.png`,
};

/**
 * Resolve an asset URI returned by the API (e.g. "/api/audits/<id>/images/<key>") to a URL the page may load.
 * Only same-origin absolute paths and inline raster data URIs are accepted; anything else resolves to "".
 */
export function assetUrl(uri) {
  if (typeof uri !== "string" || !uri) return "";
  if (/^\/(?!\/)/.test(uri) && !/[\s"'<>\\]/.test(uri)) return API_BASE + uri;
  if (/^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=]+$/.test(uri)) return uri;
  return "";
}

/** Only image-serving API paths (used to decide whether an AssetRef opens the image viewer). */
export function isImageUri(uri) {
  if (typeof uri !== "string") return false;
  return (
    /^\/api\/(audits\/[^/]+\/images\/|battery\/|shift\/sets\/[^/]+\/images\/)/.test(uri) ||
    /^\/api\/artifacts\/.+\.(png|jpe?g|gif|webp)$/i.test(uri) ||
    /^data:image\//.test(uri)
  );
}

/**
 * Poll a job until it is done or failed. `onUpdate(job)` is called after every poll.
 * Resolves with the final JobStatus; rejects on network errors (after a few retries).
 */
export async function pollJob(job, { onUpdate, interval = 600, isCancelled } = {}) {
  let current = job;
  let failures = 0;
  if (onUpdate) onUpdate(current);
  while (current && current.status !== "done" && current.status !== "error") {
    await sleep(interval);
    if (isCancelled && isCancelled()) return current;
    try {
      current = await api.job(current.job_id);
      failures = 0;
    } catch (err) {
      failures += 1;
      if (failures >= 5) throw err;
      continue;
    }
    if (onUpdate) onUpdate(current);
  }
  return current;
}
