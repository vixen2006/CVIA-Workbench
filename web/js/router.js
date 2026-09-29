// Hash router: #/overview, #/dataset?finding=<id>, ...

export const ROUTES = [
  { id: "overview", label: "Overview", step: 1, jobSteps: ["load"] },
  { id: "dataset", label: "Dataset Audit", step: 2, jobSteps: ["audit"] },
  { id: "contributors", label: "Contributor Evidence", step: 3, jobSteps: ["audit"] },
  { id: "model", label: "Model Comparison", step: 4, jobSteps: ["model"] },
  { id: "inference", label: "Inference Verification", step: 5, jobSteps: ["provenance"] },
  { id: "shift", label: "Shift Assessment", step: 6, jobSteps: ["shift"] },
  { id: "report", label: "Assurance Report", step: 7, jobSteps: ["report"] },
];

export const DEFAULT_ROUTE = "overview";

export function parseHash(hash = window.location.hash) {
  const h = (hash || "").replace(/^#\/?/, "");
  const q = h.indexOf("?");
  const path = (q >= 0 ? h.slice(0, q) : h).replace(/\/+$/, "");
  const params = new URLSearchParams(q >= 0 ? h.slice(q + 1) : "");
  const route = ROUTES.find((r) => r.id === path) ? path : DEFAULT_ROUTE;
  return { page: route, params };
}

export function hrefFor(page, params = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== "") qs.set(k, String(v));
  const s = qs.toString();
  return `#/${page}${s ? `?${s}` : ""}`;
}

export function navigate(page, params = {}) {
  const target = hrefFor(page, params);
  if (window.location.hash === target) window.dispatchEvent(new HashChangeEvent("hashchange"));
  else window.location.hash = target;
}

/** Change one query parameter without triggering a re-render (history.replaceState does not fire hashchange). */
export function setParam(key, value) {
  const { page, params } = parseHash();
  if (value === null || value === undefined || value === "") params.delete(key);
  else params.set(key, String(value));
  const s = params.toString();
  const url = `${window.location.pathname}${window.location.search}#/${page}${s ? `?${s}` : ""}`;
  try {
    window.history.replaceState(null, "", url);
  } catch (_) {
    /* ignore (sandboxed iframes) */
  }
}
