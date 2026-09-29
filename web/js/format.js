// Formatting helpers and display labels. Labels translate machine enums into words; they never invent values.

import { isNum } from "./util.js";

export const DASH = "—";

const LOCALE = "en-IN";

/** Adaptive number formatting: integers stay integers, small values keep 3 significant digits. */
export function fmtNum(v, digits = null) {
  if (v === null || v === undefined || v === "") return DASH;
  if (typeof v === "string") {
    const n = Number(v);
    if (!Number.isFinite(n)) return v;
    v = n;
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (!isNum(v)) return String(v);
  if (digits !== null) return v.toLocaleString(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  if (Number.isInteger(v)) return v.toLocaleString(LOCALE);
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1000) return v.toLocaleString(LOCALE, { maximumFractionDigits: 0 });
  if (a >= 100) return v.toLocaleString(LOCALE, { maximumFractionDigits: 1 });
  if (a >= 1) return v.toLocaleString(LOCALE, { maximumFractionDigits: 3 });
  if (a >= 0.001) return String(Number(v.toPrecision(3)));
  return v.toExponential(2);
}

export function fmtInt(v) {
  return isNum(v) ? Math.round(v).toLocaleString(LOCALE) : DASH;
}

/** Fraction in [0,1] -> percent string. */
export function fmtPct(v, digits = 1) {
  if (!isNum(v)) return DASH;
  const p = v * 100;
  const d = Math.abs(p) >= 99.95 || p === 0 ? 0 : digits;
  return `${p.toFixed(d)}%`;
}

/** p-value */
export function fmtP(p) {
  if (!isNum(p)) return DASH;
  if (p === 0) return "0";
  if (p < 0.001) {
    const [mant, exp] = p.toExponential(1).split("e");
    const SUP = { "-": "⁻", "+": "", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
    return `${mant} × 10${exp.split("").map((ch) => SUP[ch] ?? ch).join("")}`;
  }
  return String(Number(p.toPrecision(2)));
}

export function fmtScore(v) {
  return isNum(v) ? v.toFixed(1) : DASH;
}

export function fmtSec(s) {
  if (!isNum(s)) return DASH;
  if (s < 0.01) return `${(s * 1000).toFixed(1)} ms`;
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 60) return `${s.toFixed(s < 10 ? 2 : 1)} s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s - m * 60);
  return `${m} min ${r} s`;
}

export function fmtBytes(n) {
  if (!isNum(n)) return DASH;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MiB`;
  return `${(n / 1024 / 1024 / 1024).toFixed(2)} GiB`;
}

/** ISO timestamp -> "2026-09-28 10:00:00 UTC" (UTC for auditability). */
export function fmtTime(iso, { seconds = true } = {}) {
  if (!iso || typeof iso !== "string") return DASH;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n) => String(n).padStart(2, "0");
  const base = `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(
    d.getUTCMinutes(),
  )}`;
  return `${base}${seconds ? `:${pad(d.getUTCSeconds())}` : ""} UTC`;
}

export function fmtClock(iso) {
  if (!iso || typeof iso !== "string") return DASH;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}.${String(
    d.getUTCMilliseconds(),
  ).padStart(3, "0")}`;
}

export function shortHash(h, head = 10, tail = 6) {
  if (!h || typeof h !== "string") return DASH;
  if (h.length <= head + tail + 1) return h;
  return `${h.slice(0, head)}…${h.slice(-tail)}`;
}

export function humanize(s) {
  if (s === null || s === undefined) return DASH;
  const t = String(s).replace(/[_.]+/g, " ").replace(/\s+/g, " ").trim();
  return t ? t.charAt(0).toUpperCase() + t.slice(1) : DASH;
}

export function plural(n, word, pluralWord = null) {
  const w = n === 1 ? word : pluralWord || `${word}s`;
  return `${fmtInt(n)} ${w}`;
}

export function fmtBBox(b) {
  if (!Array.isArray(b) || b.length < 4) return DASH;
  return `[${b.map((x) => fmtNum(Number(x), Number.isInteger(Number(x)) ? 0 : 1)).join(", ")}]`;
}

/** Generic value formatting for measurements / table cells. */
export function fmtValue(v, unit = null) {
  if (v === null || v === undefined) return DASH;
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") {
    const s = fmtNum(v);
    return unit && unit !== "fraction" ? `${s} ${unit}` : s;
  }
  if (Array.isArray(v)) return v.map((x) => fmtValue(x)).join(", ");
  if (typeof v === "object") {
    try {
      return JSON.stringify(v);
    } catch (_) {
      return String(v);
    }
  }
  return String(v);
}

export function detectionsSummary(dets) {
  if (!Array.isArray(dets)) return DASH;
  if (!dets.length) return "no detections";
  const counts = new Map();
  for (const d of dets) counts.set(d?.label ?? "?", (counts.get(d?.label ?? "?") || 0) + 1);
  const parts = Array.from(counts.entries()).map(([k, n]) => (n > 1 ? `${k} ×${n}` : k));
  return `${dets.length}: ${parts.join(", ")}`;
}

export const COMPARATOR_SYMBOL = { ">": ">", ">=": "≥", "<": "<", "<=": "≤", "==": "=", "!=": "≠" };

export function compare(value, comparator, threshold) {
  if (!isNum(value) || !isNum(threshold) || !comparator) return null;
  switch (comparator) {
    case ">":
      return value > threshold;
    case ">=":
      return value >= threshold;
    case "<":
      return value < threshold;
    case "<=":
      return value <= threshold;
    case "==":
      return value === threshold;
    case "!=":
      return value !== threshold;
    default:
      return null;
  }
}

// ------------------------------------------------------------------------------------------ labels

export const SEVERITIES = ["critical", "high", "medium", "low", "info"];
export const SEVERITY_RANK = { info: 0, low: 1, medium: 2, high: 3, critical: 4 };
export const DISPOSITION_RANK = { accept: 0, review: 1, quarantine: 2 };

export const DISPOSITION_LABEL = { accept: "Accept", review: "Review", quarantine: "Quarantine" };
export const STATUS_LABEL = { computed: "Computed", not_assessed: "Not assessed", error: "Error" };
export const BAND_TONE = { low: "accept", elevated: "review", high: "quarantine" };

export const ACCESS_LABEL = {
  data: "Data",
  artifact: "Artifact-only",
  black_box: "Black-box",
  white_box: "White-box",
  records: "Signed records",
};

export const MODEL_VERDICT = {
  identical: { label: "Identical artifact", tone: "accept" },
  equivalent_behaviour: { label: "Equivalent behaviour", tone: "info" },
  substituted: { label: "Substituted model", tone: "quarantine" },
  modified: { label: "Modified model", tone: "quarantine" },
  inconclusive: { label: "Inconclusive", tone: "review" },
};

export const SHIFT_VERDICT = {
  no_material_shift: { label: "No material shift", tone: "accept" },
  environmental_drift: { label: "Environmental drift", tone: "info" },
  manipulation_indicators: { label: "Manipulation indicators", tone: "quarantine" },
  unexplained_shift: { label: "Unexplained shift", tone: "review" },
};

export const CHECK_ORDER = [
  "schema",
  "key",
  "signature",
  "record_hash",
  "output_digest",
  "config_digest",
  "chain_link",
  "sequence",
  "replay",
  "model_approved",
  "input_digest",
  "reexecution",
  "checkpoint",
];

export const CHECK_LABEL = {
  schema: "Schema",
  key: "Key id",
  signature: "Signature",
  record_hash: "Record hash",
  output_digest: "Output digest",
  config_digest: "Config digest",
  chain_link: "Chain link",
  sequence: "Sequence",
  replay: "Replay",
  model_approved: "Model approved",
  input_digest: "Input digest",
  reexecution: "Re-execution",
  checkpoint: "Checkpoint",
};

export const TAMPER_KINDS = [
  { kind: "alter_output", label: "Alter output" },
  { kind: "swap_model", label: "Swap model digest" },
  { kind: "alter_config", label: "Alter config" },
  { kind: "replay", label: "Replay record" },
  { kind: "break_chain", label: "Delete record" },
];

export const SCENARIO_LABEL = { clean: "Clean scenario", attack: "Attack scenario", custom: "Custom run" };

export function scenarioLabel(run) {
  if (!run) return DASH;
  const s = SCENARIO_LABEL[run.scenario] || humanize(run.scenario);
  return run.seed !== null && run.seed !== undefined ? `${s} · seed ${run.seed}` : `${s} · bundled data`;
}
