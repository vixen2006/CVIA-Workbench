// Badges and chips. Colour always comes with a text label (never colour alone).

import { html } from "../util.js";
import {
  ACCESS_LABEL,
  BAND_TONE,
  DISPOSITION_LABEL,
  MODEL_VERDICT,
  SHIFT_VERDICT,
  STATUS_LABEL,
  fmtNum,
  humanize,
} from "../format.js";

const TONES = new Set([
  "accept",
  "review",
  "quarantine",
  "info",
  "low",
  "medium",
  "high",
  "critical",
  "muted",
  "accent",
]);

export function badge(text, tone = "muted", { title = "", size = "", solid = false, dot = true } = {}) {
  const t = TONES.has(tone) ? tone : "muted";
  const cls = ["badge", `t-${t}`, size, solid ? "solid" : "", dot ? "" : "no-dot"].filter(Boolean).join(" ");
  return html`<span class="${cls}" title="${title || ""}">${text}</span>`;
}

export function dispositionBadge(d, opts = {}) {
  if (!d) return badge("No disposition", "muted", opts);
  return badge(DISPOSITION_LABEL[d] || humanize(d), TONES.has(d) ? d : "muted", {
    title: `Disposition: ${DISPOSITION_LABEL[d] || d}`,
    ...opts,
  });
}

export function severityBadge(s, opts = {}) {
  if (!s) return "";
  return badge(humanize(s), TONES.has(s) ? s : "muted", {
    title: `Severity: ${s}`,
    solid: s === "critical",
    ...opts,
  });
}

export function statusBadge(s, reason = "", opts = {}) {
  if (!s) return "";
  const tone = s === "computed" ? "accent" : s === "error" ? "quarantine" : "muted";
  return badge(STATUS_LABEL[s] || humanize(s), tone, { title: reason || STATUS_LABEL[s] || s, ...opts });
}

export function confidenceBadge(c) {
  if (typeof c !== "number") return "";
  return html`<span class="chip" title="Detector confidence">confidence <b>${fmtNum(c, 2)}</b></span>`;
}

export function bandBadge(band, opts = {}) {
  if (!band) return "";
  return badge(`${humanize(band)} risk`, BAND_TONE[band] || "muted", opts);
}

const OUTCOME_TONE = { match: "accept", pass: "accept", mismatch: "quarantine", fail: "quarantine", warn: "review", info: "info" };

export function outcomeBadge(o) {
  if (!o) return badge("—", "muted", { dot: false });
  return badge(humanize(o), OUTCOME_TONE[o] || "muted");
}

export function accessChip(level) {
  if (!level) return "";
  return html`<span class="chip" title="Access required">${ACCESS_LABEL[level] || humanize(level)}</span>`;
}

export function modelVerdictBadge(v, opts = {}) {
  const m = MODEL_VERDICT[v] || { label: humanize(v), tone: "muted" };
  return badge(m.label, m.tone, opts);
}

export function shiftVerdictBadge(v, opts = {}) {
  const m = SHIFT_VERDICT[v] || { label: humanize(v), tone: "muted" };
  return badge(m.label, m.tone, opts);
}

export function approvedChip(approved) {
  return approved
    ? badge("Approved", "accept", { title: "SHA-256 is in the approved model registry" })
    : badge("Not approved", "quarantine", { title: "SHA-256 is not in the approved model registry" });
}

export function chip(text, { mono = false, title = "", tone = "" } = {}) {
  const cls = ["chip", mono ? "mono" : "", tone ? `tone t-${tone}` : ""].filter(Boolean).join(" ");
  return html`<span class="${cls}" title="${title}">${text}</span>`;
}

export function boolBadge(v, yes = "Yes", no = "No", { yesTone = "accept", noTone = "quarantine" } = {}) {
  if (v === null || v === undefined) return badge("—", "muted", { dot: false });
  return v ? badge(yes, yesTone) : badge(no, noTone);
}
