// Stepper: job steps (JobStep: key, label, status, duration_s, detail) with status icons and durations.

import { html, arr, isNum } from "../util.js";
import { fmtSec, humanize } from "../format.js";
import { stepIcon } from "./icons.js";

const STATUS_TEXT = { pending: "Pending", running: "Running…", done: "Done", error: "Failed", skipped: "Skipped" };

export function stepper(steps, { vertical = false, label = "Progress" } = {}) {
  const list = arr(steps);
  if (!list.length) return html`<div class="muted small">Waiting for the job to report its steps…</div>`;
  return html`<ol class="stepper ${vertical ? "vertical" : ""}" aria-label="${label}">
    ${list.map((s) => {
      const st = s?.status || "pending";
      const meta = [STATUS_TEXT[st] || humanize(st), isNum(s?.duration_s) ? fmtSec(s.duration_s) : ""].filter(Boolean).join(" · ");
      return html`<li class="${st}" title="${s?.detail || s?.label || ""}">
        <span class="s-ico" aria-hidden="true">${stepIcon(st)}</span>
        <span class="s-label">${s?.label || humanize(s?.key)}</span>
        <span class="s-meta">${meta}${s?.detail && st !== "running" ? html` · ${s.detail}` : ""}</span>
      </li>`;
    })}
  </ol>`;
}
