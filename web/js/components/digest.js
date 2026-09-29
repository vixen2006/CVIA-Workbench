// Digest: short monospace hash, full value in the title attribute, copy button (clipboard via app-level handler).

import { html } from "../util.js";
import { shortHash } from "../format.js";
import { icons } from "./icons.js";

export function copyButton(value, label = "Copy") {
  if (value === null || value === undefined || value === "") return "";
  return html`<button type="button" class="copy-btn" data-copy="${value}" aria-label="${label}" title="${label}">${icons.copy()}</button>`;
}

export function digest(value, { label = "", full = false, head = 10, tail = 6 } = {}) {
  if (!value) return html`<span class="muted">—</span>`;
  const shown = full ? value : shortHash(value, head, tail);
  return html`<span class="digest ${full ? "full" : ""}" title="${value}">
    ${label ? html`<span class="lbl">${label}</span>` : ""}<span class="val">${shown}</span>${copyButton(value, `Copy ${label || "digest"}`)}
  </span>`;
}

/** A code block with a copy button. */
export function codeBlock(text, { cls = "" } = {}) {
  return html`<div class="code-block"><pre class="code ${cls}">${text}</pre>${copyButton(text, "Copy to clipboard")}</div>`;
}

/** A shell command line with a copy button. */
export function commandLine(cmd) {
  return html`<div class="cmd"><code>${cmd}</code>${copyButton(cmd, "Copy command")}</div>`;
}
