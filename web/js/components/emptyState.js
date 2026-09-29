// Empty, loading and error states.

import { html } from "../util.js";
import { icons } from "./icons.js";

/**
 * EmptyState. `scenario` = "attack" | "clean" | "either" adds buttons that start that scenario
 * (handled by the app-level [data-run-scenario] listener).
 */
export function emptyState({ title = "No results yet", message = "", scenario = "either", icon = null, action = "", compact = false } = {}) {
  const buttons =
    scenario === null
      ? ""
      : html`<div class="row" style="justify-content:center;margin-top:6px">
          ${scenario === "either" || scenario === "clean"
            ? html`<button type="button" class="btn" data-run-scenario="clean">${icons.play()} Run Clean Scenario</button>`
            : ""}
          ${scenario === "either" || scenario === "attack"
            ? html`<button type="button" class="btn btn-attack" data-run-scenario="attack">${icons.play()} Run Attack Scenario</button>`
            : ""}
        </div>`;
  return html`<div class="empty ${compact ? "compact" : ""}">
    <div class="e-icon">${icon || icons.scan()}</div>
    <h3>${title}</h3>
    ${message ? html`<p>${message}</p>` : ""}
    ${buttons}
    ${action}
  </div>`;
}

export function loading(text = "Loading…") {
  return html`<div class="loading" role="status" aria-live="polite"><span class="spinner"></span><span>${text}</span></div>`;
}

export function errorState(err, { title = "Could not load this view", retry = true } = {}) {
  const code = err && err.code ? err.code : "";
  const msg = err && err.message ? err.message : String(err || "Unknown error");
  return html`<div class="error-state" role="alert">
    <span style="color:var(--quarantine)">${icons.alert()}</span>
    <div class="stack gap-8" style="gap:6px">
      <strong>${title}</strong>
      <span class="muted">${msg}</span>
      ${code ? html`<span class="code-tag">${code}</span>` : ""}
      ${retry ? html`<div><button type="button" class="btn btn-sm" data-action="retry">${icons.refresh()} Retry</button></div>` : ""}
    </div>
  </div>`;
}
