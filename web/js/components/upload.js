// Small file-upload form (file input + optional extra fields + submit), used for the contract's multipart endpoints.

import { html, $, isNum } from "../util.js";
import { fmtBytes } from "../format.js";
import { state } from "../state.js";
import { icons } from "./icons.js";

/** Upload size hint from GET /api/meta limits (if the API reports it). */
export function uploadLimitHint(key = "max_upload_bytes") {
  const v = state.meta?.limits?.[key];
  return isNum(v) ? `Maximum size ${fmtBytes(v)}.` : "";
}

export function uploadForm({ id, accept, label, button = "Upload", hint = "", extra = "" }) {
  return html`<form class="stack" style="gap:10px" data-upload="${id}" novalidate>
    <div class="field">
      <label for="${id}-file">${label}</label>
      <input class="input" type="file" id="${id}-file" accept="${accept}" required/>
    </div>
    ${extra}
    <div class="row">
      <button type="submit" class="btn">${icons.upload()} ${button}</button>
      ${hint ? html`<span class="muted small">${hint}</span>` : ""}
    </div>
    <div data-upload-status></div>
  </form>`;
}

/**
 * Bind an upload form. onSubmit(file, form) must return a promise; the submit button is disabled meanwhile.
 */
export function bindUpload(root, id, onSubmit) {
  const form = root.querySelector(`[data-upload="${id}"]`);
  if (!form) return;
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const input = $(`#${id}-file`, form);
    const file = input && input.files && input.files[0];
    if (!file) {
      input && input.focus();
      return;
    }
    const btn = form.querySelector('button[type="submit"]');
    btn.disabled = true;
    try {
      await onSubmit(file, form);
    } finally {
      if (document.contains(btn)) btn.disabled = false;
    }
  });
}
