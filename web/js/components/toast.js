// Toast notifications (aria-live region). API errors ({"error":{"code","message"}}) are surfaced here.

import { html, setHTML } from "../util.js";
import { icons } from "./icons.js";

function region() {
  let el = document.getElementById("toasts");
  if (!el) {
    el = document.createElement("div");
    el.id = "toasts";
    el.className = "toasts";
    el.setAttribute("aria-live", "polite");
    document.body.appendChild(el);
  }
  return el;
}

export function toast(message, { title = "", tone = "info", timeout = 5200 } = {}) {
  const el = document.createElement("div");
  el.className = `toast t-${tone}`;
  el.setAttribute("role", tone === "quarantine" ? "alert" : "status");
  setHTML(
    el,
    html`<div>
        ${title ? html`<div class="t-title">${title}</div>` : ""}
        <div class="t-msg">${message}</div>
      </div>
      <button type="button" class="btn btn-ghost btn-icon btn-sm" aria-label="Dismiss notification">${icons.close()}</button>`,
  );
  // grid: stripe (::before) + content + button
  const dismiss = () => {
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 160);
  };
  el.querySelector("button").addEventListener("click", dismiss);
  region().appendChild(el);
  if (timeout) setTimeout(dismiss, timeout);
  return dismiss;
}

export function toastError(err, title = "Request failed") {
  const code = err && err.code ? ` (${err.code})` : "";
  const msg = err && err.message ? err.message : String(err || "Unknown error");
  return toast(`${msg}${code}`, { title, tone: "quarantine", timeout: 8000 });
}
