// In-page modal dialog (never window.alert/confirm). Focus-trapped, Esc closes, focus returns to the opener.

import { html, setHTML, trapFocus, focusables, uid, $ } from "../util.js";
import { icons } from "./icons.js";

/**
 * Open a modal. Resolves with the `value` of the action button pressed, or null when dismissed.
 * @param {{title:string, body:any, wide?:boolean, actions?:Array<{label:string,value:any,tone?:string,autofocus?:boolean}>, onMount?:(el:HTMLElement)=>void}} o
 */
export function openModal({ title, kicker = "", body, wide = false, actions = [], onMount = null } = {}) {
  return new Promise((resolve) => {
    const opener = document.activeElement;
    const id = uid("modal");
    const wrap = document.createElement("div");
    wrap.className = "modal-wrap";
    setHTML(
      wrap,
      html`<div class="modal ${wide ? "wide" : ""}" role="dialog" aria-modal="true" aria-labelledby="${id}-t">
        <div class="modal-head">
          <div>
            ${kicker ? html`<div class="drawer-kicker">${kicker}</div>` : ""}
            <h2 id="${id}-t">${title}</h2>
          </div>
          <button type="button" class="btn btn-ghost btn-icon" data-modal-close aria-label="Close dialog">${icons.close()}</button>
        </div>
        <div class="modal-body">${body}</div>
        ${actions.length
          ? html`<div class="modal-foot">
              ${actions.map(
                (a, i) =>
                  html`<button type="button" class="btn ${a.tone === "primary" ? "btn-primary" : a.tone === "danger" ? "btn-danger" : ""}" data-modal-action="${i}">${a.label}</button>`,
              )}
            </div>`
          : ""}
      </div>`,
    );
    let done = false;
    const close = (value) => {
      if (done) return;
      done = true;
      wrap.classList.remove("open");
      document.removeEventListener("keydown", onKey, true);
      setTimeout(() => wrap.remove(), 180);
      if (opener && typeof opener.focus === "function" && document.contains(opener)) opener.focus();
      resolve(value);
    };
    const onKey = (ev) => {
      // only the topmost modal reacts
      const all = document.querySelectorAll(".modal-wrap");
      if (all[all.length - 1] !== wrap) return;
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        close(null);
      } else trapFocus(wrap, ev);
    };
    wrap.addEventListener("click", (ev) => {
      if (ev.target === wrap) close(null);
      const c = ev.target instanceof Element ? ev.target.closest("[data-modal-close]") : null;
      if (c) close(null);
      const a = ev.target instanceof Element ? ev.target.closest("[data-modal-action]") : null;
      if (a) close(actions[Number(a.getAttribute("data-modal-action"))]?.value ?? null);
    });
    document.addEventListener("keydown", onKey, true);
    document.body.appendChild(wrap);
    if (onMount) onMount(wrap, close);
    requestAnimationFrame(() => {
      wrap.classList.add("open");
      const preferred = actions.findIndex((a) => a.autofocus);
      const target =
        preferred >= 0
          ? $(`[data-modal-action="${preferred}"]`, wrap)
          : !actions.length
            ? $("[data-modal-close]", wrap)
            : focusables(wrap).find((el) => !el.hasAttribute("data-modal-close")) || $("[data-modal-close]", wrap);
      if (target) target.focus();
    });
  });
}

export async function confirmModal({ title, message, confirmLabel = "Confirm", cancelLabel = "Cancel", danger = false }) {
  const v = await openModal({
    title,
    body: html`<p class="muted" style="margin:0">${message}</p>`,
    actions: [
      { label: cancelLabel, value: false, autofocus: true },
      { label: confirmLabel, value: true, tone: danger ? "danger" : "primary" },
    ],
  });
  return v === true;
}
