// Right slide-in drawer (~740 px). Esc / × / scrim click close it; focus is trapped while open and returned to
// the opener afterwards. One drawer at a time; opening another replaces its content.

import { html, setHTML, trapFocus, $, prefersReducedMotion } from "../util.js";
import { icons } from "./icons.js";

let els = null;
let current = null; // { onClose, opener }

function ensure() {
  if (els) return els;
  const scrim = document.createElement("div");
  scrim.className = "scrim";
  scrim.hidden = true;
  const drawer = document.createElement("aside");
  drawer.className = "drawer";
  drawer.hidden = true;
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-modal", "true");
  drawer.setAttribute("aria-labelledby", "drawer-title");
  setHTML(
    drawer,
    html`<div class="drawer-head">
        <div style="flex:1;min-width:0">
          <div class="drawer-kicker" id="drawer-kicker"></div>
          <h2 id="drawer-title" tabindex="-1"></h2>
          <div id="drawer-headx" class="row gap-8 mt-8"></div>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" data-drawer-close aria-label="Close evidence panel">${icons.close()}</button>
      </div>
      <div class="drawer-body" id="drawer-body"></div>`,
  );
  document.body.appendChild(scrim);
  document.body.appendChild(drawer);
  scrim.addEventListener("click", () => closeDrawer());
  drawer.addEventListener("click", (ev) => {
    if (ev.target instanceof Element && ev.target.closest("[data-drawer-close]")) closeDrawer();
  });
  drawer.addEventListener("keydown", (ev) => {
    if (document.querySelector(".modal-wrap")) return; // a modal on top handles its own keys
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeDrawer();
    } else trapFocus(drawer, ev);
  });
  els = { scrim, drawer };
  return els;
}

export function isDrawerOpen() {
  return !!current;
}

/**
 * @param {{kicker?:string, title:string, head?:any, body:any, onClose?:()=>void}} o  (head/body are SafeHtml)
 */
export function openDrawer({ kicker = "", title = "", head = "", body = html``, onClose = null } = {}) {
  const { scrim, drawer } = ensure();
  const opener = current ? current.opener : document.activeElement;
  current = { onClose, opener };
  setHTML($("#drawer-kicker", drawer), html`${kicker}`);
  setHTML($("#drawer-title", drawer), html`${title}`);
  setHTML($("#drawer-headx", drawer), head ? html`${head}` : html``);
  const bodyEl = $("#drawer-body", drawer);
  setHTML(bodyEl, body);
  bodyEl.scrollTop = 0;
  scrim.hidden = false;
  drawer.hidden = false;
  requestAnimationFrame(() => {
    scrim.classList.add("open");
    drawer.classList.add("open");
    $("#drawer-title", drawer).focus({ preventScroll: true });
  });
  return bodyEl;
}

export function closeDrawer({ silent = false } = {}) {
  if (!els || !current) return;
  const { scrim, drawer } = els;
  const { onClose, opener } = current;
  current = null;
  scrim.classList.remove("open");
  drawer.classList.remove("open");
  const hide = () => {
    if (current) return; // re-opened meanwhile
    scrim.hidden = true;
    drawer.hidden = true;
  };
  if (prefersReducedMotion()) hide();
  else setTimeout(hide, 240);
  if (opener && typeof opener.focus === "function" && document.contains(opener)) opener.focus({ preventScroll: true });
  if (!silent && onClose) onClose();
}

export function drawerBody() {
  return els ? $("#drawer-body", els.drawer) : null;
}
