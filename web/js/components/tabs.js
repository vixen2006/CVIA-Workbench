// Tabs (WAI-ARIA tabs pattern): arrow keys move between tabs; the panel is rendered lazily by onChange.

import { html, setHTML, on, $, $$, uid } from "../util.js";

/**
 * @param {HTMLElement} container
 * @param {Array<{id:string,label:string,count?:number}>} tabs
 * @param {{active?:string, onChange:(id:string, panel:HTMLElement)=>void}} o
 */
export function mountTabs(container, tabs, { active = null, onChange } = {}) {
  const base = uid("tabs");
  let current = tabs.find((t) => t.id === active) ? active : tabs[0]?.id;
  setHTML(
    container,
    html`<div class="tabs" role="tablist">
        ${tabs.map(
          (t) => html`<button type="button" class="tab" role="tab" id="${base}-${t.id}" data-tab="${t.id}" aria-controls="${base}-panel"
            aria-selected="${t.id === current ? "true" : "false"}" tabindex="${t.id === current ? "0" : "-1"}">${t.label}${
              t.count !== undefined && t.count !== null ? html`<span class="count">${t.count}</span>` : ""
            }</button>`,
        )}
      </div>
      <div class="tab-panel" role="tabpanel" id="${base}-panel" aria-labelledby="${base}-${current}" tabindex="-1"></div>`,
  );
  const panel = $(".tab-panel", container);
  const select = (id, focus = false) => {
    current = id;
    for (const b of $$("[data-tab]", container)) {
      const sel = b.getAttribute("data-tab") === id;
      b.setAttribute("aria-selected", sel ? "true" : "false");
      b.tabIndex = sel ? 0 : -1;
      if (sel && focus) b.focus();
    }
    panel.setAttribute("aria-labelledby", `${base}-${id}`);
    if (onChange) onChange(id, panel);
  };
  on(container, "click", "[data-tab]", (_ev, b) => select(b.getAttribute("data-tab")));
  on(container, "keydown", "[data-tab]", (ev, b) => {
    const ids = tabs.map((t) => t.id);
    const i = ids.indexOf(b.getAttribute("data-tab"));
    let j = null;
    if (ev.key === "ArrowRight") j = (i + 1) % ids.length;
    else if (ev.key === "ArrowLeft") j = (i - 1 + ids.length) % ids.length;
    else if (ev.key === "Home") j = 0;
    else if (ev.key === "End") j = ids.length - 1;
    if (j !== null) {
      ev.preventDefault();
      select(ids[j], true);
    }
  });
  if (current) select(current);
  return { select, current: () => current, panel };
}
