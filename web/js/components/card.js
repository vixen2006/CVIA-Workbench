// Card, banner, callout and key/value list primitives.

import { html } from "../util.js";
import { icons } from "./icons.js";

export function card({ title = "", eyebrow = "", sub = "", actions = "", body = "", cls = "", id = "", flush = false } = {}) {
  const head =
    title || actions || eyebrow
      ? html`<div class="card-head">
          <div>
            ${eyebrow ? html`<div class="card-eyebrow">${eyebrow}</div>` : ""}
            ${title ? html`<h2 class="h-card">${title}</h2>` : ""}
            ${sub ? html`<div class="sub">${sub}</div>` : ""}
          </div>
          ${actions ? html`<div class="row gap-8">${actions}</div>` : ""}
        </div>`
      : "";
  return html`<section class="card ${cls}" ${id ? html`id="${id}"` : ""}>
    ${head}
    <div class="card-body ${flush ? "flush" : ""}">${body}</div>
  </section>`;
}

const BANNER_ICON = {
  accept: icons.shieldCheck,
  info: icons.info,
  review: icons.alert,
  quarantine: icons.shieldAlert,
  muted: icons.info,
};

const TONE_VAR = {
  accept: "--b: var(--accept); --bf: var(--fg-accept)",
  info: "--b: var(--info); --bf: var(--fg-info)",
  review: "--b: var(--review); --bf: var(--fg-review)",
  quarantine: "--b: var(--quarantine); --bf: var(--fg-quarantine)",
  muted: "--b: var(--faint); --bf: var(--muted)",
  accent: "--b: var(--accent); --bf: var(--fg-accent)",
};

export function toneStyle(tone) {
  return TONE_VAR[tone] || TONE_VAR.muted;
}

export function banner({ tone = "muted", kicker = "", title = "", text = "", aside = "" } = {}) {
  const ico = (BANNER_ICON[tone] || icons.info)();
  return html`<div class="banner" style="${toneStyle(tone)}" role="status">
    <div class="b-icon">${ico}</div>
    <div>
      ${kicker ? html`<div class="b-kicker">${kicker}</div>` : ""}
      <div class="b-title">${title}</div>
      ${text ? html`<p class="b-text">${text}</p>` : ""}
    </div>
    <div>${aside}</div>
  </div>`;
}

export function callout(body, { tone = "info", icon = null } = {}) {
  const ico = icon || (tone === "review" || tone === "quarantine" ? icons.alert() : icons.info());
  return html`<div class="callout t-${tone}"><span class="c-icon">${ico}</span><div>${body}</div></div>`;
}

/** Key/value definition list. rows: [[label, SafeHtml|string], ...] (falsy rows skipped). */
export function kv(rows) {
  return html`<dl class="kv">
    ${rows.filter(Boolean).map(([k, v]) => html`<dt>${k}</dt><dd>${v === null || v === undefined || v === "" ? "—" : v}</dd>`)}
  </dl>`;
}

export function sectionTitle(title, sub = "", actions = "") {
  return html`<div class="section-title">
    <div><h2>${title}</h2>${sub ? html`<div class="sub">${sub}</div>` : ""}</div>
    ${actions ? html`<div class="row gap-8">${actions}</div>` : ""}
  </div>`;
}

export function pageHead({ step = null, title, lede = "", meta = "", aside = "" }) {
  return html`<header class="page-head">
    <div>
      ${step ? html`<div class="eyebrow">Step ${step} of 7</div>` : ""}
      <h1 id="page-title" tabindex="-1">${title}</h1>
      ${lede ? html`<p class="lede">${lede}</p>` : ""}
      ${meta ? html`<div class="page-head-meta mt-8">${meta}</div>` : ""}
    </div>
    ${aside ? html`<div>${aside}</div>` : ""}
  </header>`;
}
