// RiskGauge: SVG ring 0-100 coloured by the contributor's risk band (band comes from the API).

import { html, isNum, clamp } from "../util.js";
import { BAND_TONE, fmtScore } from "../format.js";
import { TONE_COLOR } from "./palette.js";

export function riskGauge(score, band, { size = 84, stroke = 9, label = "risk" } = {}) {
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const v = isNum(score) ? clamp(score, 0, 100) : 0;
  const dash = (v / 100) * c;
  const color = TONE_COLOR[BAND_TONE[band]] || TONE_COLOR.muted;
  const title = isNum(score) ? `Risk score ${fmtScore(score)} of 100 (${band || "unknown"} band)` : "Risk score not available";
  const fs = Math.round(size * 0.26);
  return html`<span class="gauge" role="img" aria-label="${title}" title="${title}">
    <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
      <circle class="g-track" cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke-width="${stroke}"/>
      ${dash >= 0.5
        ? html`<circle class="g-val" cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" style="stroke:${color}" stroke-width="${stroke}"
        stroke-linecap="round" stroke-dasharray="${dash.toFixed(2)} ${c.toFixed(2)}" transform="rotate(-90 ${size / 2} ${size / 2})"/>`
        : ""}
      <text x="50%" y="${size / 2 + fs * 0.1}" text-anchor="middle" dominant-baseline="middle" font-size="${fs}" font-weight="700">${isNum(score) ? fmtScore(score) : "—"}</text>
      <text x="50%" y="${size / 2 + fs * 0.95}" text-anchor="middle" dominant-baseline="middle" font-size="${Math.max(9, Math.round(size * 0.12))}" style="fill:var(--muted)">${label}</text>
    </svg>
  </span>`;
}
