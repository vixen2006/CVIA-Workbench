// Charts from API data: histogram (SVG) with threshold + observed markers, categorical bar list with a
// threshold line, and a null-distribution quantile strip. Nothing is plotted that the API did not return.

import { html, isNum, arr } from "../util.js";
import { fmtNum } from "../format.js";

/** Parse a bin label into a numeric centre: 0.12 | "0.12" | "0.1-0.2" | "[0.1, 0.2)" | "0.1–0.2". */
const NUM = "-?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?";
const RANGE = new RegExp(`^[\\[(]?\\s*(${NUM})\\s*(?:,|–|—|-|\\.\\.|to)\\s*(${NUM})\\s*[\\])]?$`);

function binCentre(label) {
  if (isNum(label)) return label;
  if (typeof label !== "string") return null;
  const s = label.trim();
  if (s !== "" && Number.isFinite(Number(s))) return Number(s);
  const m = s.match(RANGE);
  if (m) {
    const a = Number(m[1]);
    const b = Number(m[2]);
    if (Number.isFinite(a) && Number.isFinite(b)) return (a + b) / 2;
  }
  return null;
}

function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const span = hi - lo;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/**
 * Histogram with numeric bins. `labels` are bin labels/centres, `values` counts.
 * Falls back to barList() when the labels are not numeric.
 */
export function histogram({ labels, values, threshold = null, observed = null, unit = "", xLabel = "", title = "", thresholdLabel = "threshold", observedLabel = "observed", height = 230 } = {}) {
  const L = arr(labels);
  const V = arr(values).map(Number);
  const centres = L.map(binCentre);
  if (!L.length || centres.some((c) => c === null) || V.length !== L.length) {
    return barList({ labels: L, values: V, threshold, unit, title });
  }
  const W = 720;
  const H = height;
  const m = { l: 44, r: 16, t: 26, b: 40 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;
  const sorted = centres.map((c, i) => ({ c, v: V[i], label: L[i] })).sort((a, b) => a.c - b.c);
  const bw = sorted.length > 1 ? Math.min(...sorted.slice(1).map((s, i) => s.c - sorted[i].c).filter((d) => d > 0)) : Math.abs(sorted[0].c) || 1;
  let lo = sorted[0].c - bw / 2;
  let hi = sorted[sorted.length - 1].c + bw / 2;
  if (isNum(threshold)) {
    lo = Math.min(lo, threshold);
    hi = Math.max(hi, threshold + bw * 0.5);
  }
  let obsOff = false;
  if (isNum(observed)) {
    if (observed > hi + (hi - lo) * 1.5) obsOff = true;
    else hi = Math.max(hi, observed + bw * 0.5);
    lo = Math.min(lo, observed);
  }
  const x = (v) => m.l + ((v - lo) / (hi - lo || 1)) * pw;
  const vmax = Math.max(1, ...sorted.map((s) => s.v || 0));
  const y = (v) => m.t + ph - (v / vmax) * ph;
  const barW = Math.max(1, x(lo + bw) - x(lo) - 2);
  const bars = sorted.map(
    (s) => html`<g class="bin"><rect class="c-bar" x="${(x(s.c) - barW / 2).toFixed(2)}" y="${y(s.v).toFixed(2)}" width="${barW.toFixed(2)}" height="${Math.max(0, m.t + ph - y(s.v)).toFixed(2)}" rx="2"><title>${String(s.label)}: ${fmtNum(s.v)}</title></rect></g>`,
  );
  const xt = niceTicks(lo, hi, 6);
  const yt = niceTicks(0, vmax, 4);
  const markers = [];
  if (isNum(threshold)) {
    const tx = x(threshold);
    markers.push(html`<line class="c-thr" x1="${tx}" x2="${tx}" y1="${m.t - 6}" y2="${m.t + ph}"/>
      <text class="c-lbl thr" x="${tx + 4}" y="${m.t - 10}">${thresholdLabel} ${fmtNum(threshold)}</text>`);
  }
  if (isNum(observed)) {
    const ox = obsOff ? m.l + pw : x(observed);
    const anchor = ox > m.l + pw * 0.7 ? "end" : "start";
    markers.push(html`<line class="c-obs" x1="${ox}" x2="${ox}" y1="${m.t + 12}" y2="${m.t + ph}"/>
      <text class="c-lbl obs" x="${anchor === "end" ? ox - 6 : ox + 6}" y="${m.t + 24}" text-anchor="${anchor}">${observedLabel} ${fmtNum(observed)}${obsOff ? " (off scale →)" : ""}</text>`);
  }
  return html`<figure class="chart fig" style="margin:0">
    ${title ? html`<figcaption><strong>${title}</strong></figcaption>` : ""}
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title || "Histogram"}">
      ${yt.map((t) => html`<line class="c-grid" x1="${m.l}" x2="${m.l + pw}" y1="${y(t)}" y2="${y(t)}"/><text class="c-tick" x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${fmtNum(t)}</text>`)}
      ${bars}
      <line class="c-axis" x1="${m.l}" x2="${m.l + pw}" y1="${m.t + ph}" y2="${m.t + ph}"/>
      ${xt.map((t) => html`<text class="c-tick" x="${x(t)}" y="${m.t + ph + 18}" text-anchor="middle">${fmtNum(t)}</text>`)}
      ${xLabel || unit ? html`<text class="c-tick" x="${m.l + pw}" y="${H - 4}" text-anchor="end">${xLabel}${unit ? ` (${unit})` : ""}</text>` : ""}
      ${markers}
    </svg>
    <div class="chart-legend">
      <span><i class="bar"></i>count per bin</span>
      ${isNum(threshold) ? html`<span><i></i>${thresholdLabel}</span>` : ""}
      ${isNum(observed) ? html`<span><i class="obs"></i>${observedLabel}</span>` : ""}
    </div>
  </figure>`;
}

/** Horizontal categorical bars (label | bar | value) with an optional threshold line. */
export function barList({ labels, values, threshold = null, unit = "", title = "" } = {}) {
  const L = arr(labels);
  const V = arr(values).map(Number);
  if (!L.length) return html`<div class="muted small">No data.</div>`;
  const max = Math.max(...V.filter(Number.isFinite), isNum(threshold) ? threshold : 0, 1e-12) * 1.05;
  const tpos = isNum(threshold) ? (threshold / max) * 100 : null;
  return html`<figure class="fig" style="margin:0">
    ${title ? html`<figcaption><strong>${title}</strong></figcaption>` : ""}
    <div class="rate-group">
      ${L.map((l, i) => {
        const v = V[i];
        const over = isNum(threshold) && isNum(v) && v > threshold;
        return html`<div class="rate-row" title="${String(l)}: ${fmtNum(v)}${unit ? ` ${unit}` : ""}">
          <span class="wrap-anywhere">${String(l)}</span>
          <div class="meter ${over ? "hit" : ""}">
            <span class="fill" style="width:${isNum(v) ? Math.max(0, (v / max) * 100).toFixed(2) : 0}%"></span>
            ${tpos !== null ? html`<span class="thr" style="left:calc(${tpos.toFixed(2)}% - 1px)"></span>` : ""}
          </div>
          <span class="v">${fmtNum(v)}</span>
        </div>`;
      })}
    </div>
    ${isNum(threshold) ? html`<div class="chart-legend"><span><i></i>threshold ${fmtNum(threshold)}${unit ? ` ${unit}` : ""}</span><span><i class="bar" style="background:var(--review)"></i>above threshold</span></div>` : ""}
  </figure>`;
}

/**
 * Quantile strip for a calibrated null distribution given only its quantiles ({"0.5": x, "0.99": y, ...}).
 * Shows each quantile as a tick, the threshold and the observed statistic on one axis.
 */
export function quantileStrip({ quantiles, threshold = null, observed = null, title = "" } = {}) {
  const q = Object.entries(quantiles || {})
    .map(([k, v]) => ({ k, p: Number(String(k).replace(/^[pq]/i, "")), v: Number(v) }))
    .filter((e) => Number.isFinite(e.v))
    .map((e) => ({ ...e, p: e.p > 1 ? e.p / 100 : e.p }))
    .sort((a, b) => a.v - b.v);
  if (!q.length && !isNum(threshold)) return "";
  const vals = [...q.map((e) => e.v), threshold, observed].filter(isNum);
  let lo = Math.min(0, ...vals);
  let hi = Math.max(...vals);
  const span = hi - lo || 1;
  hi += span * 0.08;
  const W = 720;
  const H = 96;
  const m = { l: 16, r: 16 };
  const pw = W - m.l - m.r;
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * pw;
  const y0 = 50;
  const qFirst = q.length ? q[0].v : null;
  const qLast = q.length ? q[q.length - 1].v : null;
  return html`<figure class="chart fig" style="margin:0">
    ${title ? html`<figcaption><strong>${title}</strong></figcaption>` : ""}
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title || "Null distribution quantiles"}">
      <line class="c-axis" x1="${m.l}" x2="${m.l + pw}" y1="${y0}" y2="${y0}"/>
      ${q.length > 1 ? html`<rect x="${x(qFirst)}" y="${y0 - 9}" width="${Math.max(2, x(qLast) - x(qFirst))}" height="18" rx="4" style="fill:var(--s1);opacity:.35"/>` : ""}
      ${q.map(
        (e, i) => html`<line x1="${x(e.v)}" x2="${x(e.v)}" y1="${y0 - 12}" y2="${y0 + 12}" style="stroke:var(--s1);stroke-width:2"/>
          <text class="c-tick" x="${x(e.v)}" y="${i % 2 ? y0 + 28 : y0 + 28}" text-anchor="middle">${Number.isFinite(e.p) ? `q${Math.round(e.p * 1000) / 10}` : e.k}</text>`,
      )}
      ${isNum(threshold) ? html`<line class="c-thr" x1="${x(threshold)}" x2="${x(threshold)}" y1="${y0 - 26}" y2="${y0 + 16}"/><text class="c-lbl thr" x="${x(threshold)}" y="${y0 - 30}" text-anchor="middle">threshold ${fmtNum(threshold)}</text>` : ""}
      ${isNum(observed) ? html`<line class="c-obs" x1="${x(observed)}" x2="${x(observed)}" y1="${y0 - 18}" y2="${y0 + 18}"/><text class="c-lbl obs" x="${x(observed)}" y="${y0 + 44}" text-anchor="middle">observed ${fmtNum(observed)}</text>` : ""}
    </svg>
    <div class="chart-legend">
      <span><i class="bar"></i>null quantiles (calibration)</span>
      ${isNum(threshold) ? html`<span><i></i>threshold</span>` : ""}
      ${isNum(observed) ? html`<span><i class="obs"></i>observed</span>` : ""}
    </div>
  </figure>`;
}

/** Render a `chart` evidence item ({"type": "bar"|"hist", labels, values, threshold, unit}). */
export function chartEvidence(data, { observed = null, title = "" } = {}) {
  const d = data || {};
  if (d.type === "hist") {
    return histogram({ labels: d.labels, values: d.values, threshold: d.threshold, unit: d.unit || "", observed: isNum(d.observed) ? d.observed : observed, title });
  }
  return barList({ labels: d.labels, values: d.values, threshold: d.threshold, unit: d.unit || "", title });
}
