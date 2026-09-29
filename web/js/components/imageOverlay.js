// ImageOverlay: an <img> at an integer scale (pixelated for the small 160-px scenes) with an SVG overlay whose
// viewBox is the image's natural size, so boxes use the API's absolute pixel coordinates unchanged.
//   annotations: [{bbox:[x,y,w,h], label, highlight, note}]
//   regions:     [{bbox:[x,y,w,h], label, style:"alert"|"info"}]
//   detections:  [{bbox:[x,y,w,h], label, score}]

import { html, isNum, arr } from "../util.js";
import { assetUrl } from "../api.js";
import { fmtNum } from "../format.js";
import { classColor } from "./palette.js";

const FALLBACK_SIZE = 160;

function validBox(b) {
  return Array.isArray(b) && b.length >= 4 && b.slice(0, 4).every((v) => isNum(Number(v)));
}

function tag(x, y, text, { fs, bg, imgW }) {
  let t = String(text ?? "");
  if (!t) return "";
  const maxChars = Math.max(3, Math.floor((imgW - fs * 0.7) / (fs * 0.6)));
  if (t.length > maxChars) t = `${t.slice(0, maxChars - 1)}…`;
  const w = t.length * fs * 0.6 + fs * 0.7;
  const h = fs * 1.4;
  let tx = Math.max(0, Math.min(x, imgW - w));
  let ty = y - h;
  if (ty < 0) ty = y; // no room above the box: draw inside
  return html`<g>
    <rect x="${tx.toFixed(2)}" y="${ty.toFixed(2)}" width="${w.toFixed(2)}" height="${h.toFixed(2)}" rx="${(fs * 0.25).toFixed(2)}" style="fill:${bg}" opacity="0.92"/>
    <text class="ov-tag-text" x="${(tx + fs * 0.35).toFixed(2)}" y="${(ty + h * 0.74).toFixed(2)}" font-size="${fs.toFixed(2)}">${t}</text>
  </g>`;
}

function rectEl(b, { stroke, width, dash = "", halo = 0 }) {
  const [x, y, w0, h0] = b.slice(0, 4).map(Number);
  const w = Math.max(w0, 0.5);
  const h = Math.max(h0, 0.5);
  const haloEl = halo
    ? html`<rect x="${x}" y="${y}" width="${w}" height="${h}" class="ov-halo" stroke-width="${halo}"/>`
    : "";
  return html`${haloEl}<rect x="${x}" y="${y}" width="${w}" height="${h}" class="ov-box" style="stroke:${stroke}" stroke-width="${width}" ${dash ? html`stroke-dasharray="${dash}"` : ""}/>`;
}

export function overlaySvg({ width, height, scale, annotations = [], regions = [], detections = [], autobox = false }) {
  const W = isNum(width) && width > 0 ? width : FALLBACK_SIZE;
  const H = isNum(height) && height > 0 ? height : FALLBACK_SIZE;
  const s = isNum(scale) && scale > 0 ? scale : 1;
  const fs = Math.max(4, 12.5 / s);
  const parts = [];
  for (const a of arr(annotations)) {
    if (!validBox(a?.bbox)) continue;
    const hl = !!a.highlight;
    const color = hl ? "var(--highlight)" : classColor(a.label);
    parts.push(rectEl(a.bbox, { stroke: color, width: hl ? 3 : 2, halo: hl ? 5 : 3.5 }));
    const text = a.label;
    parts.push(tag(Number(a.bbox[0]), Number(a.bbox[1]), text, { fs, bg: hl ? "#92400e" : "rgba(8,12,24,.85)", imgW: W }));
  }
  for (const d of arr(detections)) {
    if (!validBox(d?.bbox)) continue;
    const color = classColor(d.label);
    parts.push(rectEl(d.bbox, { stroke: color, width: 2, halo: 3.5 }));
    const sc = isNum(Number(d.score)) ? ` ${fmtNum(Number(d.score), 2)}` : "";
    parts.push(tag(Number(d.bbox[0]), Number(d.bbox[1]), `${d.label ?? "?"}${sc}`, { fs, bg: "rgba(8,12,24,.85)", imgW: W }));
  }
  for (const r of arr(regions)) {
    if (!validBox(r?.bbox)) continue;
    const alert = (r.style || "alert") === "alert";
    // expand tiny regions slightly so an 8-px patch is visible at any scale
    const [x, y, w, h] = r.bbox.slice(0, 4).map(Number);
    const pad = alert ? Math.max(0.5, 1.5 / s) : 0;
    const b = [x - pad, y - pad, w + 2 * pad, h + 2 * pad];
    parts.push(
      rectEl(b, {
        stroke: alert ? "var(--alert)" : "var(--info)",
        width: alert ? 3 : 2,
        dash: alert ? "" : "4 3",
        halo: alert ? 7 : 4,
      }),
    );
    if (r.label) parts.push(tag(b[0], b[1] + b[3] + fs * 1.45, r.label, { fs, bg: alert ? "#b4122d" : "#1e3a8a", imgW: W }));
  }
  return html`<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true" ${autobox ? html`data-autobox="1"` : ""}>${parts}</svg>`;
}

/**
 * @param {object} o
 * @param {string} o.uri API image uri
 * @param {number} [o.width] natural width (from the API)
 * @param {number} [o.height] natural height
 * @param {number} [o.display] target display width in CSS px (an integer multiple of the natural width is chosen)
 */
export function imageOverlay({
  uri,
  width = null,
  height = null,
  display = 480,
  annotations = [],
  regions = [],
  detections = [],
  alt = "",
  pixelated = true,
  lazy = true,
} = {}) {
  const src = assetUrl(uri);
  const known = isNum(width) && width > 0 && isNum(height) && height > 0;
  const W = known ? width : FALLBACK_SIZE;
  const H = known ? height : FALLBACK_SIZE;
  let scale = display / W;
  if (pixelated && scale >= 1) scale = Math.max(1, Math.floor(scale));
  const dw = Math.round(W * scale);
  if (!src) {
    return html`<div class="ov" style="width:${dw}px"><div class="ov-missing" style="aspect-ratio:${W}/${H}">Image not available</div></div>`;
  }
  return html`<div class="ov ${pixelated ? "pixelated" : ""}" style="width:${dw}px">
    <img src="${src}" alt="${alt}" ${lazy ? html`loading="lazy"` : ""} decoding="async" data-ov-img="1" width="${dw}" height="${Math.round(H * scale)}"/>
    ${overlaySvg({ width: W, height: H, scale, annotations, regions, detections, autobox: !known })}
  </div>`;
}

/** Plain thumbnail <img> for galleries (no overlay). */
export function thumb(uri, { alt = "", pixelated = false, cls = "" } = {}) {
  const src = assetUrl(uri);
  if (!src) return html`<div class="ph ${cls}" role="img" aria-label="image not available"></div>`;
  return html`<img class="${cls} ${pixelated ? "pixelated" : ""}" src="${src}" alt="${alt}" loading="lazy" decoding="async"/>`;
}
