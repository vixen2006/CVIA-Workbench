// PatchGrid: the recovered (median) pattern enlarged, plus a grid of the occurrence crops. Clicking a crop opens
// the source image with the occurrence outlined.
//   data = {"recovered_uri", "patches": [{"uri", "image_id", "image_uri", "bbox", "similarity", "contributor", "label"}]}

import { html, arr, isNum } from "../util.js";
import { assetUrl } from "../api.js";
import { fmtNum, fmtBBox } from "../format.js";
import { registerView } from "./viewer.js";

export function recoveredPattern(uri, { caption = "Recovered pattern", size = null } = {}) {
  const src = assetUrl(uri);
  if (!src) return html`<div class="recovered-frame" title="pattern image not available"><div class="ov-missing" style="width:112px;height:112px">n/a</div></div>`;
  return html`<figure class="fig" style="align-items:center">
    <div class="recovered-frame"><img src="${src}" alt="${caption}" /></div>
    <figcaption class="center">${caption}${Array.isArray(size) && size.length >= 2 ? html` · ${size[0]}×${size[1]} px` : ""}</figcaption>
  </figure>`;
}

function containing(anns, bbox) {
  if (!Array.isArray(bbox) || bbox.length < 4) return anns;
  const cx = Number(bbox[0]) + Number(bbox[2]) / 2;
  const cy = Number(bbox[1]) + Number(bbox[3]) / 2;
  return anns.map((a) => {
    const b = a?.bbox || [];
    const inside = cx >= b[0] && cx <= b[0] + b[2] && cy >= b[1] && cy <= b[1] + b[3];
    return { bbox: a.bbox, label: a.label, raw_label: a.raw_label, highlight: inside, note: inside ? "box containing the pattern" : "" };
  });
}

function patchTile(p, imageIndex) {
  const iv = imageIndex && p?.image_id ? imageIndex.get(p.image_id) : null;
  const img = p?.image_uri || iv?.uri || p?.uri;
  const onSource = !!(p?.image_uri || iv?.uri);
  const key = registerView({
    title: `Pattern occurrence in ${p?.image_id ?? "image"}`,
    uri: img,
    width: onSource ? iv?.width ?? null : null,
    height: onSource ? iv?.height ?? null : null,
    annotations: onSource && iv ? containing(arr(iv.annotations), p?.bbox) : [],
    findingIds: onSource && iv ? arr(iv.finding_ids) : [],
    regions: onSource && Array.isArray(p?.bbox) ? [{ bbox: p.bbox, label: "repeated pattern", style: "alert" }] : [],
    meta: [
      ["Image", html`<span class="mono small">${p?.image_id ?? "—"}</span>`],
      ["Contributor", p?.contributor ?? "—"],
      ["Similarity", isNum(p?.similarity) ? fmtNum(p.similarity, 3) : "—"],
      ["Box label", p?.label ?? "—"],
      ["Patch box", html`<span class="mono small">${fmtBBox(p?.bbox)}</span>`],
    ],
  });
  const src = assetUrl(p?.uri || p?.image_uri);
  return html`<button type="button" class="patch" data-view="${key}" aria-label="Open occurrence in ${p?.image_id ?? "image"}">
    ${src ? html`<img src="${src}" alt="" loading="lazy"/>` : html`<div class="ph" style="aspect-ratio:1"></div>`}
    <span class="p-meta"><span>${p?.contributor ?? "—"}</span><b>${isNum(p?.similarity) ? fmtNum(p.similarity, 2) : ""}</b></span>
    ${p?.label ? html`<span class="small" style="color:var(--muted)">in “${p.label}”</span>` : ""}
  </button>`;
}

export function patchGrid(data, { limit = 24, contributor = null, showRecovered = true, imageIndex = null } = {}) {
  const all = arr(data?.patches);
  const patches = contributor ? all.filter((p) => p?.contributor === contributor) : all;
  const first = patches.slice(0, limit);
  const rest = patches.slice(limit);
  return html`<div class="recovered" style="align-items:flex-start;flex-wrap:wrap">
    ${showRecovered && data?.recovered_uri ? recoveredPattern(data.recovered_uri) : ""}
    <div style="flex:1;min-width:260px" class="stack gap-8">
      <div class="muted small">${patches.length} occurrence crop${patches.length === 1 ? "" : "s"}${contributor ? ` from ${contributor}` : ""} — similarity to the recovered pattern shown on each; click to see it in the source image.</div>
      <div class="patch-grid">${first.map((p) => patchTile(p, imageIndex))}</div>
      ${rest.length
        ? html`<details class="more"><summary>Show ${rest.length} more</summary><div class="patch-grid">${rest.map((p) => patchTile(p, imageIndex))}</div></details>`
        : ""}
    </div>
  </div>`;
}
