// AttributionBar: stacked bar of RiskComponent points (points sum to the contributor's risk score) + legend
// table with strength, weight and points — all values from the API.

import { html, isNum, arr } from "../util.js";
import { fmtNum, fmtScore } from "../format.js";
import { componentColor } from "./palette.js";

export function attributionBar(components, { total = null, showLegend = true } = {}) {
  const comps = arr(components);
  const withPoints = comps.filter((c) => isNum(c?.points) && c.points > 0);
  const segs = withPoints.map((c) => {
    const w = Math.max(0, Math.min(100, c.points));
    return html`<span style="width:${w.toFixed(3)}%;background:${componentColor(c.name)}" title="${c.label || c.name}: ${fmtScore(c.points)} points"></span>`;
  });
  const sumTitle = isNum(total) ? `Risk ${fmtScore(total)} / 100` : "";
  const bar = html`<div>
      <div class="attr-bar" role="img" aria-label="Risk attribution by component. ${sumTitle}">${segs}</div>
      <div class="scale-axis"><span>0</span><span>50</span><span>100</span></div>
    </div>`;
  if (!showLegend) return bar;
  const rows = comps
    .slice()
    .sort((a, b) => (b?.points || 0) - (a?.points || 0))
    .map(
      (c) => html`<tr>
        <td><span class="swatch" style="background:${componentColor(c.name)}"></span><strong>${c.label || c.name}</strong>
          ${c.summary ? html`<div class="muted small">${c.summary}</div>` : ""}</td>
        <td class="num">${fmtNum(c.strength, 2)}</td>
        <td class="num">${fmtNum(c.weight, 2)}</td>
        <td class="num"><strong>${fmtScore(c.points)}</strong></td>
      </tr>`,
    );
  return html`${bar}
    <table class="attr-legend">
      <thead><tr><th>Component</th><th class="num" title="s_d in [0,1]">Strength</th><th class="num" title="w_d">Weight</th><th class="num">Points</th></tr></thead>
      <tbody>${rows.length ? rows : html`<tr><td colspan="4" class="muted">No risk components reported.</td></tr>`}</tbody>
    </table>`;
}
