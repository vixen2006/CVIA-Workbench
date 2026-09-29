// Inline SVG icons (stroke icons, currentColor). Static markup authored here — no external sprite or font.

import { html } from "../util.js";

const svg = (body, cls = "ico") =>
  html`<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${body}</svg>`;

export const icons = {
  logo: () => html`<svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true" focusable="false">
      <path d="M18 2.5 5 7.3v9.1c0 8.2 5.5 14.6 13 17.1 7.5-2.5 13-8.9 13-17.1V7.3L18 2.5Z" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.8" stroke-linejoin="round"/>
      <path d="M11 13V10.5h2.5M25 13V10.5h-2.5M11 20.5V23h2.5M25 20.5V23h-2.5" fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M10 16.8h16" stroke="var(--accent)" stroke-width="1.6" stroke-linecap="round" opacity=".55"/>
      <path d="m14.6 16.9 2.3 2.3 4.6-4.8" fill="none" stroke="var(--text)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  copy: () => svg(html`<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/>`),
  check: () => svg(html`<path d="m5 12.5 4.5 4.5L19 7.5"/>`),
  x: () => svg(html`<path d="M6 6l12 12M18 6 6 18"/>`),
  minus: () => svg(html`<path d="M6 12h12"/>`),
  close: () => svg(html`<path d="M6 6l12 12M18 6 6 18"/>`),
  play: () => svg(html`<path d="M7 5v14l11-7z"/>`),
  shield: () => svg(html`<path d="M12 3 4.5 6v5.5c0 4.8 3.2 8.6 7.5 9.9 4.3-1.3 7.5-5.1 7.5-9.9V6z"/>`),
  shieldCheck: () => svg(html`<path d="M12 3 4.5 6v5.5c0 4.8 3.2 8.6 7.5 9.9 4.3-1.3 7.5-5.1 7.5-9.9V6z"/><path d="m9 12 2 2 4-4"/>`),
  shieldAlert: () => svg(html`<path d="M12 3 4.5 6v5.5c0 4.8 3.2 8.6 7.5 9.9 4.3-1.3 7.5-5.1 7.5-9.9V6z"/><path d="M12 8v4.5M12 16h.01"/>`),
  alert: () => svg(html`<path d="M12 3 2 20h20L12 3z"/><path d="M12 10v4M12 17h.01"/>`),
  info: () => svg(html`<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>`),
  database: () => svg(html`<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v13c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-13M4.5 12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>`),
  cpu: () => svg(html`<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/>`),
  signature: () => svg(html`<path d="M4 17c3-6 5-9 7-9 1.5 0 .5 5 2 5 1 0 2-2 3-2s.5 3 2 3h2"/><path d="M4 21h16"/>`),
  waves: () => svg(html`<path d="M2 8c2.5-2 4.5-2 7 0s4.5 2 7 0 4.5-2 6 0M2 14c2.5-2 4.5-2 7 0s4.5 2 7 0 4.5-2 6 0M2 20c2.5-2 4.5-2 7 0s4.5 2 7 0 4.5-2 6 0"/>`),
  report: () => svg(html`<path d="M6 2h9l5 5v15H6z"/><path d="M14 2v6h6M9 13h8M9 17h6"/>`),
  users: () => svg(html`<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.8-3.5 3.4-5.5 6.5-5.5s5.7 2 6.5 5.5"/><path d="M16 4.8a3.5 3.5 0 0 1 0 6.4M18 14.8c1.8.8 3 2.6 3.5 5.2"/>`),
  download: () => svg(html`<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>`),
  upload: () => svg(html`<path d="M12 21V9M7 14l5-5 5 5M4 4h16"/>`),
  refresh: () => svg(html`<path d="M20 11a8 8 0 0 0-14.3-4.9L4 8M4 4v4h4M4 13a8 8 0 0 0 14.3 4.9L20 16M20 20v-4h-4"/>`),
  sun: () => svg(html`<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>`),
  moon: () => svg(html`<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>`),
  menu: () => svg(html`<path d="M4 7h16M4 12h16M4 17h16"/>`),
  key: () => svg(html`<circle cx="8" cy="15" r="4"/><path d="m11 12 9-9M17 6l3 3M15 8l2 2"/>`),
  lock: () => svg(html`<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>`),
  eye: () => svg(html`<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>`),
  search: () => svg(html`<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>`),
  flask: () => svg(html`<path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2.2h12.4a1.5 1.5 0 0 0 1.3-2.2L14 9V3"/><path d="M7 15h10"/>`),
  link: () => svg(html`<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>`),
  arrowRight: () => svg(html`<path d="M5 12h14M13 6l6 6-6 6"/>`),
  image: () => svg(html`<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 16-5-5-9 9"/>`),
  scan: () => svg(html`<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M4 12h16"/>`),
  reset: () => svg(html`<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>`),
};

export function stepIcon(status) {
  if (status === "done") return icons.check();
  if (status === "error") return icons.x();
  if (status === "skipped") return icons.minus();
  return html``;
}
