// Escaping HTML template helper and small DOM utilities.
//
// Rule for the whole UI: text that came from the API is NEVER assigned to innerHTML directly. Markup is built
// with the `html` tagged template, which escapes every interpolated value unless it is itself `html` output
// (a SafeHtml instance). `setHTML` is the only place in the code base that writes innerHTML and it refuses
// anything that is not SafeHtml.

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;", "`": "&#96;" };

export class SafeHtml {
  constructor(value) {
    this.value = String(value);
  }
  toString() {
    return this.value;
  }
}

export function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value).replace(/[&<>"'`]/g, (c) => ESCAPES[c]);
}

function toHtml(value) {
  if (value === null || value === undefined || value === false) return "";
  if (value instanceof SafeHtml) return value.value;
  if (Array.isArray(value)) return value.map(toHtml).join("");
  return escapeHtml(value);
}

/** Tagged template: html`<b>${text}</b>` -> SafeHtml with every interpolation escaped. */
export function html(strings, ...values) {
  let out = strings[0];
  for (let i = 0; i < values.length; i += 1) out += toHtml(values[i]) + strings[i + 1];
  return new SafeHtml(out);
}

/** Join SafeHtml fragments (escaping anything that is not SafeHtml). */
export function join(items, separator = "") {
  return new SafeHtml((items || []).map(toHtml).join(toHtml(separator)));
}

export const EMPTY = new SafeHtml("");

/** The single innerHTML sink: accepts only html`` output. */
export function setHTML(el, safe) {
  if (!el) return;
  if (!(safe instanceof SafeHtml)) throw new TypeError("setHTML() requires html`` output (SafeHtml)");
  el.innerHTML = safe.value;
}

/** Build a DocumentFragment from html`` output. */
export function fragment(safe) {
  const t = document.createElement("template");
  setHTML(t, safe);
  return t.content;
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/** Delegated event listener. Returns an unsubscribe function. */
export function on(root, type, selector, handler, options) {
  const fn = (ev) => {
    const target = ev.target instanceof Element ? ev.target.closest(selector) : null;
    if (target && root.contains(target)) handler(ev, target);
  };
  root.addEventListener(type, fn, options);
  return () => root.removeEventListener(type, fn, options);
}

export function debounce(fn, ms = 200) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export const arr = (v) => (Array.isArray(v) ? v : []);
export const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});

let _uid = 0;
export function uid(prefix = "u") {
  _uid += 1;
  return `${prefix}-${_uid}`;
}

export function uniq(list) {
  return Array.from(new Set(list.filter((x) => x !== null && x !== undefined && x !== "")));
}

export function groupBy(list, keyFn) {
  const m = new Map();
  for (const item of list) {
    const k = keyFn(item);
    if (!m.has(k)) m.set(k, []);
    m.get(k).push(item);
  }
  return m;
}

/** Copy text to the clipboard; resolves true on success. Never throws. */
export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) {
    /* fall through to the legacy path */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch (_) {
    return false;
  }
}

/** localStorage wrappers (private windows / blocked storage must not break the app). */
export function storeGet(key, fallback = null) {
  try {
    const v = window.localStorage.getItem(key);
    return v === null ? fallback : v;
  } catch (_) {
    return fallback;
  }
}
export function storeSet(key, value) {
  try {
    if (value === null || value === undefined) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, String(value));
  } catch (_) {
    /* ignore */
  }
}
export function sessionGet(key, fallback = null) {
  try {
    const v = window.sessionStorage.getItem(key);
    return v === null ? fallback : v;
  } catch (_) {
    return fallback;
  }
}
export function sessionSet(key, value) {
  try {
    if (value === null || value === undefined) window.sessionStorage.removeItem(key);
    else window.sessionStorage.setItem(key, String(value));
  } catch (_) {
    /* ignore */
  }
}

/** Focusable descendants (for focus traps). */
export function focusables(root) {
  return $$(
    'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), ' +
      'textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    root,
  ).filter((el) => el.offsetParent !== null || el === document.activeElement);
}

export function trapFocus(root, ev) {
  if (ev.key !== "Tab") return;
  const items = focusables(root);
  if (!items.length) {
    ev.preventDefault();
    return;
  }
  const first = items[0];
  const last = items[items.length - 1];
  if (ev.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && document.activeElement === last) {
    ev.preventDefault();
    first.focus();
  }
}

export function prefersReducedMotion() {
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch (_) {
    return false;
  }
}
