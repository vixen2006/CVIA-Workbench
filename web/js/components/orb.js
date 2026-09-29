// Hero orb: a slowly turning wireframe sphere drawn on a 2D canvas and tinted with the
// current disposition. Written by hand instead of using a 3D library because the interface
// ships no runtime network dependency and the CSP permits same-origin scripts only.
//
// mountOrb() keeps one live instance: rendering a new page disposes the previous orb, so a
// route change always stops the animation loop and removes the canvas.

const TONE_VAR = {
  accept: "--accept",
  review: "--review",
  quarantine: "--quarantine",
  info: "--info",
  accent: "--accent",
  muted: "--muted",
};

const MERIDIANS = 8;
const PARALLELS = 4;
const SEGMENTS = 56;
const TILT = -0.42;
const DPR_CAP = 2;
const FALLBACK = "#8b95a1";
const NO_MOTION = { matches: false, addEventListener() {}, removeEventListener() {} };

let live = null;

function colorFor(tone) {
  const name = TONE_VAR[tone] || TONE_VAR.muted;
  const raw = String(getComputedStyle(document.documentElement).getPropertyValue(name) || "").trim();
  return raw || FALLBACK;
}

// rgba() form of a #hex or rgb()/rgba() colour, so sphere depth can drive opacity.
function alpha(color, a) {
  const c = String(color).trim();
  if (c[0] === "#") {
    const hex = c.slice(1);
    const full = hex.length === 3 ? hex.split("").map((ch) => ch + ch).join("") : hex.slice(0, 6);
    const n = Number.parseInt(full, 16);
    if (Number.isFinite(n)) return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }
  const parts = c.replace(/^rgba?\(/i, "").replace(/\)$/, "").split(",").slice(0, 3);
  if (parts.length === 3) return `rgba(${parts.map((p) => p.trim()).join(", ")}, ${a})`;
  return c;
}

export function mountOrb(host, options = {}) {
  if (!host) return { setTone() {}, pulse() {}, dispose() {} };
  if (live) live.dispose();

  const canvas = document.createElement("canvas");
  canvas.className = "orb-canvas";
  canvas.setAttribute("aria-hidden", "true");
  host.prepend(canvas);
  const ctx = canvas.getContext ? canvas.getContext("2d") : null;
  if (!ctx) {
    canvas.remove();
    return { setTone() {}, pulse() {}, dispose() {} };
  }

  let tone = options.tone || "muted";
  let color = colorFor(tone);
  let width = 0;
  let height = 0;
  let raf = 0;
  const start = performance.now();
  let ripple = 0; // set to 1 by pulse(), decays each frame: the tamper reaction

  const reduced = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : NO_MOTION;
  function resize() {
    const box = host.getBoundingClientRect();
    const dpr = Math.min(DPR_CAP, window.devicePixelRatio || 1);
    width = Math.max(1, Math.round(box.width));
    height = Math.max(1, Math.round(box.height));
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw(performance.now());
  }

  // A point on the unit sphere (x right, y up, z towards the viewer): spun about the
  // vertical axis, then tilted towards the camera, then projected orthographically.
  function project(x, y, z, spin, cx, cy, r) {
    const xs = x * Math.cos(spin) + z * Math.sin(spin);
    const zs = -x * Math.sin(spin) + z * Math.cos(spin);
    const yr = y * Math.cos(TILT) - zs * Math.sin(TILT);
    const zr = y * Math.sin(TILT) + zs * Math.cos(TILT);
    return [cx + xs * r, cy - yr * r, zr];
  }

  // Far side of the sphere first, near side on top: reads as a wireframe ball, not a net.
  function line(points, near) {
    ctx.beginPath();
    for (let i = 0; i < points.length - 1; i += 1) {
      const p = points[i];
      const q = points[i + 1];
      if ((p[2] > 0 && q[2] > 0) === near) {
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(q[0], q[1]);
      }
    }
    ctx.strokeStyle = alpha(color, near ? 0.62 : 0.15);
    ctx.stroke();
  }

  function draw(now) {
    const t = (now - start) / 1000;
    const cx = width / 2;
    const cy = height / 2;
    const r = Math.min(width, height) * 0.34 * (1 + 0.02 * Math.sin(t * 0.7) + ripple * 0.1);
    const spin = reduced.matches ? 0.6 : t * 0.17;
    const wob = 1 + ripple * 0.09;

    ctx.clearRect(0, 0, width, height);

    const halo = ctx.createRadialGradient(cx, cy - r * 0.1, r * 0.15, cx, cy, r * 1.9);
    halo.addColorStop(0, alpha(color, 0.26 + ripple * 0.2));
    halo.addColorStop(0.55, alpha(color, 0.07));
    halo.addColorStop(1, alpha(color, 0));
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, width, height);

    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = alpha(color, 0.06);
    ctx.fill();
    ctx.strokeStyle = alpha(color, 0.28);
    ctx.stroke();

    const rings = [];
    for (let j = 0; j < MERIDIANS; j += 1) {
      const b = (j * Math.PI) / MERIDIANS;
      const pts = [];
      for (let i = 0; i <= SEGMENTS; i += 1) {
        const s = (i / SEGMENTS) * Math.PI * 2;
        const w = 1 + ripple * 0.09 * Math.sin(3 * s + t * 5);
        pts.push(project(Math.cos(b) * Math.cos(s) * w, Math.sin(s) * w, Math.sin(b) * Math.cos(s) * w, spin, cx, cy, r));
      }
      rings.push(pts);
    }
    for (let k = 1; k <= PARALLELS; k += 1) {
      const band = Math.cos(-Math.PI / 2 + (k / (PARALLELS + 1)) * Math.PI);
      const lat = Math.sin(-Math.PI / 2 + (k / (PARALLELS + 1)) * Math.PI);
      const pts = [];
      for (let i = 0; i <= SEGMENTS; i += 1) {
        const s = (i / SEGMENTS) * Math.PI * 2;
        const w = 1 + ripple * 0.09 * Math.sin(3 * s + t * 5);
        pts.push(project(band * Math.cos(s) * w, lat * w, band * Math.sin(s) * w, spin, cx, cy, r));
      }
      rings.push(pts);
    }
    for (const pts of rings) line(pts, false);
    for (const pts of rings) line(pts, true);

    if (ripple > 0.01) {
      ctx.beginPath();
      ctx.arc(cx, cy, r * (1 + (1 - ripple) * 0.5) * wob, 0, Math.PI * 2);
      ctx.strokeStyle = alpha(color, ripple * 0.5);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ripple *= 0.97;
    }
  }

  function frame(now) {
    if (!host.isConnected) {
      raf = 0;
      return;
    }
    draw(now);
    raf = window.requestAnimationFrame(frame);
  }

  function startLoop() {
    if (reduced.matches || document.hidden || raf) return;
    raf = window.requestAnimationFrame(frame);
  }

  function stopLoop() {
    if (raf) window.cancelAnimationFrame(raf);
    raf = 0;
  }

  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(() => resize()) : null;
  if (observer) observer.observe(host);
  else window.addEventListener("resize", resize);

  const onVisibility = () => (document.hidden ? stopLoop() : startLoop());
  document.addEventListener("visibilitychange", onVisibility);

  // Re-read the disposition colour whenever the theme flips, so the orb matches the palette.
  const themeWatcher = new MutationObserver(() => {
    color = colorFor(tone);
    draw(performance.now());
  });
  themeWatcher.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  resize();
  startLoop();

  const handle = {
    setTone(next) {
      if (next === tone) return;
      tone = next;
      color = colorFor(tone);
      draw(performance.now());
    },
    pulse() {
      ripple = 1;
      if (reduced.matches) draw(performance.now());
    },
    dispose() {
      stopLoop();
      if (observer) observer.disconnect();
      else window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", onVisibility);
      themeWatcher.disconnect();
      canvas.remove();
      if (live === handle) live = null;
    },
  };

  live = handle;
  return handle;
}