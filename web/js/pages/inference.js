// Page 5 — Inference Verification: signed, hash-chained inference records; chain verification; tamper lab;
// offline verification bundle (GET /api/provenance, POST /api/provenance/{infer,verify,tamper}).

import { html, setHTML, $, arr, obj, isNum } from "../util.js";
import { api, ApiError, assetUrl, urls } from "../api.js";
import { CHECK_LABEL, CHECK_ORDER, TAMPER_KINDS, detectionsSummary, fmtClock, fmtNum, fmtTime, shortHash } from "../format.js";
import { approvedChip, badge } from "../components/badge.js";
import { banner, callout, card, kv, pageHead } from "../components/card.js";
import { codeBlock, commandLine, digest } from "../components/digest.js";
import { emptyState, errorState, loading } from "../components/emptyState.js";
import { mountTable } from "../components/dataTable.js";
import { openDrawer } from "../components/drawer.js";
import { detectionList } from "../components/detections.js";
import { icons } from "../components/icons.js";
import { thumb } from "../components/imageOverlay.js";
import { toast, toastError } from "../components/toast.js";
import { uploadForm, bindUpload } from "../components/upload.js";

const GENESIS = "0".repeat(64);

const OFFLINE_COMMANDS = [
  "python verify.py records.jsonl --pubkey public_key.pem --approved approved_models.json --checkpoint checkpoint.json",
  "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in payloads/record-0000.json -sigfile sigs/record-0000.sig",
];

// page-local state (reset when the page is re-rendered)
let lastVerification = null;

function modelName(rec, approved) {
  const a = approved[rec.model_sha256];
  const p = obj(rec.envelope?.payload?.model);
  return a?.name ? `${a.name}${a.version ? ` v${a.version}` : ""}` : p.name || rec.model_id || "—";
}

function mark(status, detail) {
  const s = status === "pass" ? "pass" : status === "fail" ? "fail" : "skipped";
  const icon = s === "pass" ? icons.check() : s === "fail" ? icons.x() : icons.minus();
  return html`<span class="mark ${s}" title="${detail || s}" aria-label="${s}: ${detail || ""}">${icon}</span>`;
}

/** Per-record check matrix of a ChainVerificationResult. */
export function verificationMatrix(v, { maxHeight = 460 } = {}) {
  const recs = arr(v?.records);
  if (!recs.length) return html`<div class="muted small">No records were verified.</div>`;
  const present = new Set(recs.flatMap((r) => arr(r.checks).map((c) => c.check)));
  const cols = [...CHECK_ORDER.filter((c) => present.has(c)), ...Array.from(present).filter((c) => !CHECK_ORDER.includes(c))];
  return html`<div class="table-wrap" style="max-height:${maxHeight}px">
    <table class="tbl compact matrix">
      <thead><tr><th>#</th><th>Seq</th><th>Record hash</th>${cols.map((c) => html`<th class="rot" title="${c}">${CHECK_LABEL[c] || c}</th>`)}<th>Valid</th><th>Failure reasons</th></tr></thead>
      <tbody>${recs.map((r) => {
        const byCheck = new Map(arr(r.checks).map((c) => [c.check, c]));
        return html`<tr class="${r.valid ? "" : "is-selected"}">
          <td class="num">${r.index}</td>
          <td class="num">${r.sequence ?? "—"}</td>
          <td><span class="mono small" title="${r.record_hash || ""}">${r.record_hash ? shortHash(r.record_hash, 8, 4) : "—"}</span></td>
          ${cols.map((c) => {
            const ch = byCheck.get(c);
            return html`<td class="cell">${ch ? mark(ch.status, ch.detail) : html`<span class="faint">·</span>`}</td>`;
          })}
          <td>${r.valid ? badge("valid", "accept") : badge("invalid", "quarantine")}</td>
          <td>${arr(r.failures).length ? html`<ul class="reason-list">${arr(r.failures).map((f) => html`<li>${f}</li>`)}</ul>` : html`<span class="faint">—</span>`}</td>
        </tr>`;
      })}</tbody>
    </table>
  </div>
  <div class="chart-legend"><span>${mark("pass", "pass")} pass</span><span>${mark("fail", "fail")} fail</span><span>${mark("skipped", "skipped")} skipped (input not available to the verifier)</span></div>`;
}

function verificationBanner(v, { kicker = "Chain verification" } = {}) {
  return banner({
    tone: v.valid ? "accept" : "quarantine",
    kicker,
    title: v.valid ? "Chain verified" : "Chain verification FAILED",
    text: v.summary,
    aside: html`<div class="stack" style="gap:6px;align-items:flex-end">
      <strong class="num" style="font-size:22px">${fmtNum(v.n_valid)} / ${fmtNum(v.n_records)}</strong><span class="small muted">records valid</span></div>`,
  });
}

function verificationDetail(v) {
  const cp = obj(v.checkpoint);
  return html`<div class="stack">
    ${verificationBanner(v)}
    <div class="grid g3">
      <div class="stat inset"><div class="stat-label">Signing key</div><div class="stat-value sm mono">${v.key_id || "—"}</div></div>
      <div class="stat inset"><div class="stat-label">Head hash</div><div class="stat-value sm">${digest(v.head_hash, { head: 14, tail: 6 })}</div></div>
      <div class="stat inset"><div class="stat-label">Checkpoint</div><div class="stat-value sm">${v.checkpoint ? "supplied" : "not supplied"}</div>
        <div class="stat-sub">${v.checkpoint ? `signed head at sequence ${cp.payload?.sequence ?? cp.sequence ?? "?"}` : "tail truncation cannot be detected without it"}</div></div>
    </div>
    ${arr(v.errors).length ? html`<div class="callout t-quarantine"><div><strong>Errors</strong><ul class="reason-list">${arr(v.errors).map((e) => html`<li>${e}</li>`)}</ul></div></div>` : ""}
    ${verificationMatrix(v)}
    <div class="muted small">Verified ${fmtTime(v.verified_at)}</div>
  </div>`;
}

function openRecordDrawer(rec, approved) {
  const verif = arr(lastVerification?.records).find((r) => r.record_hash === rec.record_hash || r.sequence === rec.sequence);
  const isApproved = !!approved[rec.model_sha256];
  let envText = "";
  try {
    envText = JSON.stringify(rec.envelope, null, 2);
  } catch (_) {
    envText = String(rec.envelope);
  }
  openDrawer({
    kicker: "Signed inference record",
    title: `Record #${rec.sequence}`,
    head: html`${approvedChip(isApproved)} ${verif ? (verif.valid ? badge("verified", "accept") : badge("invalid", "quarantine")) : badge("not yet verified", "muted")}`,
    body: html`
      <section class="drawer-section">${kv([
        ["Model", html`${modelName(rec, approved)} <span class="mono small faint">${rec.model_id}</span>`],
        ["Model SHA-256", digest(rec.model_sha256, { full: true })],
        ["Timestamp", html`${fmtTime(rec.timestamp)} <span class="faint small">(asserted by the signer)</span>`],
        ["Run id", html`<span class="mono small">${rec.run_id}</span>`],
        ["Input", html`${digest(rec.input_sha256)} ${rec.input_source ? html`<span class="small muted">${rec.input_source}</span>` : ""}`],
        ["Config digest", digest(rec.config_sha256)],
        ["Output digest", digest(rec.output_sha256)],
        ["Previous record", rec.prev_record_hash === GENESIS ? html`<span class="muted">genesis (64 zeros)</span>` : digest(rec.prev_record_hash)],
        ["Record hash", digest(rec.record_hash)],
        ["Key id", html`<span class="mono">${rec.key_id}</span>`],
        ["Signature", html`<span class="mono small wrap-anywhere">${rec.signature}</span>`],
      ])}</section>
      <section class="drawer-section"><h3>Detections (${arr(rec.detections).length})</h3>${detectionList(rec.detections)}</section>
      ${verif
        ? html`<section class="drawer-section"><h3>Checks from the last verification</h3>
            <div class="table-wrap"><table class="tbl compact"><thead><tr><th>Check</th><th>Status</th><th>Detail</th></tr></thead>
            <tbody>${arr(verif.checks).map((c) => html`<tr><td>${CHECK_LABEL[c.check] || c.check}</td><td>${mark(c.status, c.detail)}</td><td class="small">${c.detail}</td></tr>`)}</tbody></table></div>
            ${arr(verif.failures).length ? html`<ul class="reason-list mt-8">${arr(verif.failures).map((f) => html`<li>${f}</li>`)}</ul>` : ""}</section>`
        : html`<section class="drawer-section">${callout("Press “Verify chain” to check this record's signature, hashes, chain link and model approval.", { tone: "muted" })}</section>`}
      <section class="drawer-section"><h3>Exact signed envelope</h3>
        <p class="muted small">The signature is Ed25519 over the canonical JSON of <code>payload</code> (sorted keys, no whitespace, UTF-8, no floats); <code>record_hash</code> is its SHA-256.</p>
        ${codeBlock(envText)}</section>`,
  });
}

// ------------------------------------------------------------------------------------------ page

export async function render(ctx) {
  const { el, state } = ctx;
  lastVerification = null;
  let prov = null;
  let provErr = null;
  try {
    prov = await ctx.api.provenance();
  } catch (err) {
    provErr = err;
  }
  if (!ctx.isCurrent()) return;
  if (provErr && !(provErr instanceof ApiError && provErr.status === 404)) throw provErr;

  const records = arr(prov?.records);
  const approved = obj(prov?.approved_models);
  const noLog = !prov || (!records.length && !state.run?.provenance_log_id);

  setHTML(
    el,
    html`<div class="stack-lg">
      ${pageHead({
        step: 5,
        title: "Inference Verification",
        lede: "Every inference is sealed into an Ed25519-signed, hash-chained record. Anyone holding the public key can verify the log offline — and any edit, substitution, replay or deletion breaks a specific check.",
      })}
      ${noLog
        ? emptyState({
            title: "No inference log yet",
            message: "Run a scenario to create a signed log (the attack scenario also adds records signed for an unapproved model), or sign an inference below.",
          })
        : html`<div class="grid g-tiles">
            <div class="stat"><div class="stat-label">Records</div><div class="stat-value">${fmtNum(prov.n_records ?? records.length)}</div><div class="stat-sub mono">${prov.log_id || ""}</div></div>
            <div class="stat"><div class="stat-label">Head hash</div><div class="stat-value sm">${digest(prov.head_hash, { head: 12, tail: 6 })}</div><div class="stat-sub">hash of the newest record</div></div>
            <div class="stat"><div class="stat-label">Signing key id</div><div class="stat-value sm mono">${prov.key_id || "—"}</div><div class="stat-sub">Ed25519</div></div>
            <div class="stat"><div class="stat-label">Approved models</div><div class="stat-value sm">${fmtNum(Object.keys(approved).length)}</div>
              <div class="stat-sub">${Object.values(approved).map((a) => a?.name || a?.model_id).filter(Boolean).join(", ") || "—"}</div></div>
          </div>`}
      <div class="row">
        <button type="button" class="btn btn-primary" id="pv-verify-btn" ${noLog ? html`disabled` : ""}>${icons.shieldCheck()} Verify chain</button>
        <a class="btn" href="${urls.provenanceExport()}" download ${noLog ? html`aria-disabled="true" tabindex="-1"` : ""}>${icons.download()} Export verification bundle</a>
        <a class="btn btn-ghost" href="${urls.publicKey()}" download>${icons.key()} Public key (PEM)</a>
      </div>
      <div id="pv-verify"></div>
      ${noLog ? "" : card({ title: "Signed records", sub: "Click a record to see its exact signed envelope", body: html`<div id="pv-records"></div>` })}
      <div class="grid g2">
        ${card({ title: "Sign a new inference", sub: "Run a model on a battery image and append the signed record to the current log", body: html`<div id="pv-sign">${loading()}</div>` })}
        ${card({
          title: "Tamper Lab",
          sub: "Each attack is applied to a COPY of the log, which is then verified. The real log is never modified.",
          body: html`<div class="stack">
            <div class="field"><label for="pv-target">Target record</label>
              <select class="input" id="pv-target"><option value="">Automatic (a valid record from an approved model)</option>
                ${records.map((r) => html`<option value="${r.sequence}">#${r.sequence} · ${modelName(r, approved)} · ${approved[r.model_sha256] ? "approved" : "not approved"}</option>`)}
              </select></div>
            <div class="tamper-buttons" role="group" aria-label="Tamper attacks">
              ${TAMPER_KINDS.map((t) => html`<button type="button" class="btn btn-danger" data-tamper="${t.kind}" ${noLog ? html`disabled` : ""}>${t.label}</button>`)}
            </div>
            <div class="muted small">Alter output · swap the model digest · change the inference configuration · replay a record · delete a record from the middle of the chain.</div>
          </div>`,
        })}
      </div>
      <div id="pv-tamper"></div>
      <div class="grid g2">
        ${card({
          title: "Verify offline",
          sub: "The exported bundle contains records.jsonl, public_key.pem, approved_models.json, checkpoint.json, verify.py (standard library only) and OpenSSL-ready payloads/ and sigs/",
          body: html`<div class="stack">${OFFLINE_COMMANDS.map((c) => commandLine(c))}
            <div><a class="btn btn-sm" href="${urls.provenanceExport()}" download>${icons.download()} Download bundle.zip</a></div>
            <hr class="divider"/>
            ${uploadForm({ id: "pv-up", accept: ".jsonl,.json,application/x-ndjson,text/plain", label: "Or verify a records.jsonl file here", button: "Verify file" })}</div>`,
        })}
        ${card({
          title: "Limits of this guarantee",
          body: html`<ul class="bullets">
            <li><strong>Compromised signing key:</strong> whoever holds the private key can sign records that verify. Protect and rotate the key; a signature proves origin and integrity, not that the output is correct.</li>
            <li><strong>Signer-asserted timestamps:</strong> times are ordered by the hash chain but not attested by an independent time source.</li>
            <li><strong>Tail truncation:</strong> dropping the newest records leaves a valid, shorter chain; it is detected only against an external signed checkpoint of the head hash.</li>
            <li><strong>Model approval</strong> is checked against the approved-model registry by SHA-256; a record from an unapproved model can still carry a valid signature.</li>
          </ul>`,
        })}
      </div>
    </div>`,
  );

  // ---- records table
  const recEl = $("#pv-records", el);
  let table = null;
  if (recEl) {
    table = mountTable(recEl, {
      columns: [
        { key: "sequence", label: "Seq", num: true },
        { key: "timestamp", label: "Time (UTC)", render: (r) => html`<span class="mono small" title="${fmtTime(r.timestamp)}">${fmtClock(r.timestamp)}</span>` },
        {
          key: "model",
          label: "Model",
          value: (r) => modelName(r, approved),
          render: (r) => html`<div class="cell-title">${modelName(r, approved)}</div><div class="row gap-8" style="margin-top:3px">${approvedChip(!!approved[r.model_sha256])}</div>`,
        },
        { key: "input_sha256", label: "Input", render: (r) => html`${digest(r.input_sha256, { head: 8, tail: 4 })}${r.input_source ? html`<div class="cell-sub">${r.input_source}</div>` : ""}` },
        { key: "detections", label: "Detections", value: (r) => arr(r.detections).length, render: (r) => detectionsSummary(r.detections) },
        { key: "record_hash", label: "Record hash", render: (r) => digest(r.record_hash, { head: 8, tail: 4 }) },
        { key: "prev_record_hash", label: "Prev hash", render: (r) => (r.prev_record_hash === GENESIS ? html`<span class="faint">genesis</span>` : digest(r.prev_record_hash, { head: 8, tail: 4 })) },
      ],
      rows: records,
      onRowClick: (r) => openRecordDrawer(r, approved),
      rowLabel: (r) => `Open signed record ${r.sequence}`,
      initialSort: { key: "sequence", dir: "asc" },
      maxHeight: 520,
      compact: true,
    });
  }

  // ---- verify
  const verifyEl = $("#pv-verify", el);
  const doVerify = async () => {
    const btn = $("#pv-verify-btn", el);
    btn.disabled = true;
    setHTML(verifyEl, loading("Verifying signatures, hashes and chain links…"));
    try {
      const v = await api.verify(null);
      if (!ctx.isCurrent()) return;
      lastVerification = v;
      setHTML(verifyEl, card({ title: "Verification result", sub: "Current log, verified against the approved-model registry", body: verificationDetail(v) }));
    } catch (err) {
      setHTML(verifyEl, errorState(err, { title: "Verification failed to run", retry: false }));
      toastError(err, "Verification failed");
    } finally {
      if (document.contains(btn)) btn.disabled = false;
    }
  };
  $("#pv-verify-btn", el).addEventListener("click", doVerify);

  bindUpload(el, "pv-up", async (file) => {
    setHTML(verifyEl, loading(`Verifying ${file.name}…`));
    try {
      const v = await api.verifyUpload(file);
      if (!ctx.isCurrent()) return;
      setHTML(verifyEl, card({ title: `Verification of ${file.name}`, sub: "Uploaded log, verified against the approved-model registry", body: verificationDetail(v) }));
      verifyEl.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      setHTML(verifyEl, errorState(err, { title: "The uploaded file could not be verified", retry: false }));
      toastError(err, "Verification failed");
    }
  });

  // ---- sign a new inference
  const signEl = $("#pv-sign", el);
  Promise.all([ctx.load.models().catch((e) => e), ctx.load.battery().catch((e) => e)]).then(([models, battery]) => {
    if (!ctx.isCurrent() || !document.contains(signEl)) return;
    if (models instanceof Error || battery instanceof Error) {
      setHTML(signEl, errorState(models instanceof Error ? models : battery, { title: "Could not load models or the battery", retry: false }));
      return;
    }
    const items = arr(battery?.items);
    let chosen = items[0]?.id || null;
    setHTML(
      signEl,
      html`<div class="stack">
        <div class="field"><label for="pv-model">Model</label>
          <select class="input" id="pv-model">${arr(models).map((m) => html`<option value="${m.model_id}">${m.name}${m.version ? ` v${m.version}` : ""} — ${m.approved ? "approved" : "NOT approved"}</option>`)}</select></div>
        <div class="field"><span class="field-label">Battery image <span class="faint">(${items.length} fixed inputs · battery ${battery?.battery_id || ""})</span></span>
          <div class="battery-picker" role="listbox" aria-label="Battery images" id="pv-battery">
            ${items.map(
              (it, i) => html`<button type="button" class="gtile ${i === 0 ? "is-selected" : ""}" role="option" aria-selected="${i === 0 ? "true" : "false"}" data-battery="${it.id}" title="${it.description || it.category || it.id}">
                ${thumb(it.uri || urls.batteryImage(it.id), { alt: "", pixelated: true })}
                <span class="gt-name">${it.id}</span>
              </button>`,
            )}
          </div></div>
        <div class="row"><button type="button" class="btn btn-primary" id="pv-sign-btn" ${items.length ? "" : html`disabled`}>${icons.signature()} Sign inference</button>
          <span class="muted small" id="pv-chosen">${items[0] ? `${items[0].id} · ${items[0].category || ""}` : "No battery items"}</span></div>
      </div>`,
    );
    $("#pv-battery", signEl).addEventListener("click", (ev) => {
      const b = ev.target instanceof Element ? ev.target.closest("[data-battery]") : null;
      if (!b) return;
      chosen = b.getAttribute("data-battery");
      for (const x of signEl.querySelectorAll("[data-battery]")) {
        const sel = x === b;
        x.classList.toggle("is-selected", sel);
        x.setAttribute("aria-selected", sel ? "true" : "false");
      }
      const it = items.find((i) => i.id === chosen);
      $("#pv-chosen", signEl).textContent = it ? `${it.id} · ${it.category || ""}${it.description ? ` — ${it.description}` : ""}` : chosen;
    });
    $("#pv-sign-btn", signEl).addEventListener("click", async () => {
      const btn = $("#pv-sign-btn", signEl);
      btn.disabled = true;
      try {
        const rec = await api.infer({ model_id: $("#pv-model", signEl).value, battery_id: chosen });
        toast(`Record #${rec.sequence} appended and signed (${detectionsSummary(rec.detections)}).`, { title: "Inference signed", tone: "accept" });
        const again = await ctx.api.provenance();
        if (!ctx.isCurrent()) return;
        if (table) {
          table.update(arr(again.records));
          const row = table.rowElement((r) => r.record_hash === rec.record_hash);
          if (row) {
            row.classList.add("is-flash");
            row.scrollIntoView({ block: "nearest" });
          }
          if (lastVerification) setHTML(verifyEl, callout("The log changed since the last verification — press “Verify chain” again.", { tone: "review" }));
          lastVerification = null;
        } else ctx.rerender();
      } catch (err) {
        toastError(err, "Could not sign the inference");
      } finally {
        if (document.contains(btn)) btn.disabled = false;
      }
    });
  });

  // ---- tamper lab
  const tamperEl = $("#pv-tamper", el);
  el.querySelectorAll("[data-tamper]").forEach((b) =>
    b.addEventListener("click", async () => {
      const kind = b.getAttribute("data-tamper");
      const tv = $("#pv-target", el).value;
      const target = tv === "" ? null : Number(tv);
      for (const x of el.querySelectorAll("[data-tamper]")) x.disabled = true;
      setHTML(tamperEl, loading("Tampering with a copy of the log and verifying it…"));
      try {
        const t = await api.tamper(kind, isNum(target) ? target : null);
        if (!ctx.isCurrent()) return;
        const label = TAMPER_KINDS.find((k) => k.kind === kind)?.label || kind;
        const dl = assetUrl(t.tampered_log_uri);
        setHTML(
          tamperEl,
          card({
            eyebrow: `Tamper Lab · ${label}`,
            title: t.title,
            sub: t.description,
            actions: t.detected ? badge("DETECTED", "accept", { size: "xl" }) : badge("NOT DETECTED", "quarantine", { size: "xl" }),
            body: html`<div class="stack">
              <div class="grid g2">
                <div>${kv([
                  ["Attack", label],
                  ["Target record", t.target_sequence !== null && t.target_sequence !== undefined ? `#${t.target_sequence}` : "—"],
                  ["Expected failure", html`<strong>${CHECK_LABEL[t.expected_failure] || t.expected_failure}</strong>`],
                  ["Tampered copy", html`${fmtNum(t.verification?.n_valid)} / ${fmtNum(t.verification?.n_records)} records valid`],
                ])}
                ${dl ? html`<div class="mt-8"><a class="btn btn-sm" href="${dl}" download>${icons.download()} Download tampered log (JSONL)</a></div>` : ""}</div>
                <div>${arr(t.detected_reasons).length
                  ? html`<div class="field-label mb-8">Detected because</div><ul class="reason-list">${arr(t.detected_reasons).map((r) => html`<li>${r}</li>`)}</ul>`
                  : html`<span class="muted">No failure reasons were reported.</span>`}</div>
              </div>
              <div><div class="field-label mb-8">Verification of the tampered copy</div>${verificationMatrix(t.verification, { maxHeight: 360 })}</div>
              <div id="pv-real"></div>
            </div>`,
          }),
        );
        // the real log is untouched: re-verify it and show the actual result
        const realEl = $("#pv-real", tamperEl);
        setHTML(realEl, loading("Re-verifying the real log…"));
        const prior = lastVerification;
        try {
          const v = await api.verify(null);
          if (!ctx.isCurrent()) return;
          lastVerification = v;
          if (verifyEl.childElementCount)
            setHTML(verifyEl, card({ title: "Verification result", sub: "Current log, verified against the approved-model registry", body: verificationDetail(v) }));
          const same = prior && prior.head_hash === v.head_hash && prior.n_valid === v.n_valid && prior.n_records === v.n_records;
          setHTML(
            realEl,
            html`<div class="callout ${v.valid ? "t-accept" : "t-review"}"><span class="c-icon">${v.valid ? icons.shieldCheck() : icons.info()}</span>
              <div><strong>The real log is untouched.</strong> Re-verified just now: ${v.summary}
              (${fmtNum(v.n_valid)} / ${fmtNum(v.n_records)} records valid, head ${shortHash(v.head_hash, 10, 4)})${
                same ? " — identical to the verification before this tamper test." : "."
              }${!v.valid ? html` <button type="button" class="btn btn-sm" data-show-verify="1">Show the per-record checks</button>` : ""}</div></div>`,
          );
          if (!v.valid) {
            const link = realEl.querySelector("[data-show-verify]");
            if (link)
              link.addEventListener("click", (e) => {
                e.preventDefault();
                setHTML(verifyEl, card({ title: "Verification result", sub: "Current log, verified against the approved-model registry", body: verificationDetail(v) }));
                verifyEl.scrollIntoView({ behavior: "smooth", block: "start" });
              });
          }
        } catch (err) {
          setHTML(realEl, errorState(err, { title: "Could not re-verify the real log", retry: false }));
        }
      } catch (err) {
        setHTML(tamperEl, errorState(err, { title: "The tamper test failed to run", retry: false }));
        toastError(err, "Tamper test failed");
      } finally {
        for (const x of el.querySelectorAll("[data-tamper]")) x.disabled = false;
      }
    }),
  );
}
