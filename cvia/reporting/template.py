"""Jinja2 template for the self-contained HTML assurance report (rendered by :mod:`cvia.reporting.html`).

Constraints honoured by this template: no external URL, script, stylesheet or font (system font stack, inline
CSS only); images appear only as ``data:`` URIs prepared by the renderer; every dynamic value is escaped by
Jinja autoescaping (the template never uses ``|safe``); print-friendly (A4, page breaks between major parts,
rows and finding cards not split across pages).
"""

REPORT_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="{{ r.tool.get('name', 'cvia') }} {{ r.tool.get('version', '') }}">
<title>CVIA Assurance Report {{ r.report_id }}</title>
<style>
:root{
  --ink:#1b2430; --muted:#5b6674; --line:#d6dbe1; --soft:#f3f5f7; --paper:#ffffff; --accent:#1f3a5f;
  --accept:#1d6b3a; --accept-bg:#e3f3e8; --review:#8a5a00; --review-bg:#fdf1d8; --quarantine:#a1161b; --quarantine-bg:#fbe4e4;
  --info:#51606f; --low:#28628f; --medium:#8a5a00; --high:#b3401a; --critical:#a1161b;
}
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0 auto;max-width:1120px;padding:24px 20px 60px;color:var(--ink);background:var(--paper);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"Noto Sans",sans-serif;
  font-size:14px;line-height:1.5}
h1{font-size:26px;margin:0 0 4px;color:var(--accent)}
h2{font-size:20px;margin:0 0 12px;padding-bottom:6px;border-bottom:2px solid var(--accent);color:var(--accent)}
h3{font-size:16px;margin:18px 0 8px}
h4{font-size:14px;margin:12px 0 6px}
p{margin:6px 0}
code,pre,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;font-size:12px}
pre{background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:8px 10px;white-space:pre-wrap;
  word-break:break-all;margin:6px 0}
table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:13px}
th,td{border:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr{break-inside:avoid;page-break-inside:avoid}
.wrap{word-break:break-all}
.muted{color:var(--muted)}
.small{font-size:12px}
section.part{margin-top:30px}
.cover{border:1px solid var(--line);border-top:6px solid var(--accent);border-radius:6px;padding:20px 22px;margin-bottom:18px}
.cover .sub{color:var(--muted);margin-bottom:12px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:4px 18px;margin:12px 0}
.meta div{font-size:13px}
.meta b{display:inline-block;min-width:110px;color:var(--muted);font-weight:600}
.headline{font-size:17px;font-weight:600;margin-top:12px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:700;letter-spacing:.02em;
  text-transform:uppercase;border:1px solid transparent;white-space:nowrap}
.badge.big{font-size:16px;padding:4px 14px;border-radius:14px}
.d-accept{color:var(--accept);background:var(--accept-bg);border-color:var(--accept)}
.d-review{color:var(--review);background:var(--review-bg);border-color:var(--review)}
.d-quarantine{color:var(--quarantine);background:var(--quarantine-bg);border-color:var(--quarantine)}
.d-none{color:var(--muted);background:var(--soft);border-color:var(--line)}
.s-info{color:#fff;background:var(--info)} .s-low{color:#fff;background:var(--low)} .s-medium{color:#fff;background:var(--medium)}
.s-high{color:#fff;background:var(--high)} .s-critical{color:#fff;background:var(--critical)}
.st-supported{color:var(--accept);background:var(--accept-bg);border-color:var(--accept)}
.st-partial{color:var(--review);background:var(--review-bg);border-color:var(--review)}
.st-unsupported{color:var(--quarantine);background:var(--quarantine-bg);border-color:var(--quarantine)}
.st-computed{color:var(--accept);background:var(--accept-bg);border-color:var(--accept)}
.st-not_assessed,.st-skipped{color:var(--muted);background:var(--soft);border-color:var(--line)}
.st-error,.st-fail{color:var(--quarantine);background:var(--quarantine-bg);border-color:var(--quarantine)}
.st-pass{color:var(--accept);background:var(--accept-bg);border-color:var(--accept)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin:10px 0}
.card{border:1px solid var(--line);border-radius:6px;padding:10px 12px;break-inside:avoid;page-break-inside:avoid}
.card h4{margin:0 0 6px}
.counts{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.counts span{border:1px solid var(--line);border-radius:4px;padding:3px 9px;font-size:13px}
.na{border:1px dashed var(--muted);background:var(--soft);border-radius:6px;padding:10px 12px;margin:8px 0}
.toc{columns:2;column-gap:28px;margin:8px 0 0;padding-left:18px}
.toc a{color:var(--accent);text-decoration:none}
.bar{display:flex;height:14px;width:100%;min-width:140px;background:var(--soft);border:1px solid var(--line);border-radius:3px;overflow:hidden}
.bar span{display:block;height:100%}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;margin:4px 0 8px}
.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.hbar{position:relative;height:12px;background:var(--soft);border:1px solid var(--line);border-radius:2px;min-width:120px}
.hbar span{position:absolute;left:0;top:0;bottom:0;background:var(--accent)}
.hbar span.over{background:var(--quarantine)}
.hbar em{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}
.finding{border:1px solid var(--line);border-left:5px solid var(--info);border-radius:5px;padding:10px 12px;margin:10px 0;
  break-inside:avoid;page-break-inside:avoid}
.finding.sev-low{border-left-color:var(--low)} .finding.sev-medium{border-left-color:var(--medium)}
.finding.sev-high{border-left-color:var(--high)} .finding.sev-critical{border-left-color:var(--critical)}
.finding .fhead{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.finding .ftitle{font-weight:700;font-size:15px;margin-right:6px}
.finding .fmeta{color:var(--muted);font-size:12px;margin:3px 0 6px}
.evidence{margin:8px 0 4px;padding:8px 10px;background:#fafbfc;border:1px solid var(--line);border-radius:4px}
.evidence .etitle{font-weight:600}
.thumbs{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0}
figure{margin:0;max-width:260px}
figcaption{font-size:11px;color:var(--muted);word-break:break-all}
.imgbox{position:relative;display:inline-block;line-height:0;border:1px solid var(--line)}
.imgbox img{display:block;max-width:240px;height:auto;image-rendering:pixelated}
.imgbox.patch img{max-width:72px;min-width:48px}
.imgbox.thumb img{max-width:128px}
.imgbox .box{position:absolute;border:2px solid #f59e0b}
.imgbox .box.hl{border-color:#dc2626}
.imgbox .box.info{border-color:#2563eb;border-style:dashed}
.uri{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;color:var(--muted);word-break:break-all}
ul.tight{margin:4px 0;padding-left:20px} ul.tight li{margin:2px 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:760px){.two{grid-template-columns:1fr}.toc{columns:1}}
@page{size:A4;margin:14mm 12mm}
@media print{
  body{max-width:none;padding:0;font-size:11.5px}
  section.part{break-before:page;page-break-before:always;margin-top:0}
  .cover{break-after:avoid}
  a{color:inherit;text-decoration:none}
  .finding,.card,.evidence{box-shadow:none}
  pre{max-height:none}
}
</style>
</head>
<body>

{%- macro disp(d, big=False) -%}
<span class="badge {{ 'big ' if big else '' }}d-{{ d or 'none' }}">{{ d or 'n/a' }}</span>
{%- endmacro -%}
{%- macro sev(s) -%}<span class="badge s-{{ s }}">{{ s }}</span>{%- endmacro -%}
{%- macro stat(s) -%}<span class="badge st-{{ s }}">{{ s | replace('_', ' ') }}</span>{%- endmacro -%}
{%- macro image(im) -%}
<figure>
{%- if im.src %}
<div class="imgbox {{ im.size }}"><img src="{{ im.src }}" alt="{{ im.caption or 'evidence image' }}">
{%- for b in im.boxes %}<div class="box{{ ' hl' if b.hl else '' }}{{ ' info' if b.info else '' }}" style="left:{{ b.x }}%;top:{{ b.y }}%;width:{{ b.w }}%;height:{{ b.h }}%" title="{{ b.label }}"></div>{% endfor -%}
</div>
{%- elif im.uri %}
<div class="uri">[image not embedded] {{ im.uri }}</div>
{%- else %}
<div class="uri">no image recorded</div>
{%- endif %}
{%- if im.caption %}<figcaption>{{ im.caption }}</figcaption>{% endif %}
{%- if im.src and im.uri %}<figcaption>{{ im.uri }}</figcaption>{% endif %}
</figure>
{%- endmacro -%}
{%- macro evidence(e) -%}
<div class="evidence">
  <div class="etitle">{{ e.title }} <span class="muted small">({{ e.kind }})</span></div>
  {%- if e.description %}<div class="small">{{ e.description }}</div>{% endif %}
  {%- if e.images %}<div class="thumbs">{% for im in e.images %}{{ image(im) }}{% endfor %}</div>{% endif %}
  {%- if e.caption %}<div class="small muted">{{ e.caption }}</div>{% endif %}
  {%- if e.table %}
  <table><thead><tr>{% for c in e.table.columns %}<th>{{ c }}</th>{% endfor %}</tr></thead>
  <tbody>{% for row in e.table.rows %}<tr>{% for cell in row %}<td>{{ cell }}</td>{% endfor %}</tr>{% endfor %}</tbody></table>
  {%- if e.table.omitted %}<div class="small muted">{{ e.table.omitted }} further rows omitted here; see report.json.</div>{% endif %}
  {%- endif %}
  {%- if e.chart %}
  <table><tbody>{% for b in e.chart.bars %}<tr><td style="width:30%">{{ b.label }}</td><td class="num" style="width:14%">{{ b.value }}</td>
  <td><div class="hbar"><span class="{{ 'over' if b.over else '' }}" style="width:{{ b.pct }}%"></span>{% if e.chart.threshold_pct is not none %}<em style="left:{{ e.chart.threshold_pct }}%"></em>{% endif %}</div></td></tr>{% endfor %}</tbody></table>
  {%- for n in e.chart.notes %}<div class="small muted">{{ n }}</div>{% endfor %}
  {%- if e.chart.omitted %}<div class="small muted">{{ e.chart.omitted }} further values omitted here.</div>{% endif %}
  {%- endif %}
  {%- if e.metrics %}
  <table><thead><tr><th>Metric</th><th>Value</th><th>Reference</th></tr></thead><tbody>
  {%- for m in e.metrics %}<tr><td>{{ m.name }}</td><td class="num">{{ m.value }}</td><td class="num">{{ m.reference }}</td></tr>{% endfor %}</tbody></table>
  {%- endif %}
  {%- if e.diff %}
  <div class="two"><div><h4>Before</h4><pre>{{ e.diff.before }}</pre></div><div><h4>After</h4><pre>{{ e.diff.after }}</pre></div></div>
  {%- if e.diff.fields %}<div class="small">Changed fields: {{ e.diff.fields | join(', ') }}</div>{% endif %}
  {%- endif %}
  {%- if e.text %}<pre>{{ e.text }}</pre>{% endif %}
  {%- if e.assets %}<div class="small muted">Assets: {% for a in e.assets %}{{ a }}{{ '; ' if not loop.last else '' }}{% endfor %}</div>{% endif %}
</div>
{%- endmacro -%}

<div class="cover">
  <h1>CVIA Assurance Report</h1>
  <div class="sub">Trustworthy Computer Vision Integrity Assurance for data, models and inference outputs in multi-contributor pipelines (SIH26228)</div>
  <div>{{ disp(r.overall_disposition, True) }}</div>
  <div class="headline">{{ r.headline }}</div>
  <div class="meta">
    <div><b>Tool</b>{{ r.tool.get('name', '') }} {{ r.tool.get('version', '') }}</div>
    <div><b>Mode</b>{{ r.tool.get('mode', '') }}</div>
    <div><b>Report id</b><span class="mono">{{ r.report_id }}</span></div>
    <div><b>Generated at</b>{{ r.generated_at }}</div>
    <div><b>Run id</b><span class="mono">{{ r.run.run_id }}</span></div>
    <div><b>Scenario</b>{{ r.run.scenario }}{% if r.run.seed is not none %} (seed {{ r.run.seed }}){% endif %}</div>
    <div><b>Signature</b>{% if r.signature %}Ed25519, key {{ r.signature.key_id }}{% else %}not signed{% endif %}</div>
    <div><b>Schema</b>{{ r.schema_version }}</div>
  </div>
  <p class="small muted">Findings are evidence-based suspicion derived from measurements, not proof of intent. This HTML page is a rendering of the signed report.json; verify the JSON signature (section "Signature") before relying on it.</p>
</div>

<nav>
<strong>Contents</strong>
<ol class="toc">
{%- for id, title in toc %}<li><a href="#{{ id }}">{{ title }}</a></li>{% endfor %}
</ol>
</nav>

<section class="part" id="summary">
<h2>Executive summary</h2>
<ul class="tight">{% for p in r.key_points %}<li>{{ p }}</li>{% endfor %}</ul>
<h3>Finding counts</h3>
<div class="counts">
{%- for k, v in severity_counts %}<span>{{ sev(k) }} {{ v }}</span>{% endfor %}
</div>
<div class="counts">
{%- for k, v in disposition_counts %}<span>{{ disp(k) }} {{ v }}</span>{% endfor %}
</div>
<h3>Assessment sections</h3>
<table><thead><tr><th>Section</th><th>Status</th><th>Disposition</th><th>Summary</th></tr></thead><tbody>
{%- for key, s in sections %}
<tr><td><a href="#{{ key }}">{{ s.title }}</a></td><td>{{ stat(s.status) }}</td><td>{{ disp(s.disposition) }}</td>
<td>{{ s.summary }}{% if s.not_assessed_reason and s.status != 'not_assessed' %}<br><span class="muted">{{ s.not_assessed_reason }}</span>{% endif %}</td></tr>
{%- endfor %}
</tbody></table>
{%- if disposition_policy %}
<h3>Disposition policy</h3>
<ul class="tight small">{% for x in disposition_policy %}<li>{{ x }}</li>{% endfor %}</ul>
{%- endif %}
</section>

<section class="part" id="contributors">
<h2>Contributor risk</h2>
{%- if contributors %}
<p class="small muted">Risk = 100 &middot; (1 &minus; &prod;(1 &minus; w&middot;s)) over the evidence components; bar segments show each component's attributed points (segments sum to the score). Bands: &lt;25 low, 25&ndash;59 elevated, &ge;60 high. The score is a triage ranking, not a probability.</p>
<div class="legend">{% for name, label, color in component_legend %}<span><i style="background:{{ color }}"></i>{{ label }}</span>{% endfor %}</div>
<table><thead><tr><th>Contributor</th><th class="num">Images</th><th class="num">Annot.</th><th class="num">Flagged</th><th class="num">Risk</th><th>Band</th><th>Disposition</th><th style="width:26%">Component breakdown</th><th>Summary</th></tr></thead><tbody>
{%- for c in contributors %}
<tr><td><strong>{{ c.contributor }}</strong><div class="small muted">{{ c.formats | join(', ') }}</div></td>
<td class="num">{{ c.n_images }}</td><td class="num">{{ c.n_annotations }}</td><td class="num">{{ c.flagged_images }}</td>
<td class="num"><strong>{{ c.risk }}</strong></td><td>{{ c.band }}</td><td>{{ disp(c.disposition) }}</td>
<td><div class="bar">{% for seg in c.segments %}<span style="width:{{ seg.pct }}%;background:{{ seg.color }}" title="{{ seg.label }}: {{ seg.points }} pts"></span>{% endfor %}</div>
<div class="small">{% for seg in c.segments %}{{ seg.label }} {{ seg.points }}{{ '; ' if not loop.last else '' }}{% endfor %}</div></td>
<td class="small">{{ c.summary }}</td></tr>
{%- endfor %}
</tbody></table>
{%- else %}
<div class="na">Not assessed: no dataset audit in this report, so there are no contributor risk scores.</div>
{%- endif %}
</section>

<section class="part" id="findings">
<h2>Findings</h2>
{%- if not finding_groups %}
<p>No findings were produced by the assessed components.</p>
{%- endif %}
{%- for group in finding_groups %}
<h3>{{ group.title }} ({{ group.findings | length }})</h3>
{%- for f in group.findings %}
<div class="finding sev-{{ f.severity }}" id="f-{{ loop.index }}-{{ group.key }}">
  <div class="fhead"><span class="ftitle">{{ f.title }}</span>{{ sev(f.severity) }}{{ disp(f.disposition) }}{% if f.status != 'computed' %}{{ stat(f.status) }}{% endif %}</div>
  <div class="fmeta">confidence {{ f.confidence }} &middot; detector <span class="mono">{{ f.detector }}</span> v{{ f.detector_version }}{% if f.access_required %} &middot; access {{ f.access_required }}{% endif %} &middot; id <span class="mono">{{ f.id }}</span></div>
  <p>{{ f.reason }}</p>
  {%- if f.measurements %}
  <table><thead><tr><th>Measurement</th><th class="num">Value</th><th>Test</th><th>Unit</th><th>Meaning</th></tr></thead><tbody>
  {%- for m in f.measurements %}<tr><td class="mono">{{ m.name }}</td><td class="num">{{ m.value }}</td><td>{{ m.test }}</td><td>{{ m.unit }}</td><td class="small">{{ m.description }}</td></tr>{% endfor %}
  </tbody></table>
  {%- endif %}
  {%- if f.assets %}
  <div class="small"><strong>Affected assets ({{ f.n_assets }}):</strong> {% for a in f.assets %}{{ a }}{{ '; ' if not loop.last else '' }}{% endfor %}{% if f.assets_omitted %} &hellip; and {{ f.assets_omitted }} more{% endif %}</div>
  {%- endif %}
  {%- if f.risk_impact %}<div class="small"><strong>Risk impact:</strong> {% for ri in f.risk_impact %}{{ ri }}{{ '; ' if not loop.last else '' }}{% endfor %}</div>{% endif %}
  {%- for e in f.evidence %}{{ evidence(e) }}{% endfor %}
  {%- if f.evidence_omitted %}<div class="small muted">{{ f.evidence_omitted }} further evidence items omitted here; see report.json.</div>{% endif %}
  {%- if f.tags %}<div class="small muted">tags: {{ f.tags | join(', ') }}</div>{% endif %}
</div>
{%- endfor %}
{%- endfor %}
{%- if compact_findings %}
<h3>Further findings (summary only)</h3>
<p class="small muted">{{ compact_findings | length }} additional findings are listed without evidence to keep this page bounded; full detail is in report.json.</p>
<table><thead><tr><th>Severity</th><th>Disposition</th><th>Capability</th><th>Title</th><th>Id</th></tr></thead><tbody>
{%- for f in compact_findings %}<tr><td>{{ sev(f.severity) }}</td><td>{{ disp(f.disposition) }}</td><td>{{ f.capability }}</td><td>{{ f.title }}</td><td class="mono small">{{ f.id }}</td></tr>{% endfor %}
</tbody></table>
{%- endif %}
</section>

<section class="part" id="dataset">
<h2>Dataset audit</h2>
{%- set s = r.sections.get('dataset') %}
{%- if s and s.status != 'not_assessed' and ds %}
<p>{{ disp(s.disposition) }} {{ s.summary }}</p>
<div class="meta">
  <div><b>Dataset</b>{{ ds.name }}</div>
  <div><b>Manifest</b><span class="mono">{{ ds.manifest }}</span></div>
  <div><b>Images</b>{{ ds.n_images }}</div>
  <div><b>Annotations</b>{{ ds.n_annotations }}</div>
  <div><b>Categories</b>{{ ds.categories }}</div>
  <div><b>Reference</b>{{ ds.reference }}</div>
</div>
<h3>Submissions</h3>
<table><thead><tr><th>Contributor</th><th>Format</th><th class="num">Images</th><th class="num">Annotations</th><th class="num">Issues</th><th>Class mapping</th></tr></thead><tbody>
{%- for sub in ds.submissions %}<tr><td>{{ sub.contributor }}</td><td>{{ sub.format }}</td><td class="num">{{ sub.n_images }}</td><td class="num">{{ sub.n_annotations }}</td><td class="num">{{ sub.n_issues }}</td><td class="small">{{ sub.mapping }}</td></tr>{% endfor %}
</tbody></table>
<h3>Detectors</h3>
<table><thead><tr><th>Detector</th><th>Version</th><th>Status</th><th class="num">Findings</th><th class="num">Runtime (s)</th><th>Notes</th></tr></thead><tbody>
{%- for d in ds.detectors %}<tr><td class="mono">{{ d.detector }}</td><td>{{ d.version }}</td><td>{{ stat(d.status) }}</td><td class="num">{{ d.n_findings }}</td><td class="num">{{ d.runtime }}</td><td class="small">{{ d.notes }}</td></tr>{% endfor %}
</tbody></table>
<h3>Repeated-pattern clusters</h3>
{%- if ds.clusters %}
<table><thead><tr><th>Cluster</th><th>Pattern</th><th class="num">Images</th><th>Sources</th><th class="num">Concentration</th><th class="num">Enrichment p</th><th>Label association</th><th>Placement</th><th class="num">Suspicion</th></tr></thead><tbody>
{%- for c in ds.clusters %}<tr><td class="mono">{{ c.cluster_id }}</td><td>{{ image(c.pattern) }}</td><td class="num">{{ c.support }}</td><td class="small">{{ c.sources }}</td><td class="num">{{ c.concentration }}</td><td class="num">{{ c.p }}</td><td class="small">{{ c.label }}</td><td>{{ c.placement }}</td><td class="num"><strong>{{ c.suspicion }}</strong>{% if c.suspicious %}<br><span class="badge d-review">suspicious</span>{% endif %}</td></tr>{% endfor %}
</tbody></table>
{%- else %}<p class="muted">No repeated-pattern clusters were found.</p>{% endif %}
<h3>Duplicate clusters</h3>
{%- if ds.duplicates %}
<table><thead><tr><th>Cluster</th><th>Kind</th><th class="num">Members</th><th>Contributors</th><th>Label conflict</th><th>Labels</th></tr></thead><tbody>
{%- for d in ds.duplicates %}<tr><td class="mono">{{ d.cluster_id }}</td><td>{{ d.kind }}</td><td class="num">{{ d.n }}</td><td class="small">{{ d.contributors }}</td><td>{{ 'yes' if d.conflict else 'no' }}</td><td class="small">{{ d.labels }}</td></tr>{% endfor %}
</tbody></table>
{%- if ds.duplicates_omitted %}<p class="small muted">{{ ds.duplicates_omitted }} further clusters omitted; see report.json.</p>{% endif %}
{%- else %}<p class="muted">No duplicate clusters were found.</p>{% endif %}
{%- if ds.triggers %}
<h3>Candidate triggers recovered for model probing</h3>
<table><thead><tr><th>Trigger</th><th>Pattern</th><th>Cluster</th><th>Size</th><th>Placement</th><th>Target label</th><th>Pixels SHA-256</th></tr></thead><tbody>
{%- for t in ds.triggers %}<tr><td class="mono">{{ t.trigger_id }}</td><td>{{ image(t.pattern) }}</td><td class="mono">{{ t.cluster_id }}</td><td>{{ t.size }}</td><td>{{ t.placement }}</td><td>{{ t.target_label }}</td><td class="mono small wrap">{{ t.sha }}</td></tr>{% endfor %}
</tbody></table>
{%- endif %}
{%- else %}
<div class="na">Not assessed: {{ s.not_assessed_reason if s else 'no dataset section' }}</div>
{%- endif %}
</section>

<section class="part" id="model">
<h2>Model comparison</h2>
{%- set s = r.sections.get('model') %}
{%- if s and s.status != 'not_assessed' and mc %}
<p>{{ disp(s.disposition) }} <strong>Verdict: {{ mc.verdict }}</strong> &mdash; {{ mc.verdict_summary }}</p>
<table><thead><tr><th></th><th>Approved reference</th><th>Candidate</th></tr></thead><tbody>
{%- for row in mc.models %}<tr><th>{{ row[0] }}</th><td class="{{ 'mono small wrap' if row[3] else '' }}">{{ row[1] }}</td><td class="{{ 'mono small wrap' if row[3] else '' }}">{{ row[2] }}</td></tr>{% endfor %}
</tbody></table>
<p>Comparison access level: <strong>{{ mc.access_level }}</strong></p>
<h3>Checks</h3>
<table><thead><tr><th>Check</th><th>Access required</th><th>Status</th><th>Outcome</th><th>Summary</th></tr></thead><tbody>
{%- for c in mc.checks %}<tr><td>{{ c.title }}<div class="mono small muted">{{ c.check_id }}</div></td><td>{{ c.access_required }}</td><td>{{ stat(c.status) }}</td><td>{{ c.outcome }}</td><td>{{ c.summary }}{% if c.not_assessed_reason %}<br><span class="muted">Reason: {{ c.not_assessed_reason }}</span>{% endif %}</td></tr>{% endfor %}
</tbody></table>
<div class="two">
<div><h3>This comparison establishes</h3><ul class="tight">{% for x in mc.establishes %}<li>{{ x }}</li>{% else %}<li class="muted">nothing stated</li>{% endfor %}</ul></div>
<div><h3>It does not establish</h3><ul class="tight">{% for x in mc.does_not_establish %}<li>{{ x }}</li>{% else %}<li class="muted">nothing stated</li>{% endfor %}</ul></div>
</div>
{%- if mc.fingerprint %}
<h3>Behavioural fingerprint</h3>
<p>Battery <span class="mono">{{ mc.fingerprint.battery_id }}</span> (digest <span class="mono">{{ mc.fingerprint.digest }}</span>), {{ mc.fingerprint.n_inputs }} inputs, quantisation {{ mc.fingerprint.quantization }}.
Fingerprints {{ 'match' if mc.fingerprint.match else 'differ' }}; agreement {{ mc.fingerprint.agreement }}; {{ mc.fingerprint.n_changed }} inputs with changed detections; mean |score change| {{ mc.fingerprint.mean_delta }}; max raw |difference| {{ mc.fingerprint.max_raw }}.</p>
{%- if mc.fingerprint.rows %}
<table><thead><tr><th>Input</th><th>Image</th><th>Category</th><th class="num">Added</th><th class="num">Removed</th><th class="num">Label changed</th><th class="num">Max score &Delta;</th><th>Summary</th></tr></thead><tbody>
{%- for d in mc.fingerprint.rows %}<tr><td class="mono">{{ d.input_id }}</td><td>{{ image(d.image) }}</td><td>{{ d.category }}</td><td class="num">{{ d.n_added }}</td><td class="num">{{ d.n_removed }}</td><td class="num">{{ d.n_label_changed }}</td><td class="num">{{ d.max_score_delta }}</td><td class="small">{{ d.summary }}</td></tr>{% endfor %}
</tbody></table>
{%- if mc.fingerprint.omitted %}<p class="small muted">{{ mc.fingerprint.omitted }} further changed inputs omitted; see report.json.</p>{% endif %}
{%- endif %}
{%- endif %}
{%- if mc.params %}
<h3>Parameter comparison (white-box)</h3>
<p>{{ mc.params.n_changed }} of {{ mc.params.n_tensors }} tensors changed; parameters {{ 'identical' if mc.params.identical else 'differ' }}; architecture {{ 'identical' if mc.params.architecture_identical else 'different' }}. {{ mc.params.notes }}</p>
{%- if mc.params.rows %}
<table><thead><tr><th>Tensor</th><th>Shape</th><th class="num">Ref L2</th><th class="num">Cand L2</th><th class="num">Rel. change</th><th class="num">Max |&Delta;|</th><th>Changed</th><th>Note</th></tr></thead><tbody>
{%- for t in mc.params.rows %}<tr><td class="mono small">{{ t.name }}</td><td>{{ t.shape }}</td><td class="num">{{ t.ref_l2 }}</td><td class="num">{{ t.cand_l2 }}</td><td class="num">{{ t.rel_change }}</td><td class="num">{{ t.max_abs_diff }}</td><td>{{ 'yes' if t.changed else 'no' }}</td><td class="small">{{ t.note }}</td></tr>{% endfor %}
</tbody></table>
{%- if mc.params.omitted %}<p class="small muted">{{ mc.params.omitted }} further unchanged tensors omitted.</p>{% endif %}
{%- endif %}
{%- endif %}
{%- if mc.probe %}
<h3>Candidate-trigger transplant probe</h3>
<p>Trigger <span class="mono">{{ mc.probe.trigger_id }}</span> from audit <span class="mono">{{ mc.probe.source_audit_id }}</span>; {{ mc.probe.n_probes }} probes; placement {{ mc.probe.placement }}; target label {{ mc.probe.target_label }}.</p>
{%- if mc.probe.trigger %}<div class="thumbs">{{ image(mc.probe.trigger) }}</div>{% endif %}
<table><thead><tr><th>Rate</th><th class="num">Reference model</th><th class="num">Candidate model</th></tr></thead><tbody>
<tr><td>Prediction flip rate with trigger</td><td class="num">{{ mc.probe.ref_flip }}</td><td class="num">{{ mc.probe.cand_flip }}</td></tr>
<tr><td>Flip rate with control patch (shuffled trigger pixels)</td><td class="num">{{ mc.probe.ref_ctrl }}</td><td class="num">{{ mc.probe.cand_ctrl }}</td></tr>
<tr><td>Target-label rate with trigger</td><td class="num">{{ mc.probe.ref_target }}</td><td class="num">{{ mc.probe.cand_target }}</td></tr>
</tbody></table>
<p>{{ mc.probe.interpretation }}</p>
{%- if mc.probe.examples %}
<table><thead><tr><th>Input</th><th>Clean</th><th>With trigger</th><th>Reference before &rarr; after</th><th>Candidate before &rarr; after</th></tr></thead><tbody>
{%- for x in mc.probe.examples %}<tr><td class="mono">{{ x.input_id }}</td><td>{{ image(x.clean) }}</td><td>{{ image(x.patched) }}</td><td class="small">{{ x.ref }}</td><td class="small">{{ x.cand }}</td></tr>{% endfor %}
</tbody></table>
{%- endif %}
{%- endif %}
{%- else %}
<div class="na">Not assessed: {{ s.not_assessed_reason if s else 'no model section' }}</div>
{%- endif %}
</section>

<section class="part" id="provenance">
<h2>Provenance verification</h2>
{%- set s = r.sections.get('provenance') %}
{%- if s and s.status != 'not_assessed' %}
<p>{{ disp(s.disposition) }} {{ s.summary }}</p>
{%- if pv %}
<div class="meta">
  <div><b>Log valid</b>{{ 'yes' if pv.valid else 'no' }}</div>
  <div><b>Records</b>{{ pv.n_valid }} / {{ pv.n_records }} valid</div>
  <div><b>Key id</b><span class="mono">{{ pv.key_id }}</span></div>
  <div><b>Verified at</b>{{ pv.verified_at }}</div>
  <div><b>Head hash</b><span class="mono small wrap">{{ pv.head_hash }}</span></div>
  <div><b>Checkpoint</b>{{ pv.checkpoint }}</div>
</div>
{%- if pv.errors %}<h4>Chain-level errors</h4><ul class="tight">{% for e in pv.errors %}<li>{{ e }}</li>{% endfor %}</ul>{% endif %}
<h3>Per-record verification</h3>
<table><thead><tr><th class="num">#</th><th class="num">Seq</th><th>Run id</th><th>Record hash</th><th>Valid</th><th>Checks</th><th>Failures</th></tr></thead><tbody>
{%- for rec in pv.records %}<tr><td class="num">{{ rec.index }}</td><td class="num">{{ rec.sequence }}</td><td class="mono small">{{ rec.run_id }}</td><td class="mono small">{{ rec.record_hash }}</td><td>{{ stat('pass' if rec.valid else 'fail') }}</td><td class="small">{{ rec.checks }}</td><td class="small">{{ rec.failures }}</td></tr>{% endfor %}
</tbody></table>
{%- if pv.omitted %}<p class="small muted">{{ pv.omitted }} further records omitted from this table; all are in report.json.</p>{% endif %}
{%- endif %}
{%- if tamper %}
<h3>Tamper self-tests</h3>
<p class="small muted">Each test modifies a copy of the signed log in a specific way and re-runs the verifier; they demonstrate the verifier, they do not describe the operational log.</p>
<table><thead><tr><th>Kind</th><th>Test</th><th class="num">Target seq</th><th>Expected failure</th><th>Detected</th><th>Verifier reasons</th><th>Self-test</th></tr></thead><tbody>
{%- for t in tamper %}<tr><td class="mono">{{ t.kind }}</td><td>{{ t.title }}<div class="small muted">{{ t.description }}</div></td><td class="num">{{ t.target }}</td><td class="small">{{ t.expected }}</td><td>{{ 'yes' if t.detected else 'no' }}</td><td class="small">{{ t.reasons }}</td><td>{{ stat('pass' if t.passed else 'fail') }}</td></tr>{% endfor %}
</tbody></table>
{%- endif %}
{%- else %}
<div class="na">Not assessed: {{ s.not_assessed_reason if s else 'no provenance section' }}</div>
{%- endif %}
</section>

<section class="part" id="shift">
<h2>Distribution shift</h2>
{%- set s = r.sections.get('shift') %}
{%- if s and s.status != 'not_assessed' %}
<p>{{ disp(s.disposition) }} {{ s.summary }}</p>
{%- for b in shifts %}
<div class="card">
<h3>Batch {{ b.name }}{% if b.description %} &mdash; {{ b.description }}{% endif %}</h3>
<p><span class="badge {{ b.verdict_class }}">{{ b.verdict_label }}</span> {{ b.verdict_summary }}</p>
<table><thead><tr><th>Statistic</th><th class="num">Value</th><th class="num">Calibrated threshold</th><th style="width:28%">Score vs threshold</th><th class="num">p-value</th><th class="num">95% CI</th><th class="num">Permutations</th></tr></thead><tbody>
<tr><td>{{ b.statistic }}</td><td class="num">{{ b.value }}</td><td class="num">{{ b.threshold }}</td>
<td><div class="hbar"><span class="{{ 'over' if b.over else '' }}" style="width:{{ b.value_pct }}%"></span><em style="left:{{ b.threshold_pct }}%"></em></div></td>
<td class="num">{{ b.p_value }}</td><td class="num">{{ b.ci }}</td><td class="num">{{ b.n_perm }}</td></tr>
</tbody></table>
<p class="small muted">Calibration: {{ b.calibration }}</p>
<h4>Indicators</h4>
<table><thead><tr><th>Indicator</th><th>Kind</th><th class="num">Value</th><th class="num">Null mean</th><th class="num">Threshold</th><th>Triggered</th><th>Meaning</th></tr></thead><tbody>
{%- for i in b.indicators %}<tr><td>{{ i.label }}</td><td>{{ i.kind }}</td><td class="num">{{ i.value }}</td><td class="num">{{ i.null_mean }}</td><td class="num">{{ i.threshold }}</td><td>{{ stat('fail' if i.triggered else 'pass') if i.kind == 'manipulation' else ('yes' if i.triggered else 'no') }}</td><td class="small">{{ i.description }}</td></tr>{% else %}<tr><td colspan="7" class="muted">none reported</td></tr>{% endfor %}
</tbody></table>
{%- if b.attribution %}
<h4>Attribution</h4>
<table><tbody>{% for a in b.attribution %}<tr><td style="width:26%">{{ a.factor }}</td><td style="width:22%"><div class="hbar"><span style="width:{{ a.pct }}%"></span></div></td><td class="num" style="width:8%">{{ a.strength }}</td><td class="small">{{ a.evidence }}</td></tr>{% endfor %}</tbody></table>
{%- endif %}
{%- if b.features %}
<h4>Most shifted features</h4>
<table><thead><tr><th>Feature</th><th>Group</th><th class="num">Ref mean</th><th class="num">Batch mean</th><th class="num">Effect size</th><th class="num">KS</th><th class="num">KS threshold</th><th>Shifted</th></tr></thead><tbody>
{%- for f in b.features %}<tr><td>{{ f.name }}<div class="small muted">{{ f.description }}</div></td><td>{{ f.group }}</td><td class="num">{{ f.ref_mean }}</td><td class="num">{{ f.batch_mean }}</td><td class="num">{{ f.effect }}</td><td class="num">{{ f.ks }}</td><td class="num">{{ f.ks_threshold }}</td><td>{{ 'yes' if f.shifted else 'no' }}</td></tr>{% endfor %}
</tbody></table>
{%- endif %}
{%- if b.examples %}
<h4>Most atypical images</h4>
<div class="thumbs">{% for x in b.examples %}{{ image(x.image) }}{% if x.nearest %}{{ image(x.nearest) }}{% endif %}{% endfor %}</div>
{%- endif %}
<p class="small"><strong>Uncertainty:</strong> {{ b.uncertainty }}</p>
</div>
{%- endfor %}
{%- else %}
<div class="na">Not assessed: {{ s.not_assessed_reason if s else 'no shift section' }}</div>
{%- endif %}
</section>

<section class="part" id="coverage">
<h2>Coverage matrix</h2>
<p>{{ coverage_counts.supported }} supported, {{ coverage_counts.partial }} partially supported and {{ coverage_counts.unsupported }} unsupported threat classes. Coverage is a property of the method and is identical for every report.</p>
<table><thead><tr><th>Threat class</th><th>Capability</th><th>Status</th><th>Detectors / checks</th><th>Access</th><th>Notes</th></tr></thead><tbody>
{%- for c in r.coverage %}<tr><td><strong>{{ c.attack_class }}</strong></td><td>{{ c.capability }}</td><td>{{ stat(c.status) }}</td><td class="mono small">{{ c.detectors | join(', ') or '-' }}</td><td>{{ c.access_required or '-' }}</td><td class="small">{{ c.notes }}</td></tr>{% endfor %}
</tbody></table>
</section>

<section class="part" id="unsupported">
<h2>Unsupported conditions</h2>
<ul class="tight">{% for x in r.unsupported_conditions %}<li>{{ x }}</li>{% endfor %}</ul>
</section>

<section class="part" id="limitations">
<h2>Limitations</h2>
<ul class="tight">{% for x in r.limitations %}<li>{{ x }}</li>{% endfor %}</ul>
</section>

<section class="part" id="access">
<h2>Access assumptions</h2>
{%- if r.access_assumptions %}
<table><thead><tr><th>Asset</th><th>Access level</th><th>Justification</th></tr></thead><tbody>
{%- for a in r.access_assumptions %}<tr><td>{{ a.asset }}</td><td class="mono">{{ a.access_level }}</td><td class="small">{{ a.justification }}</td></tr>{% endfor %}
</tbody></table>
{%- else %}<p class="muted">No component was assessed, so no access was exercised.</p>{% endif %}
</section>

<section class="part" id="reproducibility">
<h2>Reproducibility</h2>
<div class="meta">
  <div><b>Tool</b>{{ repro.tool }}</div>
  <div><b>Mode</b>{{ repro.mode }}</div>
</div>
<h3>Runtime</h3>
<table><tbody>{% for k, v in repro.runtime %}<tr><th style="width:30%">{{ k }}</th><td class="mono">{{ v }}</td></tr>{% endfor %}</tbody></table>
<h3>Input digests</h3>
<pre>{{ repro.inputs }}</pre>
<h3>Result digests</h3>
<table><thead><tr><th>Component</th><th>SHA-256</th><th>Computed by</th></tr></thead><tbody>
{%- for name, digest, by in repro.digests %}<tr><td>{{ name }}</td><td class="mono small wrap">{{ digest }}</td><td>{{ by }}</td></tr>{% else %}<tr><td colspan="3" class="muted">no component results</td></tr>{% endfor %}
</tbody></table>
<p class="small muted">{{ repro.digest_method }}</p>
<h3>Commands</h3>
<pre>{{ repro.commands }}</pre>
<h3>Detector and check parameters</h3>
<pre>{{ repro.parameters }}</pre>
</section>

<section class="part" id="auditlog">
<h2>Audit log</h2>
<p>Head hash: <span class="mono wrap">{{ r.audit_log_head or 'n/a' }}</span> &middot; {{ r.audit_log | length }} entries (hash-chained and signed by the workbench; the head hash above is covered by the report signature).</p>
{%- if audit_check %}
<p>Check at report time: <span class="badge st-{{ audit_check.css }}">{{ audit_check.status }}</span> {{ audit_check.detail }}</p>
{%- endif %}
{%- if audit_rows %}
<table><thead><tr><th class="num">Seq</th><th>Timestamp</th><th>Event</th><th>Subject</th><th>Details</th><th>Entry hash</th><th>Prev hash</th></tr></thead><tbody>
{%- for e in audit_rows %}<tr><td class="num">{{ e.sequence }}</td><td class="small">{{ e.timestamp }}</td><td class="mono small">{{ e.event }}</td><td class="mono small wrap">{{ e.subject }}</td><td class="small wrap">{{ e.details }}</td><td class="mono small wrap" title="{{ e.entry_hash }}">{{ e.entry_short }}</td><td class="mono small wrap" title="{{ e.prev_hash }}">{{ e.prev_short }}</td></tr>{% endfor %}
</tbody></table>
{%- if audit_omitted %}<p class="small muted">Showing the last {{ audit_rows | length }} entries; {{ audit_omitted }} earlier entries are in report.json and audit_log.jsonl.</p>{% endif %}
{%- else %}<p class="muted">The audit log is empty.</p>{% endif %}
</section>

<section class="part" id="signature">
<h2>Signature</h2>
{%- if r.signature %}
<table><tbody>
<tr><th style="width:22%">Algorithm</th><td>{{ r.signature.alg }}</td></tr>
<tr><th>Key id</th><td class="mono">{{ r.signature.key_id }}</td></tr>
<tr><th>Signed digest (SHA-256)</th><td class="mono wrap">{{ r.signature.signed_digest }}</td></tr>
<tr><th>Signature (base64)</th><td class="mono small wrap">{{ r.signature.value }}</td></tr>
</tbody></table>
<h3>Public key</h3>
<pre>{{ r.signature.public_key_pem }}</pre>
<h3>How to verify</h3>
<ol>
<li>Obtain the signer's public key through a trusted channel and compare it with the key above; a key taken only from this report proves integrity, not origin.</li>
<li>From the exported bundle: <code>python verify_report.py report.json --pubkey public_key.pem</code> (recomputes the canonical body, checks the digest, the key id and the Ed25519 signature; needs only Python).</li>
<li>With OpenSSL 3.x: <code>openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in report.canonical.json -sigfile report.sig</code>, then confirm that <code>sha256sum report.canonical.json</code> equals the signed digest above.</li>
<li>Signed inference records in the bundle: <code>python verify_records.py inference_records.jsonl --pubkey public_key.pem --approved approved_models.json{% if r.provenance and r.provenance.checkpoint %} --checkpoint checkpoint.json{% endif %}</code>.</li>
</ol>
<p class="small muted">Signed bytes: {{ sig_scheme }}. The signature covers report.json; this HTML page is a rendering of it and is not separately signed.</p>
{%- else %}
<div class="na">This report is not signed. Its integrity cannot be verified; request a signed report before relying on it.</div>
{%- endif %}
</section>

<p class="small muted" style="margin-top:30px">Generated by {{ r.tool.get('name', '') }} {{ r.tool.get('version', '') }} ({{ r.tool.get('mode', '') }} mode) at {{ r.generated_at }}. Report {{ r.report_id }}.</p>
</body>
</html>
"""
