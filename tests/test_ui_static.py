"""Static checks for the web UI (web/): module graph, local-only assets, page contract, escaping discipline.

These run without a browser or the API: they parse the ES modules / HTML / CSS as text.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
JS = WEB / "js"
PAGES = ["overview", "dataset", "contributors", "model", "inference", "shift", "report"]

pytestmark = pytest.mark.skipif(not (WEB / "index.html").is_file(), reason="web/ not built yet")


def _js_files() -> list[Path]:
    return sorted(JS.rglob("*.js"))


def _web_text_files() -> list[Path]:
    return sorted(p for p in WEB.rglob("*") if p.suffix.lower() in {".html", ".js", ".mjs", ".css"})


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    """Remove // and /* */ comments (string-literal aware enough for our own sources)."""
    out, i, n = [], 0, len(src)
    quote = None
    while i < n:
        c = src[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "\"'`":
            quote = c
            out.append(c)
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


IMPORT_RX = re.compile(
    r"""(?:^|[;\s])(?:import|export)\s+(?:(?P<clause>[\w$*\s{},]+?)\s+from\s+)?["'](?P<spec>[^"']+)["']""",
    re.M,
)
DYNAMIC_IMPORT_RX = re.compile(r"""\bimport\(\s*["'](?P<spec>[^"']+)["']\s*\)""")


def _imports(p: Path) -> list[tuple[str, str]]:
    src = _strip_comments(_read(p))
    found = [(m.group("clause") or "", m.group("spec")) for m in IMPORT_RX.finditer(src)]
    found += [("", m.group("spec")) for m in DYNAMIC_IMPORT_RX.finditer(src)]
    return found


def _exports(p: Path) -> set[str]:
    src = _strip_comments(_read(p))
    names = set(re.findall(r"export\s+(?:async\s+)?(?:function\*?|const|let|var|class)\s+([A-Za-z_$][\w$]*)", src))
    for block in re.findall(r"export\s*\{([^}]*)\}", src):
        for part in block.split(","):
            part = part.strip()
            if part:
                names.add(re.split(r"\s+as\s+", part)[-1].strip())
    return names


# ------------------------------------------------------------------------------------------ module graph


def test_js_tree_is_present():
    assert (JS / "app.js").is_file()
    for name in ("api.js", "router.js", "state.js", "util.js", "format.js"):
        assert (JS / name).is_file(), name
    assert (JS / "components").is_dir() and (JS / "pages").is_dir()


def test_every_relative_import_resolves_to_an_existing_file():
    problems = []
    for f in _js_files():
        for _clause, spec in _imports(f):
            if not spec.startswith(("./", "../")):
                problems.append(f"{f.relative_to(ROOT)}: non-relative import {spec!r}")
                continue
            if not spec.endswith(".js"):
                problems.append(f"{f.relative_to(ROOT)}: import without .js extension {spec!r}")
            target = (f.parent / spec).resolve()
            if not target.is_file():
                problems.append(f"{f.relative_to(ROOT)}: {spec!r} does not exist")
            elif WEB.resolve() not in target.parents:
                problems.append(f"{f.relative_to(ROOT)}: {spec!r} escapes web/")
    assert not problems, "\n".join(problems)


def test_named_imports_are_exported_by_their_modules():
    problems = []
    for f in _js_files():
        for clause, spec in _imports(f):
            m = re.search(r"\{([^}]*)\}", clause or "")
            if not m or not spec.startswith("."):
                continue
            target = (f.parent / spec).resolve()
            if not target.is_file():
                continue
            exported = _exports(target)
            for part in m.group(1).split(","):
                name = re.split(r"\s+as\s+", part.strip())[0].strip()
                if name and name not in exported:
                    problems.append(f"{f.relative_to(ROOT)}: {name!r} is not exported by {spec}")
    assert not problems, "\n".join(problems)


def test_each_page_module_exports_render_and_is_routed():
    router = _read(JS / "router.js")
    app = _read(JS / "app.js")
    for page in PAGES:
        p = JS / "pages" / f"{page}.js"
        assert p.is_file(), f"missing page module {p}"
        assert re.search(r"export\s+(async\s+)?function\s+render\s*\(", _read(p)), f"{page}.js must export render(ctx)"
        assert re.search(rf"""id:\s*["']{page}["']""", router), f"router.js does not list {page}"
        assert re.search(rf"""import\s+\*\s+as\s+{page}\s+from\s+["']\./pages/{page}\.js["']""", app), f"app.js does not import {page}"


# ------------------------------------------------------------------------------------------ assets


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs: list[tuple[str, str, str]] = []
        self.scripts: list[dict] = []
        self.links: list[dict] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for key in ("src", "href"):
            if a.get(key) is not None:
                self.refs.append((tag, key, a[key]))
        if tag == "script":
            self.scripts.append(a)
        if tag == "link":
            self.links.append(a)


def test_index_html_references_only_local_assets():
    parser = _Refs()
    parser.feed(_read(WEB / "index.html"))
    problems = []
    for tag, key, value in parser.refs:
        v = value.strip()
        if v.startswith("#") or v.startswith("data:"):
            continue
        if re.match(r"^[a-z][a-z0-9+.-]*:", v, re.I) or v.startswith("//"):
            problems.append(f"<{tag} {key}={value!r}> is not a local asset")
            continue
        target = (WEB / v.split("?")[0].split("#")[0]).resolve()
        if not target.is_file():
            problems.append(f"<{tag} {key}={value!r}> does not exist under web/")
    assert not problems, "\n".join(problems)
    assert any(s.get("type") == "module" and s.get("src") == "js/app.js" for s in parser.scripts), "js/app.js must load as a module"
    assert any(link.get("rel") == "stylesheet" and link.get("href") == "css/app.css" for link in parser.links)


def test_no_http_or_https_resource_references_anywhere_in_web():
    offenders = []
    for f in _web_text_files():
        text = _read(f)
        for m in re.finditer(r"https?://", text, re.I):
            line = text.count("\n", 0, m.start()) + 1
            offenders.append(f"{f.relative_to(ROOT)}:{line}")
    assert not offenders, f"external URLs in the UI (breaks air-gapped use): {offenders}"


def test_css_has_no_external_imports_or_fonts():
    css = _read(WEB / "css" / "app.css")
    assert "@import" not in css
    assert "@font-face" not in css, "system font stacks only"
    for m in re.finditer(r"url\(\s*['\"]?([^'\")]+)", css):
        assert m.group(1).startswith("data:"), f"css url() must be inline: {m.group(1)}"


def test_no_data_files_or_mock_results_are_shipped():
    data_files = [p for p in WEB.rglob("*") if p.suffix.lower() in {".json", ".jsonl", ".csv", ".npz", ".pkl"}]
    assert not data_files, f"web/ must not ship data files: {data_files}"
    offenders = []
    for f in _js_files():
        src = _strip_comments(_read(f))
        if re.search(r"\b(mock|fake|dummy|lorem)\w*", src, re.I):
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"mock/placeholder data in UI code: {offenders}"


# ------------------------------------------------------------------------------------------ escaping discipline


def test_innerhtml_is_only_written_by_the_escape_helper():
    offenders = []
    for f in _js_files():
        src = _strip_comments(_read(f))
        for m in re.finditer(r"\.innerHTML\s*(\+?=)\s*([^;\n]*)", src):
            is_helper = f.name == "util.js" and m.group(1) == "=" and m.group(2).strip() == "safe.value"
            if not is_helper:
                offenders.append(f"{f.relative_to(ROOT)}: innerHTML{m.group(1)} {m.group(2).strip()}")
        for rx in (r"\.outerHTML\s*=", r"insertAdjacentHTML\s*\(", r"document\.write\s*\(", r"\beval\s*\(", r"new\s+Function\s*\("):
            if re.search(rx, src):
                offenders.append(f"{f.relative_to(ROOT)}: {rx}")
    assert not offenders, "\n".join(offenders)
    util = _strip_comments(_read(JS / "util.js"))
    assert re.search(r"if\s*\(\s*!\(\s*safe\s+instanceof\s+SafeHtml\s*\)\s*\)\s*throw", util), (
        "setHTML must refuse anything that is not html`` output"
    )


def test_escape_helper_escapes_markup_characters():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    script = (
        "import('./js/util.js').then(({html, escapeHtml}) => {"
        " const evil = '<img src=x onerror=alert(1)>\"\\'`&';"
        " const out = html`<p title=\"${evil}\">${evil}${html`<b>${evil}</b>`}</p>`.value;"
        " if (/<img/.test(out) || out.includes('\"<') || !out.includes('&lt;img')) { console.error(out); process.exit(1); }"
        " if (escapeHtml(null) !== '' || escapeHtml(0) !== '0') process.exit(2);"
        " console.log('ok'); });"
    )
    res = subprocess.run([node, "--input-type=module", "-e", script], cwd=WEB, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "ok" in res.stdout, res.stdout + res.stderr


def test_no_blocking_browser_dialogs():
    offenders = []
    for f in _js_files():
        src = _strip_comments(_read(f))
        if re.search(r"(?<![\w$.])(?:window\.)?(alert|confirm|prompt)\s*\(", src):
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"use the in-page Modal / Toast instead of window dialogs: {offenders}"


def test_network_and_storage_access_are_centralised():
    for f in _js_files():
        src = _strip_comments(_read(f))
        if f.name != "api.js":
            assert not re.search(r"\bfetch\s*\(", src), f"{f.relative_to(ROOT)} calls fetch(); use js/api.js"
            assert "XMLHttpRequest" not in src
        if f.name != "util.js":
            assert not re.search(r"\b(localStorage|sessionStorage)\b", src), (
                f"{f.relative_to(ROOT)} touches browser storage directly; use the try/catch wrappers in util.js"
            )


# ------------------------------------------------------------------------------------------ theme / a11y basics


def test_theme_tokens_and_reduced_motion():
    css = _read(WEB / "css" / "app.css")
    root = re.search(r":root\s*\{([^}]*)\}", css)
    light = re.search(r':root\[data-theme="light"\]\s*\{([^}]*)\}', css)
    assert root and light
    for token in ("--bg", "--surface", "--surface-2", "--border", "--text", "--muted", "--accent", "--accept", "--review", "--quarantine", "--info", "--critical"):
        assert re.search(rf"{token}\s*:", root.group(1)), f"{token} missing on :root"
        assert re.search(rf"{token}\s*:", light.group(1)), f"{token} missing on the light theme"
    assert "prefers-reduced-motion" in css
    assert ":focus-visible" in css
    assert "image-rendering: pixelated" in css


def test_index_html_basics():
    html = _read(WEB / "index.html")
    assert '<html lang="en"' in html
    assert 'name="viewport"' in html
    assert "<title>CVIA Workbench</title>" in html
    assert 'data-theme="dark"' in html


def test_all_js_files_pass_node_syntax_check():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    failures = []
    for f in _js_files():
        res = subprocess.run([node, "--check", str(f)], capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            failures.append(f"{f.relative_to(ROOT)}: {res.stderr.strip()}")
    assert not failures, "\n".join(failures)
