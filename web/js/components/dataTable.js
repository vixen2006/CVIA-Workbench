// DataTable: sortable (click / Enter on a header), filterable (text search), sticky header, optional clickable
// rows (click or Enter). Cells render via column.render(row) -> SafeHtml|string (escaped by html``).

import { html, setHTML, on, debounce, $ } from "../util.js";

/**
 * @param {HTMLElement} container
 * @param {object} o
 * @param {Array<{key:string,label:string,value?:(r:any)=>any,render?:(r:any)=>any,num?:boolean,center?:boolean,sortable?:boolean,title?:string,width?:string,search?:(r:any)=>string}>} o.columns
 * @param {any[]} o.rows
 */
export function mountTable(
  container,
  {
    columns,
    rows = [],
    filter = false,
    filterPlaceholder = "Filter rows…",
    onRowClick = null,
    rowLabel = null,
    initialSort = null,
    emptyText = "No rows.",
    maxHeight = null,
    compact = false,
    rowClass = null,
    tools = "",
    caption = "",
  } = {},
) {
  let data = Array.isArray(rows) ? rows.slice() : [];
  let sort = initialSort ? { ...initialSort } : null; // {key, dir: "asc"|"desc"}
  let query = "";

  const valueOf = (col, row) => {
    try {
      return col.value ? col.value(row) : row?.[col.key];
    } catch (_) {
      return undefined;
    }
  };
  const searchText = (row) =>
    columns
      .map((c) => {
        const v = c.search ? c.search(row) : valueOf(c, row);
        return v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
      })
      .join(" ")
      .toLowerCase();

  setHTML(
    container,
    html`${filter || tools
        ? html`<div class="table-tools">
            <div class="row gap-8">
              ${filter ? html`<input class="input" type="search" data-dt-filter placeholder="${filterPlaceholder}" aria-label="${filterPlaceholder}" style="min-width:260px"/>` : ""}
              ${tools}
            </div>
            <span class="table-count" data-dt-count aria-live="polite"></span>
          </div>`
        : ""}
      <div class="table-wrap" ${maxHeight ? html`style="max-height:${maxHeight}px"` : ""}>
        <table class="tbl ${compact ? "compact" : ""}">
          ${caption ? html`<caption class="sr-only">${caption}</caption>` : ""}
          <thead><tr data-dt-head></tr></thead>
          <tbody data-dt-body></tbody>
        </table>
      </div>`,
  );
  const head = $("[data-dt-head]", container);
  const body = $("[data-dt-body]", container);
  const count = $("[data-dt-count]", container);

  function renderHead() {
    setHTML(
      head,
      html`${columns.map((c) => {
        const sortable = c.sortable !== false;
        const ariaSort = sort && sort.key === c.key ? (sort.dir === "asc" ? "ascending" : "descending") : "none";
        const ind = sort && sort.key === c.key ? (sort.dir === "asc" ? "▲" : "▼") : "↕";
        const cls = [c.num ? "num" : "", c.center ? "center" : ""].filter(Boolean).join(" ");
        return html`<th scope="col" class="${cls}" aria-sort="${ariaSort}" title="${c.title || ""}" ${c.width ? html`style="width:${c.width}"` : ""}>
          ${sortable ? html`<button type="button" class="sort" data-dt-sort="${c.key}">${c.label}<span class="sort-ind" aria-hidden="true">${ind}</span></button>` : c.label}
        </th>`;
      })}`,
    );
  }

  function currentRows() {
    let out = data;
    if (query) out = out.filter((r) => searchText(r).includes(query));
    if (sort) {
      const col = columns.find((c) => c.key === sort.key);
      if (col) {
        const dir = sort.dir === "asc" ? 1 : -1;
        out = out
          .map((r, i) => ({ r, i, v: valueOf(col, r) }))
          .sort((a, b) => {
            const av = a.v;
            const bv = b.v;
            if (av === bv) return a.i - b.i;
            if (av === null || av === undefined) return 1;
            if (bv === null || bv === undefined) return -1;
            if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
            if (typeof av === "boolean" && typeof bv === "boolean") return (Number(av) - Number(bv)) * dir;
            return String(av).localeCompare(String(bv), undefined, { numeric: true }) * dir;
          })
          .map((x) => x.r);
      }
    }
    return out;
  }

  let visible = [];
  function renderBody() {
    visible = currentRows();
    if (count) count.textContent = query ? `${visible.length} of ${data.length} rows` : `${data.length} rows`;
    if (!visible.length) {
      setHTML(body, html`<tr><td colspan="${columns.length}" class="muted">${query ? "No rows match the filter." : emptyText}</td></tr>`);
      return;
    }
    setHTML(
      body,
      html`${visible.map((r, i) => {
        const cls = [onRowClick ? "clickable" : "", rowClass ? rowClass(r) || "" : ""].filter(Boolean).join(" ");
        return html`<tr class="${cls}" data-dt-row="${i}" ${onRowClick ? html`tabindex="0" aria-label="${rowLabel ? rowLabel(r) : "Open row details"}"` : ""}>
          ${columns.map((c) => {
            const cellCls = [c.num ? "num" : "", c.center ? "center" : "", c.cls || ""].filter(Boolean).join(" ");
            let content;
            try {
              content = c.render ? c.render(r) : valueOf(c, r);
            } catch (_) {
              content = "—";
            }
            return html`<td class="${cellCls}">${content === null || content === undefined || content === "" ? "—" : content}</td>`;
          })}
        </tr>`;
      })}`,
    );
  }

  on(head, "click", "[data-dt-sort]", (_ev, btn) => {
    const key = btn.getAttribute("data-dt-sort");
    if (sort && sort.key === key) sort = { key, dir: sort.dir === "asc" ? "desc" : "asc" };
    else sort = { key, dir: columns.find((c) => c.key === key)?.num ? "desc" : "asc" };
    renderHead();
    renderBody();
    const again = head.querySelector(`[data-dt-sort="${CSS.escape(key)}"]`);
    if (again) again.focus();
  });
  const fi = $("[data-dt-filter]", container);
  if (fi) {
    fi.addEventListener(
      "input",
      debounce(() => {
        query = fi.value.trim().toLowerCase();
        renderBody();
      }, 120),
    );
  }
  if (onRowClick) {
    on(body, "click", "tr[data-dt-row]", (ev, tr) => {
      if (ev.target instanceof Element && ev.target.closest("a, button, input, select, [data-copy]")) return;
      const r = visible[Number(tr.getAttribute("data-dt-row"))];
      if (r !== undefined) onRowClick(r, tr);
    });
    on(body, "keydown", "tr[data-dt-row]", (ev, tr) => {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      if (ev.target !== tr) return;
      ev.preventDefault();
      const r = visible[Number(tr.getAttribute("data-dt-row"))];
      if (r !== undefined) onRowClick(r, tr);
    });
  }

  renderHead();
  renderBody();

  return {
    update(newRows) {
      data = Array.isArray(newRows) ? newRows.slice() : [];
      renderBody();
    },
    rows: () => visible.slice(),
    rowElement(predicate) {
      const i = visible.findIndex(predicate);
      return i >= 0 ? body.querySelector(`tr[data-dt-row="${i}"]`) : null;
    },
  };
}

/** Static (non-interactive) table markup for small tables. */
export function simpleTable(columns, rows, { compact = true, empty = "No rows." } = {}) {
  return html`<div class="table-wrap"><table class="tbl ${compact ? "compact" : ""}">
    <thead><tr>${columns.map((c) => html`<th class="${c.num ? "num" : ""}" title="${c.title || ""}">${c.label}</th>`)}</tr></thead>
    <tbody>${rows.length
      ? rows.map((r) => html`<tr>${columns.map((c) => html`<td class="${c.num ? "num" : ""} ${c.cls || ""}">${c.render ? c.render(r) : r?.[c.key] ?? "—"}</td>`)}</tr>`)
      : html`<tr><td colspan="${columns.length}" class="muted">${empty}</td></tr>`}</tbody>
  </table></div>`;
}
