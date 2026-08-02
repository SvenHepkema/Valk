// SQL-editable table view, one tab per base table.
//
// - Per-tab SQL persisted in state.sqlQueries.
// - On Run: execute against DuckDB, render result table, and set the selection
//   to the result's `id` values when present. Running a query is just another
//   way to populate the single shared selection (alongside timeline clicks and
//   operator clicks).
// - Clicking a row toggles selection for the row's id (additive on shift).
// - Alt-click on a column header toggles annotation for that column (its values
//   are drawn inside the matching timeline blocks). Works for computed/derived
//   columns too, by carrying a per-id value map in the annotation state.
// - Inline error shown below the editor; table area keeps previous result.
// - When a selection arrives whose type differs from the active tab (e.g. a
//   timeline kernel click while the memcpys tab is open), follow it to that
//   tab and scroll the selected row into view.
// - Same-name kernels get a faint "group" highlight, mirroring the prototype.
//
// PERFORMANCE MODEL (256 rows x ~200 columns = ~50k cells):
//   A *full render* (renderResult) rebuilds all cells. It only runs when the
//   underlying data or layout changes: Run, sort, tab switch, partition switch,
//   column reload. It is intentionally cheap per cell — body built as one
//   innerHTML string, a single delegated click listener on <tbody>, no per-cell
//   metadata lookups, and a string-based number formatter (formatNumberFull)
//   that avoids constructing an Intl.NumberFormat (or calling toLocaleString,
//   which constructs one internally) per cell.
//   A *selection change* does NOT rebuild the table. The full render records a
//   Map<id -> <tr>>; selection changes then only toggle row classes
//   (applySelectionClasses), and annotation changes only touch the header cells
//   (applyAnnotationClasses). Both are O(rows)/O(cols) class flips, not a
//   ~50k-cell rebuild.
//   State-driven updates are coalesced onto a single requestAnimationFrame so
//   multiple setState calls in one tick produce one visual update and the
//   click handler returns immediately.

import * as duckdb from "../duckdb.js";
import {
  getState,
  subscribe,
  toggleSelection,
  setSelection,
  setAnnotation,
  clearAnnotation,
  setState,
  getSql,
  defaultSql,
  setSql,
  selectionKey,
} from "../state.js";
import { mountSqlEditor } from "../components/sql-editor.js";
import { attachTooltip } from "../components/tooltip.js";
import { lookup, formatValue, formatNumberFull } from "../columns.js";

const TAB_TYPES = ["kernels", "memcpys", "memsets", "overheads", "operators"];

let _container = null;
let _columns = null;
let _editor = null;
let _resultEl = null;
let _tabBarEl = null;
let _activeTab = "kernels";
let _lastResult = null; // { rows, schema }
let _sortKey = null;
let _sortAsc = true;
let _unsubscribe = null;

// Built by renderResult so that selection/annotation changes can patch the
// existing DOM instead of rebuilding ~50k cells.
let _displayRows = []; // rows in current DOM order (post-sort)
let _rowEls = new Map(); // id (Number) -> <tr>
let _headerEls = new Map(); // column name -> <th>

// Cell values are formatted via the shared formatNumberFull() (columns.js):
// full numbers, comma-grouped, never scientific notation. It's allocation-light
// (string ops, no per-cell Intl construction), which keeps the ~50k-cell full
// render cheap.

export async function mount(container, { columns }) {
  _container = container;
  _columns = columns;
  container.innerHTML = "";
  container.className = "table-view";

  _activeTab = getState().activeTableTab || "kernels";

  // Tab bar
  _tabBarEl = document.createElement("div");
  _tabBarEl.className = "table-tabs";
  for (const t of TAB_TYPES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "table-tab";
    btn.textContent = t;
    btn.dataset.tab = t;
    // A tab click is navigational — show that table without overwriting the
    // selection. Only an explicit Run sets the selection from a result.
    btn.addEventListener("click", () => switchTab(t, { applySelection: false }));
    _tabBarEl.appendChild(btn);
  }
  container.appendChild(_tabBarEl);

  // Editor
  const editorWrap = document.createElement("div");
  editorWrap.className = "table-editor-wrap";
  container.appendChild(editorWrap);

	_editor = mountSqlEditor(editorWrap, {
		initialSql: getSql(_activeTab),
		defaultSql: defaultSql(_activeTab),
		onRun: async (sql) => {
			setSql(_activeTab, sql);
			await runActiveQuery();
		},
	});

  // Result table area
  _resultEl = document.createElement("div");
  _resultEl.className = "table-result";
  container.appendChild(_resultEl);

  updateTabHighlight();

  _unsubscribe = subscribe(onStateChange);

  // Run initial query for the active tab. Display only — loading the page
  // shouldn't pre-select the entire table; selection starts empty ("all").
  await runActiveQuery({ applySelection: false });
}

export function setColumns(columns) {
  _columns = columns;
  // Re-render headers so tooltips & annotation indicators refresh.
  if (_lastResult) renderResult();
}

async function switchTab(tab, { applySelection = false } = {}) {
  if (tab === _activeTab) return;
  _activeTab = tab;
  setState({ activeTableTab: tab });
  updateTabHighlight();
  _editor.setSql(getSql(_activeTab));
	_editor.setDefaultSql(defaultSql(_activeTab));
  _editor.setError(null);
  _sortKey = null;
  _sortAsc = true;
  await runActiveQuery({ applySelection });
}

function updateTabHighlight() {
  for (const btn of _tabBarEl.querySelectorAll(".table-tab")) {
    btn.classList.toggle("active", btn.dataset.tab === _activeTab);
  }
}

async function runActiveQuery({ applySelection = true, crossTabAnnotation = false } = {}) {
  const sql = _editor.getSql();
  try {
    const result = await duckdb.query(sql);
    _lastResult = result;
    _editor.setError(null);
    // applySelection is false when this run was triggered by following an
    // existing selection to its tab — in that case the query is only to fetch
    // rows to display/scroll to, and must NOT overwrite the selection that
    // caused the switch (doing so would select the whole table).
    if (applySelection) applySelectionFromResult(result);
    renderResult();
    // Keep any active annotation's drawn values in sync with the fresh result.
    await rebuildAnnotationValues({ crossTab: crossTabAnnotation });
  } catch (err) {
    _editor.setError(err?.message || String(err));
    // Per the plan: keep showing the previous result on error. Leave the
    // existing selection untouched — a typo in an edited query shouldn't wipe
    // out what the user had selected.
  }
}

function applySelectionFromResult(result) {
  const hasId = result.schema.some((c) => c.name === "id");
  if (!hasId) {
    // No id column → nothing to select. Leave selection as-is; the inline hint
    // in renderResult tells the user to add `id` to SELECT.
    return;
  }
  const ids = result.rows
    .map((r) => Number(r.id))
    .filter((n) => Number.isFinite(n));
  // Running a query replaces the selection with the result set, of this tab's
  // type — same "replace" semantics as a fresh timeline/operator click.
  setSelection(ids.map((id) => ({ type: _activeTab, id })));
}

// --- Full render (data/layout changed) ------------------------------------
//
// Rebuilds every cell. Only call this when rows/schema/sort actually change
// (Run, sort, tab/partition switch, column reload) — NOT on selection changes,
// which are handled by the light applySelectionClasses() patch below.
function renderResult() {
  _resultEl.innerHTML = "";
  _rowEls = new Map();
  _headerEls = new Map();
  _displayRows = [];
  if (!_lastResult) return;

  const { rows, schema } = _lastResult;
  if (!rows.length) {
    const empty = document.createElement("div");
    empty.className = "table-empty";
    empty.textContent = "No rows.";
    _resultEl.appendChild(empty);
    return;
  }

  const hasId = schema.some((c) => c.name === "id");
  if (!hasId) {
    const hint = document.createElement("div");
    hint.className = "table-hint";
    hint.textContent = "Add `id` to SELECT to select rows on the timeline.";
    _resultEl.appendChild(hint);
  }

  // Apply current sort if any
  let displayRows = rows;
  if (_sortKey) {
    displayRows = [...rows].sort((a, b) => {
      const av = a[_sortKey];
      const bv = b[_sortKey];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === "string" && typeof bv === "string") {
        return _sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return _sortAsc ? (av > bv ? 1 : -1) : av < bv ? 1 : -1;
    });
  }
  _displayRows = displayRows;

  const table = document.createElement("table");
  table.className = "data-table";

  // --- Header (createElement: only ~#cols nodes, and each needs a tooltip
  // closure + sort/annotation listeners). Recorded in _headerEls so annotation
  // changes can patch without a full rebuild.
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const ann = getState().annotation;
  for (const col of schema) {
    const th = document.createElement("th");
    const label = document.createElement("span");
    label.className = "table-header-label";
    label.textContent = col.name;
    th.appendChild(label);

    if (_sortKey === col.name) {
      const arrow = document.createElement("span");
      arrow.className = "table-sort-arrow";
      arrow.textContent = _sortAsc ? " ▲" : " ▼";
      th.appendChild(arrow);
    }

    // Annotation indicator
    const isAnnotated =
      ann.type === _activeTab && ann.column === col.name;
    if (isAnnotated) {
      th.classList.add("annotated");
      const dot = document.createElement("span");
      dot.className = "table-annotation-dot";
      dot.title = "Annotating timeline with this column. Alt-click to toggle off.";
      th.appendChild(dot);
    }

    // Tooltip from columns.json
    attachTooltip(th, () => lookup(_columns, _activeTab, col.name));

    // Click on header: sort. Alt-click: toggle annotation (draw this column's
    // values inside the matching timeline blocks). Alt-click is the single
    // annotation gesture — no shift-click, no right-click — so it can be
    // described as "click or alt-click, never right-click".
    th.addEventListener("click", (e) => {
      if (e.altKey) {
        toggleAnnotation(col.name);
      } else {
        if (_sortKey === col.name) _sortAsc = !_sortAsc;
        else {
          _sortKey = col.name;
          _sortAsc = true;
        }
        renderResult();
      }
    });

    _headerEls.set(col.name, th);
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  // --- Body (one innerHTML string for the whole tbody). Building ~50k cells
  // via createElement/appendChild is the slow path; a single parse is far
  // cheaper. Cell text is HTML-escaped. Selection classes are applied
  // afterwards by applySelectionClasses() so the class logic lives in one place.
  const names = schema.map((c) => c.name);
  const tbody = document.createElement("tbody");
  const parts = [];
  for (let i = 0; i < displayRows.length; i++) {
    const r = displayRows[i];
    const rid = r.id != null ? Number(r.id) : null;
    if (rid != null) {
      parts.push(`<tr class="clickable" data-id="${rid}">`);
    } else {
      parts.push("<tr>");
    }
    for (let c = 0; c < names.length; c++) {
      parts.push("<td>", escapeHtml(formatCellValue(r[names[c]])), "</td>");
    }
    parts.push("</tr>");
  }
  tbody.innerHTML = parts.join("");

  // Index rows by id for fast selection patching and scroll-to.
  for (const tr of tbody.children) {
    const idAttr = tr.getAttribute("data-id");
    if (idAttr != null) _rowEls.set(Number(idAttr), tr);
  }

  // Single delegated click listener (vs one per row).
  tbody.addEventListener("click", (e) => {
    const tr = e.target.closest("tr");
    if (!tr) return;
    const idAttr = tr.getAttribute("data-id");
    if (idAttr == null) return;
    toggleSelection(_activeTab, Number(idAttr), e.shiftKey);
    // Selecting an item drops any active metric annotation entirely — same rule
    // as a timeline block click. (A query Run sets the selection via
    // applySelectionFromResult, not this handler, so it's unaffected.)
    clearAnnotation();
  });

  table.appendChild(tbody);
  _resultEl.appendChild(table);

  // Paint initial selection state.
  applySelectionClasses();
}

// --- Light patches (selection / annotation changed; data unchanged) --------

// Toggle .selected / .selected-group on existing rows. O(rows). Recomputes the
// same-name "group" set on the kernels tab exactly as the full render did.
//
// NOTE: .selected-group currently has no CSS rule (style.css), so the group
// tier is a visual no-op in the table — kept for parity with the prior
// behavior and with the timeline. Add a `.data-table tbody tr.selected-group`
// rule to surface it.
function applySelectionClasses() {
  if (!_lastResult || _rowEls.size === 0) return;
  const sel = getState().selection;

  let selectedNames = null;
  if (_activeTab === "kernels") {
    selectedNames = new Set();
    for (const r of _displayRows) {
      const rid = r.id != null ? Number(r.id) : null;
      if (
        rid != null &&
        sel.has(selectionKey("kernels", rid)) &&
        r.short_name != null
      ) {
        selectedNames.add(r.short_name);
      }
    }
  }

  for (const r of _displayRows) {
    const rid = r.id != null ? Number(r.id) : null;
    if (rid == null) continue;
    const tr = _rowEls.get(rid);
    if (!tr) continue;
    const isSelected = sel.has(selectionKey(_activeTab, rid));
    tr.classList.toggle("selected", isSelected);
    tr.classList.toggle(
      "selected-group",
      !isSelected &&
        !!selectedNames &&
        r.short_name != null &&
        selectedNames.has(r.short_name),
    );
  }
}

// Toggle .annotated + the dot on header cells. O(cols). Avoids a body rebuild
// when only the annotation changed (e.g. a header shift-click / right-click).
function applyAnnotationClasses() {
  if (_headerEls.size === 0) return;
  const ann = getState().annotation;
  for (const [name, th] of _headerEls) {
    const on = ann.type === _activeTab && ann.column === name;
    th.classList.toggle("annotated", on);
    let dot = th.querySelector(".table-annotation-dot");
    if (on && !dot) {
      dot = document.createElement("span");
      dot.className = "table-annotation-dot";
      dot.title = "Annotating timeline with this column. Alt-click to toggle off.";
      th.appendChild(dot);
    } else if (!on && dot) {
      dot.remove();
    }
  }
}

function scrollToSelected() {
  if (!_resultEl) return;
  // On mobile we still want the row highlighted (handled by the `selected`
  // class), but we must NOT move the user's viewport — a timeline/operator
  // click shouldn't yank the page to the table. The breakpoint matches the CSS
  // media query.
  if (window.matchMedia("(max-width: 900px)").matches) return;
  const row = _resultEl.querySelector("tr.selected");
  if (row) {
    setTimeout(
      () => row.scrollIntoView({ block: "center", behavior: "smooth" }),
      50,
    );
  }
}

function formatCellValue(v) {
  if (v == null) return "";
  const t = typeof v;
  if (t === "number" || t === "bigint") return formatNumberFull(v);
  return String(v);
}

function escapeHtml(s) {
  // s is always a string here (formatCellValue output), but guard anyway.
  return String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[c],
  );
}

function toggleAnnotation(col) {
  const ann = getState().annotation;
  if (ann.type === _activeTab && ann.column === col) {
    clearAnnotation();
  } else {
    // Carry the column's per-id values from the current result so the timeline
    // can draw them even when the column is computed/derived (not on the base
    // parquet table). Null when the result has no `id` column to key on — the
    // timeline then falls back to the base-table column value.
    const values = buildAnnotationValues(_lastResult, col);
    setAnnotation(_activeTab, col, "table-header", values);
  }
}

// Build a Map<id:number, value> for `col` from a result, or null if the result
// has no `id` column (nothing to key the timeline lookup on).
function buildAnnotationValues(result, col) {
  if (!result) return null;
  const hasId = result.schema.some((c) => c.name === "id");
  if (!hasId) return null;
  const map = new Map();
  for (const r of result.rows) {
    if (r.id == null) continue;
    const id = Number(r.id);
    if (!Number.isFinite(id)) continue;
    map.set(id, r[col]);
  }
  return map;
}

// Refresh the active annotation's value map after the underlying data changed
// (a Run, or a partition switch). If the annotated column is gone from the
// (new) result, the annotation is cleared. By default this only refreshes when
// the annotated column belongs to the *active* tab (cheap, uses _lastResult);
// pass { crossTab: true } on a partition switch to also refresh an annotation
// that lives on a non-active tab (re-runs that tab's persisted SQL — cached).
async function rebuildAnnotationValues({ crossTab = false } = {}) {
  const ann = getState().annotation;
  if (!ann.column || !TAB_TYPES.includes(ann.type)) return;
  if (ann.type !== _activeTab && !crossTab) return;

  let result;
  if (ann.type === _activeTab) {
    result = _lastResult;
  } else {
    try {
      result = await duckdb.query(getSql(ann.type));
    } catch {
      clearAnnotation();
      return;
    }
  }
  if (!result) return;

  const hasCol = result.schema.some((c) => c.name === ann.column);
  if (!hasCol) {
    clearAnnotation();
    return;
  }
  setAnnotation(ann.type, ann.column, ann.source, buildAnnotationValues(result, ann.column));
}

// --- Coalesced light-update scheduler --------------------------------------
//
// Multiple setState calls in a single tick (or the Run path, which sets the
// selection synchronously and then renders) collapse to one rAF. This also
// lets the originating click handler return immediately; the visual update
// lands on the next frame.
let _rafPending = false;
let _wantSelection = false;
let _wantAnnotation = false;
let _wantScroll = false;

function scheduleLightUpdate({ selection = false, annotation = false, scroll = false }) {
  _wantSelection = _wantSelection || selection;
  _wantAnnotation = _wantAnnotation || annotation;
  _wantScroll = _wantScroll || scroll;
  if (_rafPending) return;
  _rafPending = true;
  requestAnimationFrame(() => {
    _rafPending = false;
    const doSel = _wantSelection;
    const doAnn = _wantAnnotation;
    const doScroll = _wantScroll;
    _wantSelection = _wantAnnotation = _wantScroll = false;
    if (doSel) applySelectionClasses();
    if (doAnn) applyAnnotationClasses();
    if (doScroll) scrollToSelected();
  });
}

function onStateChange(state, changed) {
  if (changed.includes("activeTableTab") && state.activeTableTab !== _activeTab) {
    // A tab change pushed through state (not via our own switchTab) should
    // display that tab without overwriting the current selection.
    switchTab(state.activeTableTab, { applySelection: false });
    return;
  }

  if (changed.includes("selection")) {
    // If the whole selection is of a single type that isn't the active tab,
    // follow it there (e.g. a timeline kernel click while on the memcpys tab).
    // switchTab runs the query async, so scroll only after it resolves.
    const types = new Set([...state.selection].map((k) => k.split(":")[0]));
    if (types.size === 1) {
      const t = [...types][0];
      if (t !== _activeTab && TAB_TYPES.includes(t)) {
        // Following an existing selection: switch + display + scroll, but do
        // NOT let the re-run overwrite the selection (that would select the
        // whole table and feed back into this same handler).
        switchTab(t, { applySelection: false }).then(() => scrollToSelected());
        return;
      }
    }
  }

  // Selection/annotation changed but data did not — patch classes only, on the
  // next frame, instead of rebuilding the table.
  if (changed.includes("selection") || changed.includes("annotation")) {
    scheduleLightUpdate({
      selection: changed.includes("selection"),
      annotation: changed.includes("annotation"),
      scroll: changed.includes("selection"),
    });
  }
}

export async function reloadForPartition() {
  // Called after a partition switch. Run the persisted SQL for the active tab.
  // Per the plan, selection clears on partition switch; re-running here is to
  // refresh the displayed rows, not to re-select the whole table. crossTab
  // annotation refresh handles the case where the annotated column lives on a
  // tab other than the active one (and clears it if the column is now gone).
  _editor.setSql(getSql(_activeTab));
  _sortKey = null;
  _sortAsc = true;
  await runActiveQuery({ applySelection: false, crossTabAnnotation: true });
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  _rowEls = new Map();
  _headerEls = new Map();
  _displayRows = [];
  _lastResult = null;
  _container.innerHTML = "";
  _container = null;
}
