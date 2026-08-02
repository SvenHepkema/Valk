// Bar-graphs view.
//
// Two inner tabs (structured like roofline.js's inner tabs): "Inst counts" and
// "Stall pcts". The active inner tab is view-local UI state and PERSISTS across
// partition switches (reload() does not reset it).
//
// Inst counts:
//   One bar per `*_inst_count` column, value = SUM over the kernels in scope.
// Stall pcts:
//   One bar per `*_stall_pct` column, value = duration-weighted ARITHMETIC mean
//   over the kernels in scope, weight = ("end" - "start"). Stall pcts are 0-100.
//
// Columns are dynamic — discovered from the live schema, never hardcoded. The
// suffix (_inst_count / _stall_pct) is stripped for the axis label (no prefix
// assumption); the full original name shows in the tooltip.
//
// Eligibility: a column is shown only if it has at least one non-null value
// over the WHOLE partition (zeros are fine). This makes the column set stable
// regardless of selection. Within a given render, a column whose value is null
// for the current scope (e.g. all selected kernels are null there) is simply
// omitted from that render's bars.
//
// Selection-aware, like roofline / kernel-aggregation: empty selection → all
// kernels; otherwise the selected subset. Re-renders on `selection` changes and
// ignores `preview` (the transient hover overlay).

import * as duckdb from "../duckdb.js";
import { getState, subscribe } from "../state.js";

let _chart = null;
let _container = null;
let _chartEl = null; // inner div the ECharts instance mounts into
let _tabBarEl = null;
let _noteEl = null; // subtext above the chart (scope + aggregation method)
let _unsubscribe = null;
let _partitionKey = null;
let _renderToken = 0; // guards async races (selection can change mid-query)

// Eligible columns for the current partition (non-null over the whole table).
let _cols = {};
let _hasIpc = false; // whether the partition has a plain `ipc` column

// Active inner tab. Module-scoped so it survives reload() (partition switch).
let _activeTab = "stall";

// Preferred display order (matched on the suffix-stripped label). Columns
// listed here come first, in this order; anything not listed follows in
// alphabetical order. Missing columns are simply skipped.
const INST_ORDER = [
  "lsu",
  "alu",
  "adu",
  "fma",
  "fma_heavy",
  "uniform",
  "xu",
  "cbu",
  "cbu_pred_on_any",
  "fp64",
];
const STALL_ORDER = [
  "selected",
  "not_selected",
  "long_scoreboard",
  "short_scoreboard",
  "wait",
  "mio_throttle",
  "no_instruction",
];

const TABS = [
  { id: "stall", label: "Stall", suffix: "_stall_pct", order: STALL_ORDER },
  // { id: "latency", label: "Latency", suffix: "_latency_cycles", order: STALL_ORDER },
  { id: "inst", label: "Pipes", suffix: "_inst_count", order: INST_ORDER },
];

const BAR_COLOR = "#4c78a8";

export async function mount(container) {
  _container = container;
  container.innerHTML = "";
  container.className = "bar-graphs";

  if (typeof window.echarts === "undefined") {
    container.textContent = "ECharts failed to load.";
    return;
  }

  buildTabBar();

  _noteEl = document.createElement("div");
  _noteEl.className = "bar-graphs-note";
  _noteEl.style.color = "#9aa0a6";
  _noteEl.style.fontSize = "10px";
  _noteEl.style.fontStyle = "italic";
  _noteEl.style.padding = "2px 0 4px";
  container.appendChild(_noteEl);

  _chartEl = document.createElement("div");
  _chartEl.className = "bar-graphs-chart";
  // ECharts renders into a 0px box if the element has no height. Give it an
  // explicit size; min-height guarantees a floor and the height is set per
  // render to fit the bar count.
  _chartEl.style.width = "100%";
  _chartEl.style.minHeight = "240px";
  container.appendChild(_chartEl);

  await discoverColumns();
  _chart = window.echarts.init(_chartEl);

  _unsubscribe = subscribe(onStateChange);
  await render();
  // If the sidebar panel was hidden (display:none) when we mounted, ECharts
  // measured a 0-size canvas. Resize on the next frame once layout settles.
  requestAnimationFrame(() => {
    if (_chart) _chart.resize();
  });

  window.addEventListener("resize", onResize);
}

export async function reload() {
  // Called when the partition changes. Re-discover columns (a different
  // partition may expose different metrics), but KEEP the active inner tab.
  _partitionKey = null;
  _cols = {};
  _hasIpc = false;
  await discoverColumns();
  await render();
}

function onResize() {
  if (_chart) _chart.resize();
}

function buildTabBar() {
  _tabBarEl = document.createElement("div");
  _tabBarEl.className = "sidebar-tabs";
  for (const t of TABS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sidebar-tab";
    btn.textContent = t.label;
    btn.dataset.tab = t.id;
    if (t.id === _activeTab) btn.classList.add("active");
    btn.addEventListener("click", () => switchTab(t.id));
    _tabBarEl.appendChild(btn);
  }
  _container.appendChild(_tabBarEl);
}

function updateTabHighlight() {
  if (!_tabBarEl) return;
  for (const btn of _tabBarEl.querySelectorAll(".sidebar-tab")) {
    btn.classList.toggle("active", btn.dataset.tab === _activeTab);
  }
}

function switchTab(tab) {
  if (tab === _activeTab) return;
  _activeTab = tab;
  updateTabHighlight();
  render();
}

// Double-quote an identifier for safe inlining. Names come from DuckDB's own
// schema, so this is belt-and-suspenders.
function q(id) {
  return `"${String(id).replace(/"/g, '""')}"`;
}

// Discover which `*_inst_count` / `*_stall_pct` columns exist AND have at least
// one non-null value over the whole partition. Cached per partition.
async function discoverColumns() {
  const part = duckdb.getCurrentPartition();
  if (!part) {
    _cols = {};
    return;
  }
  const key = `${part.dataset}/${part.config}/${part.sf}/${part.query}`;
  if (_partitionKey === key) return;
  _partitionKey = key;

  let names;
  try {
    const r = await duckdb.query("SELECT * FROM kernels LIMIT 0");
    names = r.schema.map((c) => c.name);
  } catch (err) {
    console.warn("bar-graphs: schema query failed:", err);
    _cols = {};
    _hasIpc = false;
    return;
  }

  // A plain `ipc` column (no prefix/suffix), surfaced as an extra note line on
  // the stall tab.
  _hasIpc = names.includes("ipc");

  // Candidate columns per tab, by suffix.
  const byTab = {};
  let all = [];
  for (const t of TABS) {
    const cols = names.filter((n) => n.endsWith(t.suffix));
    byTab[t.id] = cols;
    all = all.concat(cols);
  }
  if (all.length === 0) {
    _cols = {};
    return;
  }

  // COUNT(col) ignores NULLs, so > 0 means "not all rows are null". Over the
  // whole partition (no WHERE) → stable column set independent of selection.
  let keep = new Set();
  try {
    const sel = all.map((c) => `COUNT(${q(c)}) AS ${q(c)}`).join(", ");
    const r = await duckdb.query(`SELECT ${sel} FROM kernels`);
    const row = r.rows[0] || {};
    keep = new Set(all.filter((c) => Number(row[c] ?? 0) > 0));
  } catch (err) {
    console.warn("bar-graphs: non-null probe failed:", err);
    // Fall back to all candidates rather than hiding everything.
    keep = new Set(all);
  }

  _cols = {};
  for (const t of TABS) {
    _cols[t.id] = byTab[t.id].filter((c) => keep.has(c));
  }
}

function selectedKernelIds(state) {
  const ids = [];
  for (const key of state.selection) {
    const i = key.indexOf(":");
    if (i < 0) continue;
    if (key.slice(0, i) !== "kernels") continue;
    const id = Number(key.slice(i + 1));
    if (Number.isFinite(id)) ids.push(id);
  }
  return ids;
}

function scopeClause(ids) {
  // ids are numbers parsed from selection keys — safe to inline.
  return ids.length === 0 ? "" : `WHERE id IN (${ids.join(", ")})`;
}

function stripSuffix(name, suffix) {
  return name.endsWith(suffix) ? name.slice(0, -suffix.length) : name;
}

// Sort by preferred order (matched on stripped label); unlisted columns follow
// alphabetically. With yAxis.inverse the first entry renders at the top.
function orderComparator(preferred) {
  const rank = new Map((preferred || []).map((name, i) => [name, i]));
  return (a, b) => {
    const ra = rank.has(a.label) ? rank.get(a.label) : Infinity;
    const rb = rank.has(b.label) ? rank.get(b.label) : Infinity;
    if (ra !== rb) return ra - rb;
    return a.label.localeCompare(b.label);
  };
}

async function render() {
  if (!_chart) return;
  const state = getState();
  const tab = TABS.find((t) => t.id === _activeTab) || TABS[0];
  const cols = _cols[tab.id] || [];
  const myToken = ++_renderToken;

  if (cols.length === 0) {
    noDataOption(
      tab.id === "inst"
        ? "No instruction-count columns with data for this partition."
        : "No stall-percentage columns with data for this partition.",
    );
    return;
  }

  const ids = selectedKernelIds(state);
  const where = scopeClause(ids);

  let row;
  try {
    const sql =
      tab.id === "inst"
        ? buildInstQuery(cols, where)
        : buildWeightedMeanQuery(cols, where, tab.id === "stall" && _hasIpc);
    const r = await duckdb.query(sql);
    row = r.rows[0] || {};
  } catch (err) {
    if (myToken !== _renderToken) return;
    noDataOption(`Query failed: ${err.message}`);
    return;
  }
  if (myToken !== _renderToken) return; // a newer render started, abandon

  const n = Number(row.__n ?? 0);

  // Build {full, label, value}, dropping columns with no value in this scope.
  const bars = [];
  for (const c of cols) {
    const v = row[c];
    if (v == null) continue;
    const num = Number(v);
    if (!Number.isFinite(num)) continue;
    bars.push({ full: c, label: stripSuffix(c, tab.suffix), value: num });
  }
  bars.sort(orderComparator(tab.order));

  if (bars.length === 0) {
    noDataOption("No data for the current selection.");
    return;
  }
  const maxVal = bars.reduce((m, b) => Math.max(m, b.value), 0);

  const note =
    tab.id === "inst"
      ? ids.length
        ? `Sum over ${n.toLocaleString()} selected kernel${n === 1 ? "" : "s"}`
        : `Sum over all ${n.toLocaleString()} kernels`
      : n <= 1
        ? `${ids.length ? "1 selected kernel" : "Single kernel"} — value shown directly`
        : ids.length
          ? `Duration-weighted arithmetic mean over ${n.toLocaleString()} selected kernels`
          : `Duration-weighted arithmetic mean over all ${n.toLocaleString()} kernels`;

  // Note is HTML so the IPC line can bold the label + value (color stays the
  // muted note color via inheritance). The main line carries no user content.
  let noteHtml = `<div>${note}</div>`;
  if (tab.id === "stall" && _hasIpc) {
    const ipc = Number(row.__ipc);
    if (Number.isFinite(ipc)) {
      const ipcStr = ipc.toLocaleString("en-US", { maximumFractionDigits: 2 });
      noteHtml += `<div><strong>IPC</strong>: <strong>${ipcStr}</strong></div>`;
    }
  }

  let valueFormatter, axisFormatter, xMax;
  if (tab.id === "stall") {
    valueFormatter = (v) =>
      `${Number(v).toLocaleString("en-US", { maximumFractionDigits: 1 })}%`;
    axisFormatter = (v) => `${v}%`;
    xMax = 100; // pct axis is always 0-100
  } else if (tab.id === "latency") {
    valueFormatter = (v) =>
      `${Number(v).toLocaleString("en-US", { maximumFractionDigits: 1 })} cyc`;
    axisFormatter = compactNum;
    xMax = niceCeil(maxVal);
  } else {
    valueFormatter = (v) => Number(v).toLocaleString("en-US");
    axisFormatter = compactNum;
    xMax = niceCeil(maxVal);
  }

  renderBars({ bars, note: noteHtml, valueFormatter, axisFormatter, xMax });
}

function buildInstQuery(cols, where) {
  const sel = cols.map((c) => `SUM(${q(c)}) AS ${q(c)}`).join(", ");
  return `SELECT COUNT(*) AS __n, ${sel} FROM kernels ${where}`;
}

// Duration-weighted arithmetic mean per column: SUM(w*x)/SUM(w) over non-null
// x only, w = ("end"-"start"). Shared by the stall and latency tabs. When
// `withIpc`, also emits the duration-weighted mean of the `ipc` column as
// __ipc (stall tab only).
function buildWeightedMeanQuery(cols, where, withIpc) {
  // "start"/"end" are reserved words → must be quoted.
  const w = `("end" - "start")`;
  const wmean = (qc) =>
    `(SUM(CASE WHEN ${qc} IS NOT NULL THEN ${w} * ${qc} END)` +
    ` / NULLIF(SUM(CASE WHEN ${qc} IS NOT NULL THEN ${w} END), 0))`;
  const sel = cols.map((c) => `${wmean(q(c))} AS ${q(c)}`).join(", ");
  // IPC is a per-cycle rate; the cycle-weighted (= duration-weighted) mean of
  // per-kernel IPC equals total-instructions / total-cycles for the scope.
  const ipcSel = withIpc ? `, ${wmean('"ipc"')} AS __ipc` : "";
  return `SELECT COUNT(*) AS __n, ${sel}${ipcSel} FROM kernels ${where}`;
}

function renderBars({ bars, note, valueFormatter, axisFormatter, xMax }) {
  _noteEl.innerHTML = note || "";

  // Grow the chart with the bar count so bars stay readable; the sidebar panel
  // scrolls if it overflows. Floor keeps small charts from collapsing.
  const height = Math.max(240, bars.length * 24 + 64);
  _chartEl.style.height = `${height}px`;

  const labels = bars.map((b) => b.label);
  const data = bars.map((b) => ({ value: b.value, full: b.full }));

  // Shared x-axis config; rendered both at the bottom and (mirrored) on top so
  // tick labels are readable without scrolling to either edge. The top axis has
  // no series attached, so its scale must be pinned explicitly — both axes use
  // the same [0, xMax], which keeps their ticks aligned.
  const xAxisCommon = {
    type: "value",
    min: 0,
    max: xMax,
    axisLabel: { fontSize: 9, formatter: axisFormatter },
  };

  _chart.setOption(
    {
      animation: false,
      grid: { left: 8, right: 28, top: 8, bottom: 8, containLabel: true },
      xAxis: [
        { ...xAxisCommon, position: "bottom" },
        { ...xAxisCommon, position: "top" },
      ],
      yAxis: {
        type: "category",
        inverse: true, // largest (index 0 after sort) at the top
        data: labels,
        axisLabel: { fontSize: 9 },
      },
      tooltip: {
        trigger: "item",
        formatter: (p) =>
          `<strong>${escapeHtml(p.data.full)}</strong><br/>${valueFormatter(p.value)}`,
      },
      series: [
        {
          type: "bar",
          data,
          barMaxWidth: 18,
          itemStyle: { color: BAR_COLOR },
        },
      ],
    },
    true,
  );
  _chart.resize();
}

function noDataOption(text) {
  if (_noteEl) _noteEl.textContent = "";
  if (_chartEl) _chartEl.style.height = "240px";
  _chart.clear();
  _chart.setOption({
    title: {
      text,
      left: "center",
      top: "middle",
      textStyle: { color: "#888", fontSize: 12 },
    },
  });
  _chart.resize();
}

// Round up to a "nice" axis maximum (1/2/5 × 10^n) so the bottom and mirrored
// top axes share clean, aligned ticks.
function niceCeil(x) {
  if (!(x > 0)) return 1;
  const exp = Math.floor(Math.log10(x));
  const base = Math.pow(10, exp);
  const f = x / base;
  const nf = f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10;
  return nf * base;
}

function compactNum(v) {
  const a = Math.abs(v);
  if (a >= 1e12) return `${(v / 1e12).toFixed(1)}T`;
  if (a >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
  return String(v);
}

function escapeHtml(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
}

function onStateChange(state, changed) {
  if (!_chart) return;
  // Layout is driven by selection only — NOT preview, so hovering a bubble in
  // another view never relays these bars.
  if (changed.includes("selection")) render();
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  if (_chart) {
    _chart.dispose();
    _chart = null;
  }
  window.removeEventListener("resize", onResize);
  _container = null;
  _chartEl = null;
  _tabBarEl = null;
  _noteEl = null;
}
