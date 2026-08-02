// Roofline view.
//
// Four inner tabs: L1, L2, DRAM, Hierarchical. The active inner tab is
// view-local UI state and PERSISTS across partition switches (reload() does
// not reset it).
//
// L1 / L2 / DRAM tabs:
//   Scatter of kernels at that cache level's arithmetic intensity, with the
//   single roof for that level. Bubble area ∝ duration (sqrt on radius),
//   colored by short_name. Shows all kernels when the selection is empty, else
//   only the selected kernels.
//
// Hierarchical tab:
//   - Exactly one kernel selected → that kernel's three intensity points
//     (L1/L2/DRAM) connected by a line, over all three roofs. (Hovering or
//     clicking the points does nothing — it's already the selection.)
//   - Zero or many kernels → all three roofs, with each kernel plotted three
//     times (once per level) at its per-level intensity. Bubbles are sized by
//     duration but colored BY LEVEL (not by name — too many colors otherwise).
//
// Interaction on bubbles (level tabs and hierarchical-multi):
//   - Hover  → previews that single kernel on the timeline (state.preview),
//              WITHOUT changing this view's selection-driven layout.
//   - Mouseout (no click) → preview clears; the timeline restores to the real
//              selection.
//   - Click  → commits: clears preview and sets selection to that one kernel.
//   No tab switching happens on click.
//
// Roofline peaks come from meta.json for the active partition.

import * as duckdb from "../duckdb.js";
import {
  getState,
  subscribe,
  setSelection,
  setPreview,
  clearPreview,
} from "../state.js";
import { partitionPath } from "../manifest.js";

let _chart = null;
let _container = null;
let _chartEl = null; // inner div the ECharts instance mounts into
let _tabBarEl = null;
let _peaks = null; // loaded from meta.json
let _kernelsCache = null; // all kernels for the partition (for multi-mode)
let _unsubscribe = null;
let _partitionKey = null;

// Active inner tab. Module-scoped so it survives reload() (partition switch).
let _activeTab = "DRAM";

const TABS = ["L1", "L2", "DRAM", "Hierarchical"];
const LEVELS = ["L1", "L2", "DRAM"]; // hierarchy order, low → high
const ROOF_COLORS = { DRAM: "#1f77b4", L2: "#ff7f0e", L1: "#2ca02c" };
const INTENSITY_FIELD = {
  L1: "rf_intensity_l1",
  L2: "rf_intensity_l2",
  DRAM: "rf_intensity_dram",
};

export async function mount(container) {
  _container = container;
  container.innerHTML = "";
  container.className = "roofline";

  if (typeof window.echarts === "undefined") {
    container.textContent = "ECharts failed to load.";
    return;
  }

  buildTabBar();

  _chartEl = document.createElement("div");
  _chartEl.className = "roofline-chart";
  // ECharts renders into a 0px box if the element has no height. Give it an
  // explicit size; flex:1 lets it fill the container under the tab bar when
  // the container is a flex column, and min-height guarantees a floor.
  _chartEl.style.flex = "1 1 auto";
  _chartEl.style.width = "100%";
  _chartEl.style.minHeight = "320px";
  container.appendChild(_chartEl);

  await loadPartitionMeta();
  await loadKernels();
  _chart = window.echarts.init(_chartEl);

  // Bind interaction handlers once. They read the live mode/data at call time.
  _chart.on("click", { seriesType: "scatter" }, onBubbleClick);
  _chart.on("mouseover", { seriesType: "scatter" }, onBubbleHover);
  _chart.on("mouseout", { seriesType: "scatter" }, onBubbleOut);

  _unsubscribe = subscribe(onStateChange);
  render();
  // If the sidebar panel was hidden (display:none) when we mounted, ECharts
  // measured a 0-size canvas. Resize on the next frame once layout settles.
  requestAnimationFrame(() => {
    if (_chart) _chart.resize();
  });

  window.addEventListener("resize", onResize);
}

export async function reload() {
  // Called when the partition changes. Refresh per-partition data, but KEEP
  // the active inner tab so the user stays on the same lens.
  _peaks = null;
  _kernelsCache = null;
  await loadPartitionMeta();
  await loadKernels();
  render();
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
    btn.textContent = t;
    btn.dataset.tab = t;
    if (t === _activeTab) btn.classList.add("active");
    btn.addEventListener("click", () => switchTab(t));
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
  // Same selection, different lens. Clear any in-flight hover preview.
  clearPreview();
  render();
}

async function loadPartitionMeta() {
  const part = duckdb.getCurrentPartition();
  if (!part) return;
  const key = `${part.dataset}/${part.config}/${part.sf}/${part.query}`;
  if (_partitionKey === key && _peaks) return;
  _partitionKey = key;

  const url = `${partitionPath(part.dataset, part.config, part.sf, part.query)}/meta.json`;
  try {
    const res = await fetch(url);
    if (!res.ok) {
      _peaks = null;
      return;
    }
    const j = await res.json();
    _peaks = j.roofline_peaks || null;
  } catch (err) {
    console.warn("roofline: meta.json load failed:", err);
    _peaks = null;
  }
}

async function loadKernels() {
  try {
    // `start` and `end` are SQL reserved words — must be double-quoted in an
    // explicit projection or DuckDB's parser errors at "end".
    const r = await duckdb.query(
      'SELECT id, short_name, "start", "end", rf_performance, rf_intensity_dram, rf_intensity_l2, rf_intensity_l1 FROM kernels',
    );
    _kernelsCache = r.rows;
  } catch (err) {
    console.warn("roofline: kernels query failed:", err);
    _kernelsCache = [];
  }
}

function selectedKernelIds(state) {
  const ids = [];
  for (const key of state.selection) {
    const i = key.indexOf(":");
    if (i < 0) continue;
    const type = key.slice(0, i);
    if (type !== "kernels") continue;
    ids.push(Number(key.slice(i + 1)));
  }
  return ids;
}

// Kernels to plot for the current selection: empty selection → all kernels;
// otherwise the selected subset.
function rowsForSelection(state) {
  const ids = selectedKernelIds(state);
  if (ids.length === 0) return _kernelsCache || [];
  const set = new Set(ids);
  return (_kernelsCache || []).filter((r) => set.has(Number(r.id)));
}

function render() {
  if (!_chart) return;
  const state = getState();

  if (_activeTab === "Hierarchical") {
    const ids = selectedKernelIds(state);
    if (ids.length === 1 && _kernelsCache) {
      const k = _kernelsCache.find((r) => Number(r.id) === ids[0]);
      if (k) {
        renderHierarchicalSingle(k);
        return;
      }
    }
    renderHierarchicalMulti(rowsForSelection(state));
    return;
  }

  // Level tab (L1 / L2 / DRAM).
  renderLevel(_activeTab, rowsForSelection(state));
}

// ---- shared axis / roof helpers ----

const X_MIN = 1e-2;
const X_MAX = 1e4;
const Y_MIN = 1e8;
const Y_MAX = 1e12 * 1.2;

function logAxisLabelFormatter(v) {
  const e = Math.log10(v);
  if (Math.abs(e - Math.round(e)) < 1e-6) return `10^${Math.round(e)}`;
  return v.toExponential(0);
}

function baseAxes(xName) {
  return {
    grid: { left: 56, right: 16, top: 30, bottom: 36 },
    xAxis: {
      type: "log",
      min: X_MIN,
      max: X_MAX,
      name: xName,
      nameLocation: "middle",
      nameGap: 22,
      nameTextStyle: { fontSize: 10 },
      axisLabel: { fontSize: 9 },
    },
    yAxis: {
      type: "log",
      min: Y_MIN,
      max: Y_MAX,
      name: "Instructions / Second",
      nameLocation: "middle",
      nameGap: 42,
      nameTextStyle: { fontSize: 10 },
      axisLabel: { fontSize: 9, formatter: logAxisLabelFormatter },
    },
  };
}

// Diagonal + flat ceiling for one level. Returns series array.
function roofSeriesForLevel(lvl) {
  const out = [];
  const bw = _peaks?.bandwidths?.[lvl];
  const peakOps = _peaks?.peak_ops_per_second;
  if (bw == null || peakOps == null) return out;
  const ridge = peakOps / bw;
  out.push({
    name: `${lvl} roof`,
    type: "line",
    showSymbol: false,
    silent: true,
    lineStyle: { color: ROOF_COLORS[lvl], width: 1.5 },
    data: [
      [X_MIN, bw * X_MIN],
      [ridge, peakOps],
    ],
  });
  out.push({
    name: `${lvl} ceiling`,
    type: "line",
    showSymbol: false,
    silent: true,
    lineStyle: { color: "#000", width: 1.0, opacity: 0.5 },
    data: [
      [ridge, peakOps],
      [X_MAX, peakOps],
    ],
  });
  return out;
}

// Stable color from a kernel name.
function nameColor(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  const hue = h % 360;
  return `hsl(${hue} 65% 50%)`;
}

// Bubble radius from duration, normalized against the max in the set.
function symbolSizeFor(durations) {
  const maxDur = Math.max(...durations, 1);
  return (durUs) => 4 + Math.sqrt(Math.max(0, durUs) / maxDur) * 22;
}

function noDataOption(text) {
  _chart.clear();
  _chart.setOption({
    title: {
      text,
      left: "center",
      top: "middle",
      textStyle: { color: "#888", fontSize: 12 },
    },
  });
}

// ---- level tab (single cache level scatter) ----

function renderLevel(lvl, rows) {
  if (!_peaks) {
    noDataOption("No roofline data for this partition.");
    return;
  }
  const field = INTENSITY_FIELD[lvl];
  const durations = rows.map((r) => Math.max(0, (r.end ?? 0) - (r.start ?? 0)));
  const sizeOf = symbolSizeFor(durations);

  const data = rows
    .map((r, i) => {
      const x = r[field];
      const y = r.rf_performance;
      if (x == null || y == null || !isFinite(x) || !isFinite(y)) return null;
      return {
        id: Number(r.id),
        // value carries [x, y, duration, name, level] for the tooltip + click.
        value: [x, y, durations[i], r.short_name, lvl],
        symbolSize: sizeOf(durations[i]),
        itemStyle: {
          color: nameColor(r.short_name || ""),
          opacity: 0.65,
          borderColor: "#222",
          borderWidth: 0.5,
        },
      };
    })
    .filter(Boolean);

  const series = [
    ...roofSeriesForLevel(lvl),
    {
      type: "scatter",
      data,
      emphasis: { scale: 1.3, itemStyle: { opacity: 1 } },
      z: 5,
    },
  ];

  _chart.setOption(
    {
      animation: false,
      title: {
        text:
          data.length === 0
            ? "no kernels"
            : `${data.length} kernels — ${lvl} intensity`,
        left: "center",
        top: 4,
        textStyle: { fontSize: 11, color: "#555" },
      },
      ...baseAxes(`Instructions / Sector (${lvl})`),
      tooltip: { trigger: "item", formatter: bubbleTooltip },
      series,
    },
    true,
  );
}

// ---- hierarchical: single selected kernel (connected three points) ----

function renderHierarchicalSingle(k) {
  if (!_peaks) {
    noDataOption("No roofline data for this partition.");
    return;
  }
  const perf = k.rf_performance;
  if (perf == null || !isFinite(perf)) {
    noDataOption("No roofline performance data for this kernel.");
    return;
  }
  const intensity = {
    DRAM: k.rf_intensity_dram,
    L2: k.rf_intensity_l2,
    L1: k.rf_intensity_l1,
  };

  const series = [];
  for (const lvl of LEVELS) series.push(...roofSeriesForLevel(lvl));

  // Per-level points + connector. Silent: this is the committed selection, so
  // hover/click do nothing here (no-op by design).
  const points = [];
  for (const lvl of LEVELS) {
    const x = intensity[lvl];
    if (x == null || !isFinite(x)) continue;
    points.push({ lvl, x, y: perf });
    series.push({
      name: lvl,
      type: "scatter",
      silent: true,
      symbolSize: 12,
      itemStyle: {
        color: ROOF_COLORS[lvl],
        opacity: 0.9,
        borderColor: "#333",
        borderWidth: 1,
      },
      data: [[x, perf]],
      z: 5,
    });
  }
  if (points.length > 1) {
    series.push({
      type: "line",
      showSymbol: false,
      silent: true,
      lineStyle: { color: "#888", width: 0.8, opacity: 0.6 },
      data: points.map((p) => [p.x, p.y]),
      z: 4,
    });
  }

  _chart.setOption(
    {
      animation: false,
      title: {
        text: k.short_name || "kernel",
        left: "center",
        top: 4,
        textStyle: { fontSize: 12 },
      },
      ...baseAxes("Instructions / Sector"),
      tooltip: {
        trigger: "item",
        formatter: (p) =>
          Array.isArray(p.data)
            ? `${p.seriesName}<br/>x: ${p.data[0].toExponential(2)}<br/>y: ${p.data[1].toExponential(2)}`
            : "",
      },
      series,
    },
    true,
  );
}

// ---- hierarchical: zero or many kernels (per-level clouds, colored by level) ----

function renderHierarchicalMulti(rows) {
  if (!_peaks) {
    noDataOption("No roofline data for this partition.");
    return;
  }

  const durations = rows.map((r) => Math.max(0, (r.end ?? 0) - (r.start ?? 0)));
  const sizeOf = symbolSizeFor(durations);

  const series = [];
  for (const lvl of LEVELS) series.push(...roofSeriesForLevel(lvl));

  // One scatter series per level, colored by level (not name). Each kernel
  // contributes one bubble per level at its per-level intensity.
  for (const lvl of LEVELS) {
    const field = INTENSITY_FIELD[lvl];
    const data = rows
      .map((r, i) => {
        const x = r[field];
        const y = r.rf_performance;
        if (x == null || y == null || !isFinite(x) || !isFinite(y)) return null;
        return {
          id: Number(r.id),
          value: [x, y, durations[i], r.short_name, lvl],
          symbolSize: sizeOf(durations[i]),
        };
      })
      .filter(Boolean);

    series.push({
      name: lvl,
      type: "scatter",
      data,
      itemStyle: {
        color: ROOF_COLORS[lvl],
        opacity: 0.6,
        borderColor: "#222",
        borderWidth: 0.5,
      },
      emphasis: { scale: 1.3, itemStyle: { opacity: 1 } },
      z: 5,
    });
  }

  const total = rows.length;
  _chart.setOption(
    {
      animation: false,
      title: {
        text: total === 0 ? "no kernels" : `${total} kernels — all levels`,
        left: "center",
        top: 4,
        textStyle: { fontSize: 11, color: "#555" },
      },
      legend: {
        data: LEVELS,
        top: 4,
        right: 8,
        orient: "vertical",
        itemWidth: 10,
        itemHeight: 10,
        textStyle: { fontSize: 10 },
      },
      ...baseAxes("Instructions / Sector (per level)"),
      tooltip: { trigger: "item", formatter: bubbleTooltip },
      series,
    },
    true,
  );
}

// ---- bubble interaction (shared across level tabs + hierarchical-multi) ----

function bubbleTooltip(p) {
  if (!Array.isArray(p.value)) return "";
  const [x, y, dur, name, lvl] = p.value;
  return (
    `<strong>${escapeHtml(name || "kernel")}</strong> <span style="color:#888">(${lvl})</span><br/>`
  );
}

function onBubbleClick(params) {
  const id = params.data?.id;
  if (id == null) return;
  // Commit: drop the transient preview and set the selection to this kernel.
  clearPreview();
  setSelection([{ type: "kernels", id: Number(id) }]);
}

function onBubbleHover(params) {
  const id = params.data?.id;
  if (id == null) return;
  // Preview on the timeline without touching this view's layout.
  setPreview("kernels", [Number(id)]);
}

function onBubbleOut() {
  // Left the bubble without clicking → restore the timeline to real selection.
  clearPreview();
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
  // This view's layout is driven by selection only — NOT by preview, so that
  // hovering a bubble (which sets preview) never relays out the bubbles.
  if (changed.includes("selection")) render();
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  // Drop any preview we may have left active on the timeline.
  clearPreview();
  if (_chart) {
    _chart.dispose();
    _chart = null;
  }
  window.removeEventListener("resize", onResize);
  _container = null;
  _chartEl = null;
  _tabBarEl = null;
}
