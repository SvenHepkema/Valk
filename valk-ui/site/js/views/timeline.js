// Timeline view (main, default).
//
// Ports the existing ECharts custom-render layout from the prototype:
// three vertically stacked grids — operators / RAM bandwidth + memory ops
// / SM activity + kernels.
//
// Differences from the prototype:
//   - Data comes from DuckDB queries, not a FastAPI endpoint.
//   - Each rendered item carries an `id` (from the parquet `id` column) so
//     selection propagates through the central state.
//   - Selected items get a thick black border. Annotation text renders inside
//     blocks of the matching type when wide enough.
//   - Operator colors come from the shared operator-colors registry (the same
//     source the query-plan view reads), so the two views always agree even
//     when a partition overrides colors via its query-plan.json.
//
// Selection semantics implemented here:
//   - Click on block: replaces selection with that item.
//   - Shift-click: toggles that item in the selection.
//   - Alt-click on operator: selects only the operator (skips child kernels/memcpys).
//   - Default click on operator: selects operator + all kernels/memcpys/
//     memsets whose start falls within [op.start, op.end].
//   - Drag-select: not implemented in this first cut (TODO).

import * as duckdb from "../duckdb.js";
import {
  getState,
  subscribe,
  setSelection,
  toggleSelection,
  clearAnnotation,
  selectionKey,
  parseSelectionKey,
} from "../state.js";
import { formatValue, lookup } from "../columns.js";
import { colorForOperatorType } from "../operator-colors.js";

let _chart = null;
let _data = null; // { kernels, memcpys, memsets, overheads, operators, sampling_metrics, totalRuntime }
let _columns = null;
let _unsubscribe = null;
let _container = null;

// Stable color palette for the non-operator data types (mirrors the
// prototype). Operator colors are resolved through operator-colors.js so the
// timeline and the query-plan view share one source of truth.
const KERNEL_COLOR = "#2589cf";
const MEMSET_COLOR = "#e377c2";
const OVERHEAD_COLOR = "#eb34c9";
const MEMCPY_COLORS = {
  // copy_type integer codes from nsys (matches prototype).
  1: "#2ca02c", // HtoD
  2: "#f2f23a", // DtoD
  3: "#ff7f0e", // DtoH
  8: "#d62728", // pinned
};
const TYPE_ORDER = ["kernels", "memcpys", "memsets", "overheads", "operators"];

const BAND1_LINES = [
  { key: "total_dram_bw_pct", name: "% Total DRAM BW", color: "#292929" },
  { key: "read_dram_bw_pct",  name: "% Read DRAM BW",         color: "#2ca02c" },
  { key: "write_dram_bw_pct", name: "% Write DRAM BW",        color: "#ff7f0e" },
];
const BAND2_LINES = [
  { key: "sm_active_pct", name: "% SM Active", color: "#16259c" },
  { key: "sm_issue_pct",  name: "% Inst Issue",  color: "#f5c800", textColor: "#a07f00" },
];

function coloredAxisName(lines) {
  const sep = "\n"; // rendered in the base style (just spacing between tokens)
  const name = lines.map((l, i) => `{s${i}|${l.name}}`).join(sep);
  const rich = {};
  lines.forEach((l, i) => {
    rich[`s${i}`] = { color: l.textColor || l.color, fontSize: 10, fontWeight: 600 };
  });
  return { name, rich };
}

export async function mount(container, { columns }) {
  _container = container;
  _columns = columns;
  container.innerHTML = "";
  container.className = "timeline";

  // ECharts must be loaded globally (from CDN script tag) before mount.
  if (typeof window.echarts === "undefined") {
    container.textContent = "ECharts failed to load. Check the network.";
    return;
  }
  _chart = window.echarts.init(container);

  _unsubscribe = subscribe(onStateChange);

  await reload();

  _chart.on("click", { seriesType: "custom" }, onBlockClick);

  window.addEventListener("resize", onResize);
}

function onResize() {
  if (_chart) _chart.resize();
}

export function setColumns(columns) {
  _columns = columns;
  if (_data) render();
}

export async function reload() {
  // Run six queries in parallel against the registered views.
  const queries = {
    kernels: "SELECT * FROM kernels ORDER BY start",
    memcpys: "SELECT * FROM memcpys ORDER BY start",
    memsets: "SELECT * FROM memsets ORDER BY start",
    overheads: "SELECT * FROM overheads ORDER BY start",
    operators: "SELECT * FROM operators ORDER BY start",
    sampling_metrics: "SELECT * FROM sampling_metrics ORDER BY timestamp",
  };
  const entries = await Promise.all(
    Object.entries(queries).map(async ([k, sql]) => {
      try {
        const r = await duckdb.query(sql);
        return [k, r.rows];
      } catch (err) {
        console.warn(`timeline: query ${k} failed:`, err);
        return [k, []];
      }
    }),
  );
  const tables = Object.fromEntries(entries);

  // Normalize `id` columns to plain JS numbers at the data boundary.
  // DuckDB-WASM commonly returns integer columns as BigInt; if we let those
  // through, `Set.has(Number(...))` comparisons in the highlight/selection
  // paths silently fail (42n !== 42 under SameValueZero). Normalizing once
  // here means every downstream consumer sees plain numbers.
  for (const t of TYPE_ORDER) {
    for (const r of tables[t] || []) {
      if (r.id != null) r.id = Number(r.id);
    }
  }

  // Total runtime: max of end columns + max sampling timestamp.
  let totalRuntime = 0;
  for (const t of ["kernels", "memcpys", "memsets", "overheads", "operators"]) {
    for (const r of tables[t]) {
      if (r.end != null && r.end > totalRuntime) totalRuntime = r.end;
    }
  }
  for (const r of tables.sampling_metrics) {
    if (r.timestamp != null && r.timestamp > totalRuntime) totalRuntime = r.timestamp;
  }

  _data = { ...tables, totalRuntime };
  render();
}

function render() {
  if (!_chart || !_data) return;

	const ramTitle = coloredAxisName(BAND1_LINES);
  const smTitle = coloredAxisName(BAND2_LINES);

  const option = {
    animation: false,
    tooltip: {
      trigger: "item",
      formatter: tooltipFormatter,
    },
    dataZoom: [
      { type: "inside", xAxisIndex: [0, 1, 2], filterMode: "none" },
      { type: "slider", xAxisIndex: [0, 1, 2], bottom: 4, filterMode: "none", height: 18 },
    ],
    grid: [
      { top: "4%", height: "10%", left: 60, right: 20 },
      { top: "18%", height: "36%", left: 60, right: 20 },
      { top: "60%", height: "30%", left: 60, right: 20 },
    ],
    xAxis: [
      { type: "value", gridIndex: 0, show: false, min: 0, max: _data.totalRuntime },
      { type: "value", gridIndex: 1, show: false, min: 0, max: _data.totalRuntime },
      {
        type: "value",
        gridIndex: 2,
        min: 0,
        max: _data.totalRuntime,
        name: "Nanoseconds",
        nameLocation: "middle",
        nameGap: 24,
        axisLabel: { fontSize: 10 },
      },
    ],
    yAxis: [
      { type: "category", gridIndex: 0, data: ["Operators"], show: false },
			{
        type: "value",
        gridIndex: 1,
        max: 100,
        name: ramTitle.name,
        nameLocation: "middle",
        nameGap: 22,
        nameTextStyle: { fontSize: 10, rich: ramTitle.rich },
        axisLabel: { fontSize: 9 },
      },
      {
        type: "value",
        gridIndex: 2,
        max: 100,
        name: smTitle.name,
        nameLocation: "middle",
        nameGap: 22,
        nameTextStyle: { fontSize: 10, rich: smTitle.rich },
        axisLabel: { fontSize: 9 },
      },
      { type: "category", gridIndex: 1, data: ["Mem"], show: false },
      { type: "category", gridIndex: 2, data: ["Kern"], show: false },
    ],
    series: buildSeries(),
  };

  _chart.setOption(option, true);
}

function buildSeries() {
  const state = getState();
  const sel = state.selection;
  const ann = state.annotation;
  const preview = state.preview;

  // Names of currently-selected kernels. Used for the faint "same-name" tier
  // that the prototype had: clicking one kernel dims everything except other
  // instances of the same short_name, which stay partly visible as a group.
  const selectedKernelNames = new Set();
  if (sel.size > 0) {
    for (const d of _data.kernels) {
      if (sel.has(selectionKey("kernels", d.id)) && d.short_name != null) {
        selectedKernelNames.add(d.short_name);
      }
    }
  }

  // Custom-render series for each rect-shaped data type.
  const customBase = {
    type: "custom",
    renderItem: makeRenderItem(),
    encode: { x: [1, 2], y: 0 },
    z: 2,
  };

  const opsData = _data.operators.map((d) =>
    itemFor(d, "operators", sel, ann, selectedKernelNames, preview),
  );
  const kernelsData = _data.kernels.map((d) =>
    itemFor(d, "kernels", sel, ann, selectedKernelNames, preview),
  );
  const memcpysData = _data.memcpys.map((d) =>
    itemFor(d, "memcpys", sel, ann, selectedKernelNames, preview),
  );
  const memsetsData = _data.memsets.map((d) =>
    itemFor(d, "memsets", sel, ann, selectedKernelNames, preview),
  );
  const overheadsData = _data.overheads.map((d) =>
    itemFor(d, "overheads", sel, ann, selectedKernelNames, preview),
  );

  const memAndKernels = [...kernelsData, ...memcpysData, ...memsetsData, ...overheadsData];

  // Sampling line series
  const sm = _data.sampling_metrics;
  const lineSeries = (key, xi, yi, name, color) => ({
    type: "line",
    name,
    showSymbol: false,
    smooth: false,
    lineStyle: { color, width: 1.2 },
    color,
    xAxisIndex: xi,
    yAxisIndex: yi,
    data: sm.map((d) => [d.timestamp, d[key]]),
    z: 1,
  });

  return [
    { ...customBase, data: opsData, xAxisIndex: 0, yAxisIndex: 0, name: "operators" },
    lineSeries("read_dram_bw_pct", 1, 1, "Read", "#2ca02c"),
    lineSeries("write_dram_bw_pct", 1, 1, "Write", "#ff7f0e"),
    lineSeries("total_dram_bw_pct", 1, 1, "Read + Write", "#292929"),
    {
      ...customBase,
      data: memAndKernels,
      xAxisIndex: 1,
      yAxisIndex: 3,
      name: "ops band 1",
    },
    lineSeries("sm_active_pct", 2, 2, "% SM Active", "#16259c"),
    lineSeries("sm_issue_pct", 2, 2, "% SM Issue", "#f5c800"),
    {
      ...customBase,
      data: memAndKernels,
      xAxisIndex: 2,
      yAxisIndex: 4,
      name: "ops band 2",
    },
  ];
}

function colorFor(d, type) {
  if (type === "operators") {
    // Shared registry: matches the query-plan view and honors per-partition
    // color overrides from query-plan.json (falls back to defaults otherwise).
    return colorForOperatorType(d.type);
  }
  if (type === "kernels") return KERNEL_COLOR;
  if (type === "memcpys") return MEMCPY_COLORS[d.copy_type] || "#7f7f7f";
  if (type === "memsets") return MEMSET_COLOR;
  if (type === "overheads") return OVERHEAD_COLOR;
  return "#999";
}

function itemFor(d, type, sel, ann, selectedKernelNames, preview) {
  const key = selectionKey(type, d.id);
  const isSelected = sel.has(key);

  // Preview is a transient hover overlay (e.g. from the roofline). While a
  // preview is active it takes visual precedence so the hovered kernel reads
  // in isolation — without disturbing the committed selection underneath.
  const previewActive = preview && preview.ids && preview.ids.size > 0;
  const isPreviewed =
    previewActive && preview.type === type && preview.ids.has(Number(d.id));

  const isSameName =
    type === "kernels" &&
    !isSelected &&
    !previewActive &&
    d.short_name != null &&
    selectedKernelNames.has(d.short_name);

  const baseOpacity = type === "operators" ? 1.0 : 0.7;

  // Tiered opacity:
  //   - while previewing: the previewed item pops, everything else dims hard,
  //     so hovering a bubble isolates that kernel on the timeline.
  //   - otherwise, selection-driven tiers:
  //       directly selected → full opacity (bright)
  //       same kernel name → partly visible (group)
  //       else with a selection active → dim
  //       no selection → base opacity
  let finalOpacity;
  if (previewActive) {
    finalOpacity = isPreviewed ? 1.0 : baseOpacity * 0.2;
  } else if (isSelected) {
    finalOpacity = 0.75;
  } else if (sel.size > 0 && isSameName) {
    finalOpacity = baseOpacity * 0.6;
  } else if (sel.size > 0) {
    finalOpacity = baseOpacity * 0.2;
  } else {
    finalOpacity = baseOpacity;
  }

  const style = {
    color: colorFor(d, type),
    opacity: finalOpacity,
  };
  if (isPreviewed) {
    // Dashed accent border distinguishes a transient hover-preview from a
    // committed selection's solid black border.
    style.borderColor = "#000";
    style.borderWidth = 2;
    style.borderType = "dashed";
  } else if (isSelected) {
    // Thick black border marks the selected set, however it was selected
    // (timeline click, operator click, or query Run).
    style.borderColor = "#000";
    style.borderWidth = 2;
  } else if (isSameName) {
    // Subtle border so same-name kernels read as a coherent group.
    style.borderColor = KERNEL_COLOR;
    style.borderWidth = 1;
  } else {
    style.borderColor = "transparent";
    style.borderWidth = 0;
  }

  // Annotation text. When the annotation carries a per-id `values` map (set by
  // the table from its query result), look the value up by row id — this is
  // what lets computed/derived columns (e.g. `ipc * 2 AS double_ipc`) annotate
  // even though they don't exist on the base parquet table. When there's no
  // map (annotation set without an id-bearing result), fall back to the base
  // column value on the row itself.
  let annotationText = null;
  if (ann.type === type && ann.column) {
    let raw;
    if (ann.values instanceof Map) {
      raw = ann.values.has(d.id) ? ann.values.get(d.id) : null;
    } else {
      raw = d[ann.column];
    }
    if (raw != null) {
      const entry = lookup(_columns, type, ann.column);
      annotationText = formatValue(raw, entry);
    }
  }

  return {
    value: [0, d.start, d.end, d, type, annotationText],
    itemStyle: style,
    name: itemDisplayName(d, type),
  };
}

function itemDisplayName(d, type) {
  if (type === "kernels") return d.short_name || "kernel";
  if (type === "memcpys") return `Memcpy [${d.copy_type ?? "?"}]`;
  if (type === "memsets") return "Memset";
  if (type === "operators") return `${d.type} [${d.operator_id ?? "?"}]`;
  if (type === "overheads") return `[Overhead] ${d.label ?? ""}`;
  return "?";
}

function makeRenderItem() {
  return function renderRect(params, api) {
    const start = api.coord([api.value(1), api.value(0)]);
    const end = api.coord([api.value(2), api.value(0)]);
    const height = api.size([0, 1])[1];
    const annotationText = api.value(5);

    const rectShape = window.echarts.graphic.clipRectByRect(
      {
        x: start[0],
        y: start[1] - height / 2,
        width: Math.max(end[0] - start[0], 1),
        height: height,
      },
      {
        x: params.coordSys.x,
        y: params.coordSys.y,
        width: params.coordSys.width,
        height: params.coordSys.height,
      },
    );

    if (!rectShape) return null;

    const children = [
      {
        type: "rect",
        transition: ["shape", "style"],
        shape: rectShape,
        style: api.style(),
      },
    ];

    // Render annotation text inside the block if it's wide enough.
    if (annotationText && rectShape.width >= 30) {
      children.push({
        type: "text",
        style: {
          x: rectShape.x + rectShape.width / 2,
          y: rectShape.y + rectShape.height / 2,
          text: annotationText,
          textAlign: "center",
          textVerticalAlign: "middle",
          fill: "#111",
          fontSize: 10,
          fontFamily:
            "ui-monospace, SFMono-Regular, Consolas, monospace",
        },
        // Clip the text to the rectangle so it doesn't bleed when zoomed.
        clipPath: {
          type: "rect",
          shape: rectShape,
        },
      });
    }

    return { type: "group", children };
  };
}

function tooltipFormatter(p) {
  // Item trigger: a single param for the hovered rect.
  if (p.seriesType === "custom" && p.data?.value) {
    const d = p.data.value[3];
    const type = p.data.value[4];
    const lines = [
      `<strong>${escapeHtml(p.data.name || itemDisplayName(d, type))}</strong>`,
    ];
    if (d.start != null && d.end != null) {
      const dur = d.end - d.start;
      let durStr = `Duration: ${formatNs(dur)}`;
      if (_data && _data.totalRuntime > 0) {
        const pct = (dur / _data.totalRuntime) * 100;
        durStr += ` · ${pct.toFixed(pct < 1 ? 2 : 1)}% of total`;
      }
      lines.push(durStr);
    }
    return lines.join("<br/>");
  }
  // Line series hover (bandwidth / SM activity).
  if (p.seriesType === "line" && Array.isArray(p.value)) {
    const ts = p.value[0];
    const val = p.value[1];
    const parts = [`t = ${formatNs(ts)}`];
    if (val != null) parts.push(`${p.seriesName}: ${Number(val).toFixed(1)}%`);
    return parts.join("<br/>");
  }
  return "";
}

function formatNs(ns) {
  if (ns == null) return "?";
  if (Math.abs(ns) >= 1_000_000_000) return `${(ns / 1_000_000_000).toFixed(3)} s`;
  if (Math.abs(ns) >= 1_000_000) return `${(ns / 1_000_000).toFixed(3)} ms`;
  if (Math.abs(ns) >= 1_000) return `${(ns / 1_000).toFixed(3)} us`;
  return `${ns.toFixed(1)} ns`;
}

function escapeHtml(s) {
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

function onBlockClick(params) {
  const v = params.data?.value;
  if (!v) return;
  const d = v[3];
  const type = v[4];
  if (!d || d.id == null || !type) return;

  // Clicking an item drops any active metric annotation entirely (numbers come
  // off the timeline, the Details panel leaves metric-summary mode). A query
  // Run sets the selection through a different path and is unaffected.
  clearAnnotation();

  const additive = params.event?.event?.shiftKey;
  const altDefault = params.event?.event?.altKey;

  if (type === "operators" && altDefault && !additive) {
    // Default click on operator: select operator + contained items.
    const contained = [];
    contained.push({ type: "operators", id: d.id });
    for (const childType of ["kernels", "memcpys", "memsets"]) {
      const arr = _data[childType] || [];
      for (const c of arr) {
        if (c.start >= d.start && c.start < d.end) {
          contained.push({ type: childType, id: c.id });
        }
      }
    }
    setSelection(contained);
    return;
  }

  if (type === "kernels" && altDefault) {
    // Alt-click on a kernel: select every kernel with the exact same name.
    // Match on long_name (the fully-qualified signature) when present, else
    // fall back to short_name. Done against the in-memory kernel rows the
    // timeline already holds — no query needed.
    const nameField = d.long_name != null ? "long_name" : "short_name";
    const target = d[nameField];
    const matches = [];
    for (const c of _data.kernels || []) {
      if (c[nameField] === target && c.id != null) {
        matches.push({ type: "kernels", id: c.id });
      }
    }
    // Fall back to just this kernel if the name was null/unmatched.
    setSelection(matches.length ? matches : [{ type: "kernels", id: d.id }]);
    return;
  }

  toggleSelection(type, d.id, additive);
}

function onStateChange(state, changed) {
  if (!_chart || !_data) return;
  // Re-render on changes that affect visual styles or annotation.
  if (
    changed.includes("selection") ||
    changed.includes("preview") ||
    changed.includes("annotation")
  ) {
    _chart.setOption({ series: buildSeries() });
  }
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  if (_chart) {
    _chart.dispose();
    _chart = null;
  }
  window.removeEventListener("resize", onResize);
  if (_container) _container.innerHTML = "";
  _container = null;
  _data = null;
}
