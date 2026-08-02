// Sidebar "Details" panel.
//
// Two stacked sections:
//   1. Metric summary (top) — shown when a column is annotated (alt-click on a
//      table header). For a NUMERIC metric: summary statistics computed in
//      DuckDB over the annotated tab's *current query* (so it honors WHERE
//      filters and computed/derived columns), unweighted always plus a weighted
//      section when a weight column is present. For a NON-NUMERIC (text) metric:
//      a distinct-value count, and a per-value breakdown when there are few
//      distinct values.
//   2. Selection details (below) — properties of the currently selected item(s):
//        0 -> hint about how to inspect / annotate.
//        1 -> key/value listing of the selected row.
//        N -> summary (counts per type).
//
// Weight column for the weighted section is resolved as:
//   metric_weight (easter egg, takes priority)  ->  ncu_cycles  ->  none.
// Both must be present in the query result to be usable.

import * as duckdb from "../duckdb.js";
import { getState, subscribe, parseSelectionKey, getSql } from "../state.js";
import { attachTooltip } from "../components/tooltip.js";
import { lookup, formatValue, formatNumberFull } from "../columns.js";

const TAB_TYPES = ["kernels", "memcpys", "memsets", "overheads", "operators"];

// Decimal places for numeric summary stats (median, mean, percentiles, …).
// Counts and exact integers are shown without trailing zeros regardless.
const STAT_DECIMALS = 3;

// For a text metric, show a per-value count breakdown only when the number of
// distinct (non-null) values is below this. Above it, just the distinct count.
const UNIQUE_BREAKDOWN_THRESHOLD = 10;

let _container = null;
let _statsEl = null; // metric summary section
let _selEl = null; // selection details section
let _columns = null;
let _unsubscribe = null;
let _selToken = 0; // guards async selection races
let _statsToken = 0; // guards async stats races

// Which content the user most recently invoked: "selection" (clicked an item)
// or "metric" (alt-clicked a column header). Last action wins for the panel.
let _focus = "selection";
let _lastAnnKey = null; // `${type}:${column}` of the last distinct annotation

export async function mount(container, { columns }) {
  _container = container;
  _columns = columns;
  container.className = "inspector-details";
  container.innerHTML = "";

  _statsEl = document.createElement("div");
  _statsEl.className = "metric-stats";
  _selEl = document.createElement("div");
  _selEl.className = "selection-details";
  container.appendChild(_statsEl);
  container.appendChild(_selEl);

  _unsubscribe = subscribe(onStateChange);
  _focus = "selection";
  const ann0 = getState().annotation;
  _lastAnnKey = ann0.column ? `${ann0.type}:${ann0.column}` : null;
  await Promise.all([renderMetricStats(), renderForState()]);
}

export function setColumns(columns) {
  _columns = columns;
  renderMetricStats();
  renderForState();
}

// Decide what the panel shows. Last action wins: a fresh annotation focuses the
// metric summary even while items are selected; selecting an item focuses the
// selection even while a metric is annotated. With no annotation, selection (or
// the empty hint) shows; with no selection, the annotation's summary shows.
function panelMode(state) {
  const ann = state.annotation;
  const annotationActive = !!(ann.column && TAB_TYPES.includes(ann.type));
  const selNonEmpty = state.selection.size > 0;
  if (annotationActive && (_focus === "metric" || !selNonEmpty)) return "metric";
  if (selNonEmpty) return "selection";
  return "empty";
}

// --- Selection details (lower section) ------------------------------------

async function renderForState() {
  if (!_selEl) return;
  const state = getState();
  // When the metric summary owns the panel, hide the selection section.
  if (panelMode(state) === "metric") {
    _selEl.innerHTML = "";
    return;
  }
  const sel = state.selection;
  const myToken = ++_selToken;

  if (sel.size === 0) {
    _selEl.innerHTML = `<div class="empty-state">Click the timeline or a table row to inspect an item.</div><div class="empty-state">Alt-click an operator to select all kernels within that operator.</div><div class="empty-state">Alt-click a table column header to show metric summary statistics.</div>`;
    return;
  }

  if (sel.size === 1) {
    const key = [...sel][0];
    const parsed = parseSelectionKey(key);
    if (!parsed) {
      _selEl.innerHTML = "";
      return;
    }
    let row = null;
    try {
      const r = await duckdb.query(`SELECT * FROM ${parsed.type} WHERE id = ${parsed.id} LIMIT 1`);
      row = r.rows[0] || null;
    } catch (err) {
      console.warn("details: row lookup failed:", err);
    }
    if (myToken !== _selToken) return; // a newer render started, abandon
    if (!row) {
      _selEl.innerHTML = `<div class="empty-state">Selected item not found.</div>`;
      return;
    }
    renderSingle(parsed.type, row);
    return;
  }

  // Multi-selection summary
  const counts = {};
  for (const key of sel) {
    const p = parseSelectionKey(key);
    if (!p) continue;
    counts[p.type] = (counts[p.type] || 0) + 1;
  }
  const parts = [`<h3>${sel.size} items selected</h3>`];
  parts.push("<ul class='details-counts'>");
  for (const [t, n] of Object.entries(counts)) {
    parts.push(`<li><strong>${t}</strong>: ${n}</li>`);
  }
  parts.push("</ul>");
  _selEl.innerHTML = parts.join("");
}

function renderSingle(type, row) {
  _selEl.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "details-box";

  const header = document.createElement("h3");
  header.textContent = displayName(type, row);
  wrap.appendChild(header);

  const sub = document.createElement("div");
  sub.className = "details-sub";
  sub.textContent = `${type} · id=${row.id}`;
  wrap.appendChild(sub);

  const props = document.createElement("div");
  props.className = "details-props";

  const skipKeys = new Set(["id"]);
  const entries = Object.entries(row).filter(([k]) => !skipKeys.has(k));

  for (const [k, v] of entries) {
    const propRow = document.createElement("div");
    propRow.className = "property-row";

    const keyEl = document.createElement("span");
    keyEl.className = "property-key";
    keyEl.textContent = k;
    attachTooltip(keyEl, () => lookup(_columns, type, k));
    propRow.appendChild(keyEl);

    const valEl = document.createElement("span");
    valEl.className = "property-value";
    const entry = lookup(_columns, type, k);
    valEl.textContent = formatValue(v, entry);
    propRow.appendChild(valEl);

    props.appendChild(propRow);
  }
  wrap.appendChild(props);
  _selEl.appendChild(wrap);
}

function displayName(type, row) {
  if (type === "kernels") return row.short_name || `kernel ${row.id}`;
  if (type === "memcpys") return `Memcpy [${row.copy_type ?? "?"}]`;
  if (type === "memsets") return "Memset";
  if (type === "operators") return `${row.type ?? "operator"} [${row.operator_id ?? row.id}]`;
  if (type === "overheads") return `Overhead: ${row.label ?? ""}`;
  return `${type} ${row.id}`;
}

// --- Metric summary (upper section) ---------------------------------------

async function renderMetricStats() {
  if (!_statsEl) return;
  const myToken = ++_statsToken;
  const state = getState();
  const ann = state.annotation;

  // Show the metric summary only when it owns the panel (see panelMode). The
  // annotation stays active either way — numbers keep drawing on the timeline.
  if (panelMode(state) !== "metric") {
    _statsEl.innerHTML = "";
    return;
  }

  const metric = ann.column;
  const table = ann.type;
  const sub = `(${stripTrailingTerminators(getSql(table))}) _sub`;

  _statsEl.innerHTML = statsShell(metric, `<div class="empty-state">Computing…</div>`);

  // Probe the result schema: confirm the metric is present (e.g. after the
  // query was edited), learn its type, and pick a weight column.
  let schema;
  try {
    const probe = await duckdb.query(`SELECT * FROM ${sub} LIMIT 0`);
    schema = probe.schema;
  } catch (err) {
    if (myToken !== _statsToken) return;
    _statsEl.innerHTML = statsShell(
      metric,
      `<div class="metric-stats-error">Could not compute stats: ${escapeHtml(err?.message || String(err))}</div>`,
    );
    return;
  }
  if (myToken !== _statsToken) return;

  const metricCol = schema.find((c) => c.name === metric);
  if (!metricCol) {
    _statsEl.innerHTML = ""; // column not in current result
    return;
  }

  if (isNumericType(metricCol.type)) {
    const names = schema.map((c) => c.name);
    const weightCol = names.includes("metric_weight")
      ? "metric_weight"
      : names.includes("ncu_cycles")
        ? "ncu_cycles"
        : null;
    const isMetricFloat = isFloatType(metricCol.type);
    const wCol = weightCol ? schema.find((c) => c.name === weightCol) : null;
    const isWeightFloat = wCol ? isFloatType(wCol.type) : false;
    await renderNumericStats(metric, table, sub, { weightCol, isMetricFloat, isWeightFloat }, myToken);
  } else {
    await renderTextStats(metric, table, sub, myToken);
  }
}

async function renderNumericStats(metric, table, sub, opts, myToken) {
  const { weightCol, isMetricFloat, isWeightFloat } = opts;
  const M = quoteIdent(metric);

  // Non-finite guard. DuckDB orders NaN as larger than everything, so a user's
  // `WHERE x > 0` does NOT drop NaN/∞ rows — and once a NaN reaches sum()/avg()
  // the whole aggregate becomes NaN. We therefore restrict the stats to finite,
  // non-null values (only meaningful for float types; ints/decimals can't be
  // NaN, and isfinite() is skipped for them). A separate quality query counts
  // what was excluded so we can warn about it.
  const finiteM = isMetricFloat ? `${M} IS NOT NULL AND isfinite(${M})` : `${M} IS NOT NULL`;
  const finiteW = (W) =>
    isWeightFloat ? `${W} IS NOT NULL AND isfinite(${W})` : `${W} IS NOT NULL`;

  const qualitySql = `
    SELECT
      count(*)                            AS total,
      count(${M})                         AS n_nonnull,
      count(*) FILTER (WHERE ${finiteM})  AS n_finite
    FROM ${sub}`;

  // Unweighted aggregate. geomean is guarded so ln() never sees a non-positive
  // value; we separately count non-positives and render N/A when any exist.
  const unweightedSql = `
    SELECT
      count(${M})                                          AS n,
      count(*) FILTER (WHERE ${M} <= 0)                    AS nonpos,
      sum(${M})                                            AS s,
      avg(${M})                                            AS mean,
      stddev_pop(${M})                                     AS stddev,
      exp(avg(ln(CASE WHEN ${M} > 0 THEN ${M} END)))       AS geomean,
      min(${M})                                            AS mn,
      quantile_cont(${M}, 0.10)                            AS p10,
      quantile_cont(${M}, 0.25)                            AS p25,
      quantile_cont(${M}, 0.50)                            AS p50,
      quantile_cont(${M}, 0.75)                            AS p75,
      quantile_cont(${M}, 0.90)                            AS p90,
      quantile_cont(${M}, 1.00)                            AS p100
    FROM ${sub}
    WHERE ${finiteM}`;

  const tasks = [duckdb.query(qualitySql), duckdb.query(unweightedSql)];
  if (weightCol) {
    const W = quoteIdent(weightCol);
    tasks.push(
      duckdb.query(`
        SELECT
          sum(${M} * ${W}) / nullif(sum(${W}), 0)                                       AS wmean,
          exp(sum(${W} * ln(CASE WHEN ${M} > 0 THEN ${M} END)) / nullif(sum(${W}), 0))  AS wgeomean,
          count(*) FILTER (WHERE ${M} <= 0)                                             AS nonpos
        FROM ${sub}
        WHERE ${finiteM} AND ${finiteW(W)}`),
      duckdb.query(`
        WITH base AS (
          SELECT ${M} AS m, ${W} AS w
          FROM ${sub}
          WHERE ${finiteM} AND ${finiteW(W)} AND ${W} > 0
        ),
        ord AS (
          SELECT m,
                 sum(w) OVER (ORDER BY m) AS cum,
                 sum(w) OVER ()           AS total
          FROM base
        )
        SELECT min(m) AS wmedian FROM ord WHERE cum >= 0.5 * total`),
    );
  }

  let results;
  try {
    results = await Promise.all(tasks);
  } catch (err) {
    if (myToken !== _statsToken) return;
    _statsEl.innerHTML = statsShell(
      metric,
      `<div class="metric-stats-error">Could not compute stats: ${escapeHtml(err?.message || String(err))}</div>`,
    );
    return;
  }
  if (myToken !== _statsToken) return;

  const q = results[0].rows[0] || {};
  const total = Number(q.total ?? 0);
  const nNonnull = Number(q.n_nonnull ?? 0);
  const nFinite = Number(q.n_finite ?? 0);
  const nulls = total - nNonnull;
  const nonfinite = nNonnull - nFinite; // NaN / ∞
  const dataWarning = buildDataWarning(nulls, nonfinite);

  if (!nFinite) {
    _statsEl.innerHTML = "";
    const box = newBox(metric, table);
    if (dataWarning) box.appendChild(warningEl(dataWarning));
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No finite, non-null values for this metric in the current result.";
    box.appendChild(empty);
    _statsEl.appendChild(box);
    return;
  }

  const u = results[1].rows[0] || {};
  const uNonpos = Number(u.nonpos ?? 0);
  const geoNA = !(statValid(u.geomean) && uNonpos === 0);
  const unweighted = [
    ["count", fmtStat(u.n)],
    ["sum", fmtStat(u.s)],
    ["mean", fmtStat(u.mean)],
    ["stddev", fmtStat(u.stddev)],
    ["median", fmtStat(u.p50)],
    ["geomean", geoNA ? "N/A" : fmtStat(u.geomean)],
    ["min", fmtStat(u.mn)],
    ["10%", fmtStat(u.p10)],
    ["25%", fmtStat(u.p25)],
    ["50%", fmtStat(u.p50)],
    ["75%", fmtStat(u.p75)],
    ["90%", fmtStat(u.p90)],
    ["max", fmtStat(u.p100)],
  ];

  let weighted = null;
  if (weightCol) {
    const w = results[2].rows[0] || {};
    const wmed = results[3].rows[0] || {};
    const wNonpos = Number(w.nonpos ?? 0);
    const wGeoNA = !(statValid(w.wgeomean) && wNonpos === 0);
    weighted = {
      weightCol,
      nonpos: wNonpos,
      geoNA: wGeoNA,
      rows: [
        ["weighted mean", fmtStat(w.wmean)],
        ["weighted geomean", wGeoNA ? "N/A" : fmtStat(w.wgeomean)],
        ["weighted median", fmtStat(wmed.wmedian)],
      ],
    };
  }

  renderNumericDom(metric, table, { unweighted, uNonpos, geoNA, dataWarning }, weighted);
}

function renderNumericDom(metric, table, u, weighted) {
  _statsEl.innerHTML = "";
  const box = newBox(metric, table);

  // Data-quality warning first — it affects every stat below it.
  if (u.dataWarning) box.appendChild(warningEl(u.dataWarning));

  box.appendChild(sectionLabel("Unweighted"));
  box.appendChild(propsBlock(u.unweighted));
  if (u.geoNA) box.appendChild(geomeanWarning(u.uNonpos));

  if (weighted) {
    const label = sectionLabel("Weighted on ");
    const wc = document.createElement("code");
    wc.textContent = weighted.weightCol;
    label.appendChild(wc);
    box.appendChild(label);
    box.appendChild(propsBlock(weighted.rows));
    if (weighted.geoNA) box.appendChild(geomeanWarning(weighted.nonpos));
  }

  const note = document.createElement("div");
  note.className = "metric-stats-note";
  note.innerHTML =
    "Tip: add a <code>metric_weight</code> column to your query result to weight on it instead — it takes priority over <code>ncu_cycles</code>.";
  box.appendChild(note);

  _statsEl.appendChild(box);
}

async function renderTextStats(metric, table, sub, myToken) {
  const M = quoteIdent(metric);

  let agg;
  try {
    agg = await duckdb.query(
      `SELECT count(*) AS total, count(${M}) AS n, count(DISTINCT ${M}) AS n_unique FROM ${sub}`,
    );
  } catch (err) {
    if (myToken !== _statsToken) return;
    _statsEl.innerHTML = statsShell(
      metric,
      `<div class="metric-stats-error">Could not compute stats: ${escapeHtml(err?.message || String(err))}</div>`,
    );
    return;
  }
  if (myToken !== _statsToken) return;

  const a = agg.rows[0] || {};
  const total = Number(a.total ?? 0);
  const n = Number(a.n ?? 0);
  const nUnique = Number(a.n_unique ?? 0);
  const nulls = total - n;

  let breakdown = null;
  if (nUnique > 0 && nUnique < UNIQUE_BREAKDOWN_THRESHOLD) {
    try {
      const b = await duckdb.query(
        `SELECT ${M} AS val, count(*) AS c FROM ${sub} WHERE ${M} IS NOT NULL GROUP BY ${M} ORDER BY c DESC, val ASC`,
      );
      if (myToken !== _statsToken) return;
      breakdown = b.rows;
    } catch (err) {
      console.warn("details: value breakdown failed:", err);
    }
  }

  renderTextDom(metric, table, { n, nUnique, nulls }, breakdown);
}

function renderTextDom(metric, table, info, breakdown) {
  _statsEl.innerHTML = "";
  const box = newBox(metric, table);

  box.appendChild(sectionLabel("Text column"));
  const summaryRows = [
    ["unique values", fmtStat(info.nUnique)],
    ["count", fmtStat(info.n)],
  ];
  if (info.nulls > 0) summaryRows.push(["null", fmtStat(info.nulls)]);
  box.appendChild(propsBlock(summaryRows));

  if (breakdown) {
    box.appendChild(sectionLabel("Value counts"));
    const rows = breakdown.map((r) => [r.val == null ? "∅" : String(r.val), fmtStat(r.c)]);
    box.appendChild(propsBlock(rows, { valueCount: true }));
  } else if (info.nUnique >= UNIQUE_BREAKDOWN_THRESHOLD) {
    const note = document.createElement("div");
    note.className = "metric-stats-note";
    note.textContent = `${formatNumberFull(info.nUnique)} distinct values — per-value breakdown hidden (shown when under ${UNIQUE_BREAKDOWN_THRESHOLD}).`;
    box.appendChild(note);
  }

  _statsEl.appendChild(box);
}

// --- small DOM builders ----------------------------------------------------

// A fresh stats box with the standard heading + metric name (with tooltip and
// optional unit). Returned for the caller to append sections into.
function newBox(metric, table) {
  const box = document.createElement("div");
  box.className = "metric-stats-box";

  const h = document.createElement("h3");
  h.textContent = "Metric summary";
  box.appendChild(h);

  const nameRow = document.createElement("div");
  nameRow.className = "metric-stats-name";
  const code = document.createElement("code");
  code.textContent = metric;
  attachTooltip(code, () => lookup(_columns, table, metric));
  nameRow.appendChild(code);
  const entry = lookup(_columns, table, metric);
  if (entry?.unit) {
    const unit = document.createElement("span");
    unit.className = "metric-stats-unit";
    unit.textContent = entry.unit;
    nameRow.appendChild(unit);
  }
  box.appendChild(nameRow);
  return box;
}

function sectionLabel(text) {
  const el = document.createElement("div");
  el.className = "metric-stats-section-label";
  el.textContent = text;
  return el;
}

function propsBlock(rows, { valueCount = false } = {}) {
  const props = document.createElement("div");
  props.className = "details-props";
  for (const [k, v] of rows) {
    const row = document.createElement("div");
    row.className = valueCount ? "property-row value-count" : "property-row";
    const keyEl = document.createElement("span");
    keyEl.className = "property-key";
    keyEl.textContent = k;
    if (valueCount) keyEl.title = k; // full value on hover when truncated
    const valEl = document.createElement("span");
    valEl.className = "property-value";
    valEl.textContent = v;
    row.append(keyEl, valEl);
    props.appendChild(row);
  }
  return props;
}

// Amber warning line. Text only — the ⚠ glyph is added by CSS (::before).
function warningEl(text) {
  const div = document.createElement("div");
  div.className = "metric-stats-warning";
  div.textContent = text;
  return div;
}

// Compose the data-quality warning for excluded null / non-finite values, or
// null when there's nothing to warn about.
function buildDataWarning(nulls, nonfinite) {
  const parts = [];
  if (nulls > 0) parts.push(`${formatNumberFull(nulls)} null`);
  if (nonfinite > 0) parts.push(`${formatNumberFull(nonfinite)} NaN/∞`);
  if (!parts.length) return null;
  return `${parts.join(" and ")} value(s) excluded from these statistics — the query result does not filter them out.`;
}

function geomeanWarning(nonpos) {
  const n = Number(nonpos ?? 0);
  return warningEl(
    n > 0
      ? `Geomean is N/A — ${formatNumberFull(n)} value(s) are zero or negative.`
      : `Geomean is N/A — the metric contains zero, negative, or null values.`,
  );
}

// Loading / error shell that keeps the metric name visible.
function statsShell(metric, innerHtml) {
  return (
    `<div class="metric-stats-box"><h3>Metric summary</h3>` +
    `<div class="metric-stats-name"><code>${escapeHtml(metric)}</code></div>` +
    innerHtml +
    `</div>`
  );
}

// Round a numeric stat to STAT_DECIMALS, then format it in full (comma-grouped,
// no scientific notation). Integers/counts come back without trailing zeros.
function fmtStat(v) {
  if (v == null) return "—";
  if (typeof v === "bigint") return formatNumberFull(v);
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  return formatNumberFull(Number(v.toFixed(STAT_DECIMALS)));
}

function statValid(v) {
  return v != null && (typeof v !== "number" || Number.isFinite(v));
}

// Match DuckDB/Arrow numeric type names (Int*, Float*, Decimal*, etc.).
function isNumericType(t) {
  return /int|float|double|decimal|real|numeric|hugeint/i.test(String(t));
}

// Floating types only (these are the ones that can carry NaN / ∞). Decimals
// and integers are exact and never need the finite filter.
function isFloatType(t) {
  return /float|double|real/i.test(String(t));
}

function quoteIdent(name) {
  return `"${String(name).replace(/"/g, '""')}"`;
}

// Strip a trailing statement terminator so the SQL can be wrapped as a
// subquery: `(<sql>) _sub`.
function stripTrailingTerminators(sql) {
  return String(sql).replace(/;\s*$/, "").trim();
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

function onStateChange(state, changed) {
  // Track which content the user invoked most recently (last action wins).
  if (changed.includes("annotation")) {
    const ann = state.annotation;
    const key = ann.column ? `${ann.type}:${ann.column}` : null;
    if (key && key !== _lastAnnKey)
      _focus = "metric"; // a genuinely new annotation (not a value-map refresh)
    else if (!key) _focus = "selection"; // annotation cleared
    _lastAnnKey = key;
  }
  if (changed.includes("selection") && state.selection.size > 0) {
    _focus = "selection";
  }

  // Either change can flip which section owns the panel, so refresh both.
  if (changed.includes("selection") || changed.includes("annotation")) {
    renderForState();
    renderMetricStats();
  }
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  _unsubscribe = null;
  _container = null;
  _statsEl = null;
  _selEl = null;
}
