// Overview-page SF x Query matrix (one per config).
//
// Renders a table of cells colored by status. Reads summary.json (one fetch
// per dataset, cached across the per-config sections) which contains all
// (config, sf, query) -> {query_time, status} entries. Clicking a valid cell
// navigates (via the router) to the inspector.
//
// Status model (collapsed at render time):
//   - valid   -> green/diverging color scale + a number.
//   - missing -> gray, distinct (a cell that was never run).
//   - crashed -> dark neutral, white "x" icon. ALL non-valid, non-missing
//                statuses (incorrect, dependency_crash, crashed, unknown)
//                collapse to this single "crashed" bucket.
//
// Color scales (see cellColor() for the details), in OKLCH so the red and green
// arms have matched *perceived* range (HSL green looks much brighter than HSL
// red at equal lightness; OKLCH fixes that):
//   - Execution time: PER-CONFIG, logarithmic over the config's own valid cells.
//     Blue, no red. Faster = lighter. Log spacing keeps the slow-query tail
//     from flattening the fast end.
//   - Speedup: diverging, anchored at parity. 1.00x = white, green faster, red
//     slower. Each arm is normalized against the matrix's own extent so the
//     color spread fills the data range exactly. The cell color is computed
//     from the *rounded displayed* value, so anything printing "1.00x" is
//     exactly white (text and color never disagree).
//
// Aggregates (when showTotals): a margin column (per-SF-row) and margin row
// (per-query) of aggregates, plus a grand total. Sum in time mode, geometric
// mean in speedup mode. Missing + crashed cells are skipped (not treated as 0
// or 1). The grand total is also returned to the caller so it can headline the
// matrix title even with totals toggled off.
//
// Perf: on mousedown over a valid cell we PREFETCH that partition into the
// DuckDB hot set (fire-and-forget). mousedown fires ~100ms before the click
// navigation, and prefetch is deduped + LRU-managed in duckdb.js.

import { datasetPath } from "../manifest.js";
import { prefetchPartition } from "../duckdb.js";

// Render buckets. Anything not valid/missing collapses to crashed.
function bucket(status) {
  if (status === "valid") return "valid";
  if (status === "missing") return "missing";
  return "crashed";
}

const STATUS_CLASS = {
  valid: "status-valid",
  crashed: "status-crashed",
  missing: "status-missing",
};
const STATUS_ICON = {
  valid: "",
  crashed: "✗",
  missing: "·",
};
const STATUS_LABEL = {
  valid: "valid",
  crashed: "crashed",
  missing: "no data",
};

// summary.json is the same file for every per-config matrix in a dataset.
// Cache it so stacking N matrices doesn't issue N identical fetches.
const _summaryCache = new Map(); // datasetId -> Promise<summary[]>

function loadSummary(datasetId) {
  if (_summaryCache.has(datasetId)) return _summaryCache.get(datasetId);
  const url = `${datasetPath(datasetId)}/summary.json`;
  const promise = fetch(url).then((res) => {
    if (!res.ok) throw new Error(`summary.json: ${res.status}`);
    return res.json();
  });
  promise.catch(() => _summaryCache.delete(datasetId));
  _summaryCache.set(datasetId, promise);
  return promise;
}

/**
 * mountMatrix(container, {
 *   dataset, config, mode: "time"|"speedup", referenceConfig, router,
 *   showTotals: bool,
 * }) -> { grandTotal: string|null }
 *
 * Returns the formatted grand-total string (for the title headline), or null
 * when there's nothing to aggregate (e.g. the reference config's own matrix,
 * or no valid cells).
 *
 * `dataset` is the dataset object (not just the id) — same shape as before.
 */
export async function mountMatrix(
  container,
  { dataset, config, mode, referenceConfig, router, showTotals = false },
) {
  container.innerHTML = "";
  container.className = "matrix-wrap";

  let summary;
  try {
    summary = await loadSummary(dataset.id);
  } catch (err) {
    const msg = document.createElement("div");
    msg.className = "matrix-error";
    msg.textContent = `Failed to load summary.json for ${dataset.id}: ${err.message}`;
    container.appendChild(msg);
    return { grandTotal: null };
  }

  // summary.json entries are { config, sf, query, query_time, status }.
  const byKey = new Map();
  for (const e of summary) byKey.set(`${e.config}/${e.sf}/${e.query}`, e);
  const getEntry = (c, sf, q) => byKey.get(`${c}/${sf}/${q}`) || null;

  const isSpeedup = mode === "speedup" && referenceConfig != null;
  const isReferenceItself = isSpeedup && config === referenceConfig;

  // Value used for color + aggregation. null when not aggregatable.
  const cellValue = (entry) => {
    if (!entry || entry.status !== "valid") return null;
    if (isSpeedup) {
      if (config === referenceConfig) return null; // reference vs itself -> "—"
      const ref = getEntry(referenceConfig, entry.sf, entry.query);
      if (ref && ref.status === "valid" && ref.query_time > 0) {
        return entry.query_time > 0 ? ref.query_time / entry.query_time : null;
      }
      return null;
    }
    return entry.query_time;
  };

  // Per-config min/max over this config's own valid cells — used only by the
  // execution-time (log) color scale. Speedup is parity-anchored.
  const allValid = summary
    .filter((e) => e.config === config && e.status === "valid")
    .map((e) => cellValue(e))
    .filter((v) => v != null);
  const minV = Math.min(...allValid, Infinity);
  const maxV = Math.max(...allValid, -Infinity);

  let speedupExtent = null;
  if (isSpeedup && !isReferenceItself) {
    let up = 0, down = 0;
    for (const v of allValid) {
      const lg = Math.log(Number(v.toFixed(2)));
      if (lg > up) up = lg;
      else if (-lg > down) down = -lg;
    }
    speedupExtent = { up, down };
  }

  // Aggregation: sum (time) or geomean (speedup) over a list of values.
  const aggregate = (vals) => {
    const xs = vals.filter((v) => v != null && isFinite(v));
    if (xs.length === 0) return null;
    if (isSpeedup) {
      const logSum = xs.reduce((a, v) => a + Math.log(v), 0);
      return Math.exp(logSum / xs.length);
    }
    return xs.reduce((a, v) => a + v, 0);
  };
  const formatAgg = (v) => {
    if (v == null) return "—";
    return isSpeedup ? `${v.toFixed(2)}×` : formatQueryTime(v);
  };

  // Detect whether any non-valid cell exists in THIS matrix (drives legend).
  const presentStatuses = new Set();

  const table = document.createElement("table");
  table.className = "matrix";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.className = "matrix-corner";
  corner.textContent = "SF \\ Q";
  headRow.appendChild(corner);
  for (const q of dataset.queries) {
    const th = document.createElement("th");
    th.textContent = `Q${q}`;
    headRow.appendChild(th);
  }
  if (showTotals && !isReferenceItself) {
    const totHead = document.createElement("th");
    totHead.className = "matrix-total-head";
    totHead.textContent = isSpeedup ? "Geometric Mean" : "Sum";
    headRow.appendChild(totHead);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  // Accumulators for column (per-query) aggregates and the grand total.
  const colVals = new Map(dataset.queries.map((q) => [q, []]));
  const allCellVals = [];

  const tbody = document.createElement("tbody");
  for (const sf of dataset.scale_factors) {
    const tr = document.createElement("tr");
    const sfTh = document.createElement("th");
    sfTh.className = "matrix-sf";
    sfTh.textContent = `SF${sf}`;
    tr.appendChild(sfTh);

    const rowVals = [];

    for (const q of dataset.queries) {
      const entry = getEntry(config, sf, q);
      const td = document.createElement("td");
      td.className = "matrix-cell";
      const b = bucket(entry?.status || "missing");
      presentStatuses.add(b);
      td.classList.add(STATUS_CLASS[b]);

      const v = cellValue(entry);
      if (b === "valid" && v != null) {
        rowVals.push(v);
        colVals.get(q).push(v);
        allCellVals.push(v);
        const bg = cellColor(v, { isSpeedup, minV, maxV, speedupExtent });
        if (bg) td.style.background = bg;
      }

      const icon = document.createElement("span");
      icon.className = "matrix-icon";
      icon.textContent = STATUS_ICON[b];
      td.appendChild(icon);

      const val = document.createElement("span");
      val.className = "matrix-value";
      if (b === "valid") {
        if (isReferenceItself) val.textContent = "—";
        else if (isSpeedup) val.textContent = v != null ? `${v.toFixed(2)}×` : "";
        else val.textContent = v != null ? formatQueryTime(v) : "";
      } else {
        val.textContent = "";
      }
      td.appendChild(val);

      const tipParts = [`${config.toUpperCase()} · SF${sf} · Q${q}`, STATUS_LABEL[b]];
      if (entry?.query_time != null) tipParts.push(`time: ${formatQueryTime(entry.query_time)}`);
      if (isSpeedup && !isReferenceItself && v != null) {
        tipParts.push(`speedup vs ${referenceConfig.toUpperCase()}: ${v.toFixed(2)}×`);
      }
      td.title = tipParts.join("\n");

      if (b === "valid") {
        td.tabIndex = 0;
        td.role = "link";
        const go = () =>
          router.navigate("inspector", { dataset: dataset.id, config, sf, query: q });
        td.addEventListener("mousedown", () => prefetchPartition(dataset.id, config, sf, q));
        td.addEventListener("click", go);
        td.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            prefetchPartition(dataset.id, config, sf, q);
            go();
          }
        });
        td.classList.add("matrix-clickable");
      }

      tr.appendChild(td);
    }

    // Per-SF-row margin aggregate.
    if (showTotals && !isReferenceItself) {
      const aggTd = document.createElement("td");
      aggTd.className = "matrix-cell matrix-agg";
      aggTd.textContent = formatAgg(aggregate(rowVals));
      tr.appendChild(aggTd);
    }

    tbody.appendChild(tr);
  }

  // Per-query margin row + grand total.
  if (showTotals && !isReferenceItself) {
    const aggRow = document.createElement("tr");
    aggRow.className = "matrix-agg-row";
    const lbl = document.createElement("th");
    lbl.className = "matrix-sf matrix-agg";
    lbl.textContent = isSpeedup ? "Geometric Mean" : "Sum";
    aggRow.appendChild(lbl);
    for (const q of dataset.queries) {
      const aggTd = document.createElement("td");
      aggTd.className = "matrix-cell matrix-agg";
      aggTd.textContent = formatAgg(aggregate(colVals.get(q)));
      aggRow.appendChild(aggTd);
    }
    const grandTd = document.createElement("td");
    grandTd.className = "matrix-cell matrix-agg matrix-agg-grand";
    grandTd.textContent = formatAgg(aggregate(allCellVals));
    aggRow.appendChild(grandTd);
    tbody.appendChild(aggRow);
  }

  table.appendChild(tbody);

  const scroller = document.createElement("div");
  scroller.className = "matrix-scroll";
  scroller.appendChild(table);
  container.appendChild(scroller);

  // Legend: only if this matrix has any non-valid cell; only the statuses
  // actually present.
  const nonValid = [...presentStatuses].filter((s) => s !== "valid");
  if (nonValid.length > 0) {
    const legend = document.createElement("div");
    legend.className = "matrix-legend";
    for (const s of ["valid", "crashed", "missing"]) {
      if (!presentStatuses.has(s)) continue;
      const item = document.createElement("span");
      item.className = `matrix-legend-item ${STATUS_CLASS[s]}`;
      item.innerHTML = `<span class="matrix-icon">${STATUS_ICON[s]}</span> ${STATUS_LABEL[s]}`;
      legend.appendChild(item);
    }
    container.appendChild(legend);
  }

  const grand = isReferenceItself ? null : aggregate(allCellVals);
  return { grandTotal: grand == null ? null : formatAgg(grand) };
}

// ---------------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------------

const SPEEDUP_GAMMA = 1.0; // >1 boosts mid-range contrast; 1.0 = linear-in-log

// OKLCH endpoints. White at parity (L~0.985, C~0). Full color at fullL.
// Green = faster, red = slower (speedup); blue = execution time.
const COLOR = {
  parityL: 0.985,
  fullL: 0.66,
  green: { h: 150, c: 0.135 },
  red: { h: 25, c: 0.13 },
  blue: { h: 255, c: 0.13 },
};

function oklch(l, c, h) {
  return `oklch(${l.toFixed(4)} ${c.toFixed(4)} ${h})`;
}

// Map a normalized intensity t in [0,1] onto an OKLCH arm (parity -> full color).
function ramp(t, arm) {
  const k = Math.pow(Math.min(Math.max(t, 0), 1), SPEEDUP_GAMMA);
  const l = COLOR.parityL + (COLOR.fullL - COLOR.parityL) * k;
  const c = arm.c * k;
  return oklch(l, c, arm.h);
}

// cellColor:
//   time mode    -> needs { minV, maxV } (the per-config value extent)
//   speedup mode -> needs { speedupExtent: { up, down } }, where up/down are the
//                   max |ln(speedup)| on the faster (>1) and slower (<1) sides.
//                   Each side is normalized against its own extent so the color
//                   spread fills the range exactly like the time scale does —
//                   no fixed-octave clamp. Parity is always white.
function cellColor(v, { isSpeedup, minV, maxV, speedupExtent }) {
  if (v == null || !(v > 0)) return null;

  if (isSpeedup) {
    // Color follows the ROUNDED displayed value so "1.00×" is exactly white.
    const shown = Number(v.toFixed(2));
    const lg = Math.log(shown); // 0 => parity => white
    if (lg === 0 || !speedupExtent) return oklch(COLOR.parityL, 0, COLOR.green.h);
    if (lg > 0) {
      const ext = speedupExtent.up;
      return ext > 0 ? ramp(lg / ext, COLOR.green) : oklch(COLOR.parityL, 0, COLOR.green.h);
    }
    const ext = speedupExtent.down;
    return ext > 0 ? ramp(-lg / ext, COLOR.red) : oklch(COLOR.parityL, 0, COLOR.red.h);
  }

  // Execution time: log scale, blue, normalized over the value extent.
  if (!(isFinite(minV) && isFinite(maxV) && maxV > minV)) return null;
  const lo = Math.log(minV);
  const hi = Math.log(maxV);
  const t = 1 - (Math.log(v) - lo) / (hi - lo); // 1 fastest, 0 slowest
  const l = COLOR.fullL + (COLOR.parityL - COLOR.fullL) * t; // fastest=light
  const c = COLOR.blue.c * (1 - t); // fastest=pale, slowest=vivid
  return oklch(l, c, COLOR.blue.h);
}

function formatQueryTime(time) {
	const us = time * 1000;
  const us_in_ms = 1000;
  const us_in_s = 1000 * 1000;
  if (us < us_in_ms) return `${us.toFixed(0)} µs`;
  if (us < us_in_ms * 1000) return `${(us / us_in_ms).toFixed(1)} ms`;
  return `${(us / us_in_s).toFixed(1)} s`;
}
