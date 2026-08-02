// Per-kernel-name aggregation view.
//
// Pre-aggregated SELECT short_name, COUNT(*), SUM(duration), AVG(duration), ...
// FROM kernels GROUP BY short_name ORDER BY total DESC.
//
// Selection-aware: if kernels are selected, aggregate only those; if none are
// selected, aggregate all kernels. Re-aggregates when the selection changes.
//
// Clicking a row selects all kernels with that name (within the current
// aggregation scope).

import * as duckdb from "../duckdb.js";
import { getState, subscribe, setSelection, parseSelectionKey } from "../state.js";

let _container = null;
let _unsubscribe = null;

export async function mount(container) {
  _container = container;
  container.innerHTML = "";
  container.className = "kernel-agg";
  _unsubscribe = subscribe(onStateChange);
  await reload();
}

function onStateChange(state, changed) {
  // Re-aggregate when the selection changes (the scope of the aggregation
  // depends on it). Ignore preview — that's a transient hover overlay.
  if (changed.includes("selection")) reload();
}

// Kernel ids in the current selection (empty array → aggregate all kernels).
function selectedKernelIds() {
  const ids = [];
  for (const key of getState().selection) {
    const parsed = parseSelectionKey(key);
    if (parsed && parsed.type === "kernels" && Number.isFinite(parsed.id)) {
      ids.push(parsed.id);
    }
  }
  return ids;
}

// Build a WHERE clause restricting to the selected ids, or "" for all.
function scopeClause(ids) {
  if (ids.length === 0) return "";
  // ids are numbers parsed from selection keys — safe to inline.
  return `WHERE id IN (${ids.join(", ")})`;
}

export async function reload() {
  if (!_container) return;
  _container.innerHTML = "";

  const ids = selectedKernelIds();
  const where = scopeClause(ids);

  let rows;
  try {
    const r = await duckdb.query(`
      SELECT
        ROUND(100.0 * SUM("end" - "start") / SUM(SUM("end" - "start")) OVER (), 1) AS pct,
        COUNT(*) AS n,
        short_name,
        SUM("end" - "start") AS total_cycles,
        AVG("end" - "start") AS avg_cycles,
        MIN("end" - "start") AS min_cycles,
        MAX("end" - "start") AS max_cycles
      FROM kernels
      ${where}
      GROUP BY short_name
      ORDER BY total_cycles DESC
    `);
    rows = r.rows;
  } catch (err) {
    _container.textContent = `Query failed: ${err.message}`;
    return;
  }

  // Small scope note so it's clear whether you're looking at all kernels or a
  // selected subset.
  const note = document.createElement("div");
  note.className = "kernel-agg-scope";
  note.textContent =
    ids.length === 0
      ? "All kernels"
      : `Selected kernels (${ids.length})`;
  _container.appendChild(note);

  const table = document.createElement("table");
  table.className = "data-table";

  const thead = document.createElement("thead");
  thead.innerHTML = `<tr>
    <th>pct</th><th>n</th><th>short_name</th><th>total (µs)</th><th>avg</th><th>min</th><th>max</th>
  </tr>`;
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    tr.className = "clickable";
    tr.innerHTML = `
      <td>${Number(r.pct).toLocaleString()}</td>
      <td>${Number(r.n).toLocaleString()}</td>
      <td>${escapeHtml(r.short_name ?? "")}</td>
      <td>${num(r.total_cycles)}</td>
      <td>${num(r.avg_cycles)}</td>
      <td>${num(r.min_cycles)}</td>
      <td>${num(r.max_cycles)}</td>
    `;
    tr.addEventListener("click", () => selectByName(r.short_name, ids));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  _container.appendChild(table);
}

// Select all kernels with the given name, within the current aggregation scope.
async function selectByName(shortName, scopeIds) {
  // Match the row's name (handling NULL), restricted to the same scope the
  // aggregation used, so clicking a row selects exactly the kernels it counted.
  const nameClause =
    shortName == null
      ? "short_name IS NULL"
      : `short_name = '${escapeSql(shortName)}'`;
  const scope =
    scopeIds.length === 0 ? "" : ` AND id IN (${scopeIds.join(", ")})`;
  try {
    const q = await duckdb.query(
      `SELECT id FROM kernels WHERE ${nameClause}${scope}`,
    );
    setSelection(q.rows.map((row) => ({ type: "kernels", id: Number(row.id) })));
  } catch (err) {
    console.warn("kernel-agg: select failed:", err);
  }
}

function num(v) {
  if (v == null) return "";
  return Number(v).toLocaleString("en-US", { maximumFractionDigits: 1 });
}

function escapeHtml(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
}

function escapeSql(s) {
  return String(s).replace(/'/g, "''");
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  if (_container) _container.innerHTML = "";
  _container = null;
}
