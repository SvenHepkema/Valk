// URL <-> state serialization for the single-page app.
//
// Single shell (index.html). Which view is active is encoded in the query
// string as `view`. Partition + tab + sql params ride alongside.
//
// Views:
//   title     - first-impression landing: pick a dataset
//   overview  - the SF x Query matrices for the chosen dataset (was: landing)
//   inspector - per-partition trace inspector
//   schema    - schema reference
//   about     - prose
//
// Query-string params:
//   view     title | overview | inspector | schema | about   (defaulted on read)
//   ds       dataset id                                       (was `v=`)
//   config   config id                                        (was `gpu=`)
//   sf       scale factor (int)
//   q        query (int)
//   tab      active table tab (inspector)
//   sql      url-encoded sql for the active tab (only if differs from default)
//   mode     overview color mode: "time" (default, omitted) | "speedup:<config>"
//
// Selection, highlight, annotation are explicitly NOT in the URL.
//
// `config` is inspector-only state. The overview page renders every config
// stacked, so overview URLs don't include `config`; the only color-affecting
// state there is `mode`.
//
// Back-compat: pre-release. We drop support for legacy `v=`/`gpu=` permalinks
// and the legacy `landing.html`/`inspector.html`/`schema.html`/`about.html`
// pathnames. The view falls through to `title` when nothing else fits, which
// is the right entry point for any unknown URL.

const VALID_VIEWS = new Set(["title", "overview", "inspector", "schema", "about"]);

/**
 * Resolve which view to show + its params from the current URL.
 * Returns { view, params } where params is the readURL() shape.
 */
export function resolveView() {
  const p = new URLSearchParams(window.location.search);
  const params = readURL();
  let view = p.get("view");

  if (!view || !VALID_VIEWS.has(view)) {
    // Infer from param shape: sf+q present strongly implies inspector;
    // a dataset id alone implies overview. Otherwise show the title page.
    if (params.sf != null && params.query != null) view = "inspector";
    else if (params.dataset) view = "overview";
    else view = "title";
  }
  return { view, params };
}

export function readURL() {
  const p = new URLSearchParams(window.location.search);
  return {
    view: p.get("view"),
    dataset: p.get("ds"),
    config: p.get("config"),
    sf: p.get("sf") != null ? Number(p.get("sf")) : null,
    query: p.get("q") != null ? Number(p.get("q")) : null,
    activeTableTab: p.get("tab") || null,
    sql: p.get("sql"),
    mode: p.get("mode") || null,
  };
}

/**
 * Build a same-page URL (query string only) for a view + params.
 * `params` keys: dataset, config, sf, query, activeTableTab, sql, mode.
 * Returns a string like "?view=inspector&ds=...".
 *
 * `mode` is an overview-only param. Omitted when it equals the default
 * ("time"), mirroring how `sql` is omitted at default.
 */
export function buildURL(view, params = {}) {
  const p = new URLSearchParams();
  if (view) p.set("view", view);
  if (params.dataset) p.set("ds", params.dataset);
  if (params.config) p.set("config", params.config);
  if (params.sf != null) p.set("sf", String(params.sf));
  if (params.query != null) p.set("q", String(params.query));
  if (params.activeTableTab) p.set("tab", params.activeTableTab);
  if (params.sql) p.set("sql", params.sql);
  if (params.mode && params.mode !== "time") p.set("mode", params.mode);
  return `?${p.toString()}`;
}

/**
 * Write current inspector state into the URL via replaceState (no history
 * entry — used for in-view changes like tab/sql edits that shouldn't spawn
 * back-button steps). The router uses pushState for actual navigations.
 */
export function writeURL(state) {
  const params = {
    dataset: state.dataset,
    config: state.config,
    sf: state.sf,
    query: state.query,
    activeTableTab: state.activeTableTab,
  };
  const activeTab = state.activeTableTab;
  if (activeTab) {
    const sql = state.sqlQueries[activeTab];
    const def = `SELECT * FROM ${activeTab}`;
    if (sql && sql !== def) params.sql = sql;
  }
  const url = buildURL("inspector", params);
  window.history.replaceState(history.state, "", url);
}

// Convenience builders.
export function buildTitleURL() {
  return buildURL("title", {});
}

export function buildInspectorURL(dataset, config, sf, query) {
  return buildURL("inspector", { dataset, config, sf, query });
}

// Overview carries `mode` (color mode), not `config` — every config is shown.
export function buildOverviewURL(dataset, mode) {
  return buildURL("overview", { dataset, mode });
}

export function buildSchemaURL(dataset) {
  return buildURL("schema", { dataset });
}

export function buildAboutURL(dataset) {
  return buildURL("about", { dataset });
}

export async function copyPermalink() {
  const url = window.location.href;
  try {
    await navigator.clipboard.writeText(url);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = url;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      return true;
    } catch {
      return false;
    } finally {
      document.body.removeChild(ta);
    }
  }
}
