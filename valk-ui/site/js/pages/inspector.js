// Inspector view.
//
// Router-mounted: builds its layout DOM into the container, resolves the
// partition from router params, loads it, and wires the topbar + subbar +
// sub-views. destroy() tears down ECharts-bearing views.
//
// The DuckDB instance is shared and already (likely) warm from the title or
// overview prewarm, so the first query here is fast.
//
// Page structure:
//   [unified topbar]
//   [inspector subbar: dataset / config / sf / query selectors + copy link]
//   [main area: timeline | query plan tabs]   [sidebar: details/roofline/agg]
//   [table area below]

import { getDataset } from "../manifest.js";
import { loadColumns } from "../columns.js";
import * as duckdb from "../duckdb.js";
import {
  getState,
  setState,
  subscribe,
  clearSelection,
  clearPreview,
} from "../state.js";
import { readURL, writeURL } from "../url.js";
import { mountTopbar } from "../components/topbar.js";
import { mountInspectorSubbar } from "../components/inspector-subbar.js";
import * as timelineView from "../views/timeline.js";
import * as roofView from "../views/roofline.js";
import * as tableView from "../views/table.js";
import * as detailsView from "../views/inspector-details.js";
import * as kernelAggView from "../views/kernel-aggregation.js";
import * as barGraphsView from "../views/bar-graphs.js";
import * as queryPlanView from "../views/query-plan.js";
import * as queryView from "../views/query.js";
import { ingestPlanColors } from "../operator-colors.js";
import { makeColResizer, makeRowResizer } from "../resizers.js";

const LAYOUT = `
  <header id="topbar" class="topbar"></header>
  <div id="subbar" class="subbar"></div>
  <div class="layout">
    <div class="layout-main">
      <nav id="main-tabs" class="main-tabs"></nav>
      <section id="main-area" class="main-area"></section>
    </div>
    <div id="resizer-sidebar" class="resizer resizer-col" role="separator" aria-orientation="vertical" tabindex="0"></div>
    <aside class="layout-sidebar">
      <nav id="sidebar-tabs" class="sidebar-tabs"></nav>
      <section id="sidebar-area" class="sidebar-area"></section>
    </aside>
  </div>
  <div id="resizer-table" class="resizer resizer-row" role="separator" aria-orientation="horizontal" tabindex="0"></div>
  <section id="table-area" class="table-area"></section>
`;

let _ctx = null; // { manifest, router, params }
let _manifest = null;
let _columns = null;
let _plan = null; // parsed query-plan.json for the current partition (or null)
let _container = null;
let _mounted = false;
let _topbarHandle = null;

const els = {};
let _activeMainTab = "timeline";
let _activeSidebarTab = "roofline";

// When a metric column is annotated (alt-click on a table header), focus the
// "Details" sidebar tab so its freshly-computed summary stats are visible.
// Flip to false to leave the sidebar tab focus untouched on annotate.
const AUTO_SWITCH_TO_DETAILS_ON_ANNOTATION = true;
let _unsubscribeState = null;
let _lastAnnKey = null; // `${type}:${column}` of the last *distinct* annotation
// Module-scoped so destroy() can tear these down. (Previously declared with
// `let` inside mount(), which left destroy()'s reference undefined and threw a
// ReferenceError on every teardown.)
let _resizers = [];

export async function mount(container, ctx) {
  _ctx = ctx;
  _manifest = ctx.manifest;
  _container = container;
  container.classList.add("inspector-page");
  container.innerHTML = LAYOUT;

  els.topbar = container.querySelector("#topbar");
  els.subbar = container.querySelector("#subbar");
  els.mainTabs = container.querySelector("#main-tabs");
  els.mainArea = container.querySelector("#main-area");
  els.sidebarTabs = container.querySelector("#sidebar-tabs");
  els.sidebarArea = container.querySelector("#sidebar-area");
  els.tableArea = container.querySelector("#table-area");
  els.resizerSidebar = container.querySelector("#resizer-sidebar");
  els.resizerTable = container.querySelector("#resizer-table");

  // Resolve initial partition from router params (which came from the URL).
  const url = ctx.params || readURL();
  const datasetId = url.dataset || _manifest.default_dataset || _manifest.datasets[0].id;
  const dataset = getDataset(_manifest, datasetId);
  if (!dataset) {
    showFatal(`Unknown dataset: ${datasetId}`);
    return;
  }
  const config =
    url.config && dataset.configs.includes(url.config) ? url.config : dataset.configs[0];
  const sf =
    url.sf != null && dataset.scale_factors.includes(url.sf)
      ? url.sf
      : dataset.scale_factors[0];
  const query =
    url.query != null && dataset.queries.includes(url.query)
      ? url.query
      : dataset.queries[0];

  const initialSql = url.sql ? { [url.activeTableTab || "kernels"]: url.sql } : {};
  setState({
    dataset: datasetId,
    config,
    sf,
    query,
    activeTableTab: url.activeTableTab || "kernels",
    sqlQueries: initialSql,
  });

  mountChrome();
  buildMainTabs();
  buildSidebarTabs();

  // Focus the Details sidebar tab whenever a *new* metric annotation is set.
  _lastAnnKey = null;
  _unsubscribeState = subscribe(onGlobalStateChange);

  await switchPartition({ initial: true });

  _resizers = [];
  _resizers.push(
    makeColResizer(els.resizerSidebar, container.querySelector(".layout-sidebar"), {
      min: 260, max: 760, invert: true,
    }),
    makeRowResizer(els.resizerTable, els.tableArea, {
      min: 100, max: window.innerHeight * 0.7, invert: true,
    }),
  );
}

// Mount the unified topbar and the inspector subbar. Called on initial mount
// and again after a topbar-driven partition switch (so the subbar's dropdowns
// reflect any values that got coerced).
function mountChrome() {
  const s = getState();
  _topbarHandle = mountTopbar(els.topbar, {
    manifest: _manifest,
    router: _ctx.router,
    currentView: "inspector",
    params: { dataset: s.dataset, config: s.config, sf: s.sf, query: s.query },
  });
  mountInspectorSubbar(els.subbar, {
    manifest: _manifest,
    onChange: onSubbarChange,
  });
}

export function destroy() {
  if (_unsubscribeState) {
    _unsubscribeState();
    _unsubscribeState = null;
  }
  for (const r of _resizers) {
    try { r.destroy(); } catch (err) { console.warn("resizer destroy threw:", err); }
  }
  _resizers = [];
  // Tear down ECharts-bearing views to free instances/listeners.
  // (The previous version referenced an undefined `bwHistView` here, which
  // threw a ReferenceError on every teardown; that's been removed since
  // there's no such view module in the build.)
  for (const v of [
    timelineView,
    roofView,
    kernelAggView,
    barGraphsView,
    detailsView,
    tableView,
    queryPlanView,
  ]) {
    try {
      if (typeof v.destroy === "function") v.destroy();
    } catch (err) {
      console.warn("view destroy threw:", err);
    }
  }
  if (_container) _container.classList.remove("inspector-page");
  _mounted = false;
  _ctx = null;
  _columns = null;
  _plan = null;
  _container = null;
  _topbarHandle = null;
}

function showFatal(msg) {
  if (_container) {
    _container.innerHTML = `<div class="fatal-error"><h2>Inspector failed to start</h2><pre>${msg}</pre></div>`;
  }
}

async function switchPartition({ initial = false } = {}) {
  const state = getState();
  setState({ loading: true, error: null });
  if (_topbarHandle) _topbarHandle.setLoading(true);

  clearSelection();
  clearPreview();

  try {
    _columns = await loadColumns(state.dataset);
    await duckdb.registerPartition(state.dataset, state.config, state.sf, state.query);

    // Eagerly load this partition's query plan (small JSON, tolerant of a
    // missing file -> null). Ingest its color registry BEFORE any view renders
    // so the timeline and the query-plan view agree on operator colors on the
    // very first paint, even when a partition overrides them.
    _plan = await queryPlanView.loadPlan(state.dataset, state.config, state.sf, state.query);
    ingestPlanColors(_plan);

    // NOTE: annotation persistence across the switch is owned by the table
    // view (reloadForPartition -> rebuildAnnotationValues), which checks the
    // *result* schema. That correctly preserves annotations on computed/derived
    // columns, which a base-table schema check here would wrongly clear.

    if (initial || !_mounted) {
      await mountAllViews();
      _mounted = true;
    } else {
      await Promise.all([
        timelineView.reload(),
        roofView.reload(),
        barGraphsView.reload(),
        tableView.reloadForPartition(),
        queryPlanView.reload({ plan: _plan, columns: _columns }),
      ]);
      detailsView.setColumns(_columns);
      tableView.setColumns(_columns);
      timelineView.setColumns(_columns);
    }
    writeURL(getState());
  } catch (err) {
    console.error("Partition switch failed:", err);
    setState({ error: err.message || String(err) });
    showFatal(`Failed to load partition: ${err.message || err}`);
    return;
  } finally {
    setState({ loading: false });
    if (_topbarHandle) _topbarHandle.setLoading(false);
  }
}

async function onSubbarChange(patch) {
  if (patch.dataset != null) {
    const d = getDataset(_manifest, patch.dataset);
    if (d) {
      patch.config = d.configs.includes(getState().config) ? getState().config : d.configs[0];
      patch.sf = d.scale_factors.includes(getState().sf) ? getState().sf : d.scale_factors[0];
      patch.query = d.queries.includes(getState().query) ? getState().query : d.queries[0];
    }
  }
  setState(patch);
  // Re-render the chrome so the subbar's dropdowns reflect any coerced values
  // and the topbar's Inspector link picks up the new tuple.
  mountChrome();
  // A partition change via the subbar should:
  //   (a) leave a back-button step (push history), and
  //   (b) reload in place via the lightweight switchPartition() path, NOT a
  //       full router re-mount (which would needlessly rebuild every view).
  // So we push the history entry ourselves, then reload. The router's popstate
  // handler will full-mount the inspector at the previous partition if the
  // user hits Back — which is correct.
  const s = getState();
  const url = _ctx.router.buildURL("inspector", {
    dataset: s.dataset,
    config: s.config,
    sf: s.sf,
    query: s.query,
    activeTableTab: s.activeTableTab,
  });
  window.history.pushState({ view: "inspector" }, "", url);
  await switchPartition({});
}

// --- Main area: tabs ---

function buildMainTabs() {
  els.mainTabs.innerHTML = "";
  const tabs = [
    { id: "timeline", label: "Timeline" },
    { id: "query_plan", label: "Query plan" },
    { id: "query", label: "Query" },
  ];
  for (const t of tabs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "main-tab";
    btn.textContent = t.label;
    btn.dataset.tab = t.id;
    if (t.id === _activeMainTab) btn.classList.add("active");
    btn.addEventListener("click", () => switchMainTab(t.id));
    els.mainTabs.appendChild(btn);
  }
}

function switchMainTab(id) {
  if (id === _activeMainTab) return;
  _activeMainTab = id;
  setState({ activeMainTab: id });
  for (const btn of els.mainTabs.querySelectorAll(".main-tab")) {
    btn.classList.toggle("active", btn.dataset.tab === id);
  }
  const panes = {
    timeline: _container.querySelector("#view-timeline"),
    query_plan: _container.querySelector("#view-queryplan"),
    query: _container.querySelector("#view-query"),
  };
  for (const [tab, el] of Object.entries(panes)) {
    if (el) el.style.display = tab === id ? "" : "none";   // "" not "block"
  }
  if (id === "timeline") window.dispatchEvent(new Event("resize"));
  // The query-plan pane measures as zero while hidden, so its first layout is
  // deferred until it becomes visible. Trigger it (and a refit) on show.
  else if (id === "query_plan") queryPlanView.onShow();
}

// --- Sidebar tabs ---

function buildSidebarTabs() {
  els.sidebarTabs.innerHTML = "";
  const tabs = [
    { id: "roofline", label: "Roofline" },
    { id: "bar_graphs", label: "Bar graphs" },
    { id: "kernels_agg", label: "Kernels" },
    { id: "details", label: "Details" },
  ];
  for (const t of tabs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sidebar-tab";
    btn.textContent = t.label;
    btn.dataset.tab = t.id;
    if (t.id === _activeSidebarTab) btn.classList.add("active");
    btn.addEventListener("click", () => switchSidebarTab(t.id));
    els.sidebarTabs.appendChild(btn);
  }
}

function switchSidebarTab(id) {
  if (id === _activeSidebarTab) return;
  _activeSidebarTab = id;
  for (const btn of els.sidebarTabs.querySelectorAll(".sidebar-tab")) {
    btn.classList.toggle("active", btn.dataset.tab === id);
  }
  for (const id_ of ["details", "roofline", "kernels_agg", "bar_graphs"]) {
    const el = _container.querySelector(`#sidebar-panel-${id_}`);
    if (el) el.style.display = id_ === id ? "block" : "none";
  }
  window.dispatchEvent(new Event("resize"));
}

// React to global state. Currently: focus the Details sidebar tab when a new
// metric annotation is set (so its summary stats are visible). Keyed on
// type:column so it fires on a genuinely new/changed annotation, not on the
// value-map refreshes that re-running a query produces for the same column.
function onGlobalStateChange(state, changed) {
  if (!AUTO_SWITCH_TO_DETAILS_ON_ANNOTATION) return;
  if (!changed.includes("annotation")) return;
  const ann = state.annotation;
  const key = ann.column ? `${ann.type}:${ann.column}` : null;
  if (key && key !== _lastAnnKey) switchSidebarTab("details");
  _lastAnnKey = key;
}

// --- View mounting ---

async function mountAllViews() {
  els.mainArea.innerHTML = "";
  const timelineWrap = document.createElement("div");
  timelineWrap.id = "view-timeline";
  timelineWrap.className = "view-pane";
  els.mainArea.appendChild(timelineWrap);

  const qpWrap = document.createElement("div");
  qpWrap.id = "view-queryplan";
  qpWrap.className = "view-pane";
  qpWrap.style.display = "none";
  els.mainArea.appendChild(qpWrap);

  const queryWrap = document.createElement("div");
  queryWrap.id = "view-query";
  queryWrap.className = "view-pane";
  queryWrap.style.display = "none";
  els.mainArea.appendChild(queryWrap);

  await timelineView.mount(timelineWrap, { columns: _columns });
  // Not awaited: building the plan (incl. its d3 import) shouldn't block the
  // rest of the inspector from finishing when the user may never open the tab.
  // The view self-heals — it lays out once it's both built and visible (via
  // onShow()/ResizeObserver), in any order.
  queryPlanView.mount(qpWrap, { plan: _plan, columns: _columns });
  queryView.mount(queryWrap);

  els.sidebarArea.innerHTML = "";
  const roofWrap = newPanel("roofline");
  const aggWrap = newPanel("kernels_agg");
  const barWrap = newPanel("bar_graphs");
  const detailsWrap = newPanel("details");
  els.sidebarArea.appendChild(roofWrap);
  els.sidebarArea.appendChild(aggWrap);
  els.sidebarArea.appendChild(barWrap);
  els.sidebarArea.appendChild(detailsWrap);

  detailsWrap.style.display = "none";
  barWrap.style.display = "none";
  aggWrap.style.display = "none";

  await detailsView.mount(detailsWrap, { columns: _columns });
  await roofView.mount(roofWrap);
  await kernelAggView.mount(aggWrap);
  await barGraphsView.mount(barWrap);

  els.tableArea.innerHTML = "";
  await tableView.mount(els.tableArea, { columns: _columns });

  const timelineEl = _container.querySelector("#view-timeline");
  const qpEl = _container.querySelector("#view-queryplan");
  if (timelineEl) timelineEl.style.display = _activeMainTab === "timeline" ? "" : "none";
  if (qpEl)       qpEl.style.display       = _activeMainTab === "query_plan" ? "" : "none";

  for (const id_ of ["details", "roofline", "kernels_agg", "bar_graphs"]) {
    const el = _container.querySelector(`#sidebar-panel-${id_}`);
    if (el) el.style.display = id_ === _activeSidebarTab ? "block" : "none";
  }

  // ECharts instances (timeline, roofline) measure their container at init().
  // On first mount the flex layout may not have settled its final heights
  // yet, so nudge every chart to re-measure on the next frame. The views
  // listen for window 'resize' and call chart.resize().
  requestAnimationFrame(() => {
    window.dispatchEvent(new Event("resize"));
    // If the query-plan tab is the active one on first mount, lay it out now
    // that the pane is visible (it can't measure its nodes while hidden).
    if (_activeMainTab === "query_plan") queryPlanView.onShow();
  });
}

function newPanel(id) {
  const div = document.createElement("div");
  div.id = `sidebar-panel-${id}`;
  div.className = "sidebar-panel";
  return div;
}
