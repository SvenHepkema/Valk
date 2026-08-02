// Query-plan view — the operator DAG.
//
// Layout: end/root node at the TOP, table sources at the BOTTOM, data flowing
// upward. Layered (Sugiyama-style) with longest-path ranking so every source
// lands on the bottom row, a barycenter sweep so parents sit centered over
// their children, and a transpose pass that removes the remaining trivial
// crossings by swapping adjacent same-rank vertices. Edges that span more than
// one rank are split into chains of zero-width virtual vertices so the layout
// reserves a lane for them and routes them between boxes rather than under.
// The layout math is hand-rolled (pure functions, easy to reason about and
// test) rather than pulling a layout dependency; d3 is used for what it's
// genuinely good at here: robust pan/zoom (incl. touch pinch) and selection.
//
// Rendering: HTML nodes positioned over an SVG edge layer (NOT <foreignObject>,
// which is a cross-browser/mobile liability). Both layers share one zoom
// transform. Rich node content (arc, pills, reflowing metrics, buttons) is
// plain HTML; edges are SVG <path> with width proportional to row count.
//
// Data: read entirely from query-plan.json for display. DuckDB is touched only
// to bridge a node to the row-level tables for selection:
//   - plain click  -> select the node's operator(s)            (operators table)
//   - alt   click  -> select the operator(s) + all their kernels (and memcpys/
//                     memsets when those tables carry operator_id), via the
//                     operator_id foreign key — mirroring the timeline's
//                     "operator + its children" selection.
//   - shift        -> additive (toggle into the current selection)
//
// The view is a tab in the same pane as the timeline (you can't see both at
// once), so there is deliberately no hover->timeline preview bridge.

import { partitionPath } from "../manifest.js";
import * as duckdb from "../duckdb.js";
import {
  getState,
  subscribe,
  setSelection,
  selectionKey,
} from "../state.js";
import { colorForOperatorType } from "../operator-colors.js";

const D3_CDN = "https://cdn.jsdelivr.net/npm/d3@7.9.0/+esm";

// Spacing tuned for paper-like readability (airy, branches clearly separated).
const H_GAP = 46; // min horizontal gap between sibling node boxes
const LANE_GAP = 22; // tighter min gap around zero-width routing lanes
const V_GAP = 76; // vertical gap between layers
const FIT_PAD = 40; // padding around the graph when fitting to view
const NODE_MAX_W = 240;

let _d3 = null;
let _container = null;
let _ctx = null; // { plan, columns }
let _plan = null;
let _columns = null;
let _unsub = null;
let _resizeObs = null;

// DOM handles (built once in ensureSkeleton).
let _root = null;
let _viewport = null;
let _edgesSvg = null;
let _edgesG = null;
let _nodeLayer = null;
let _minimap = null;
let _minimapSvg = null;
let _emptyEl = null;

// Graph model:
// { nodes, edges, byId, virtuals, layoutNodes, segments, totalCycles, maxRows, w, h }
let _graph = null;
let _laidOut = false;
let _transform = null; // current d3 zoom transform

let _zoom = null;

// operator_id (logical, from the plan) -> operators-table row id (selection key)
let _opIdToRowId = new Map();
// table name -> bool: does it have an operator_id column? (cached schema probe)
const _hasOpId = new Map();

// ---------------------------------------------------------------------------
// Plan loading (eager, called from inspector.js so colors are ready before the
// timeline paints). Tolerant of a missing/!ok/invalid file -> returns null.
// ---------------------------------------------------------------------------

export async function loadPlan(dataset, config, sf, query) {
  try {
    const base = partitionPath(dataset, config, sf, query);
    const res = await fetch(`${base}/query-plan.json`);
    if (!res.ok) return null;
    return await res.json();
  } catch (err) {
    console.warn("query-plan: loadPlan failed:", err);
    return null;
  }
}

// ---------------------------------------------------------------------------
// Mount / reload / lifecycle
// ---------------------------------------------------------------------------

export async function mount(container, ctx = {}) {
  _container = container;
  _ctx = ctx;
  _plan = ctx.plan || null;
  _columns = ctx.columns || null;

  ensureSkeleton(container);

  if (!_d3) {
    try {
      _d3 = await import(D3_CDN);
    } catch (err) {
      showEmpty(`Failed to load the graph library (d3). ${err.message || err}`);
      return;
    }
  }

  _unsub = subscribe(onStateChange);
  try {
    await buildGraph();
  } catch (err) {
    console.warn("query-plan: build failed:", err);
    showEmpty(`Could not render the query plan. ${err.message || err}`);
  }
}

export async function reload(ctx = {}) {
  _plan = ctx.plan;
  _columns = ctx.columns;
  // Tear down the previous partition's graph DOM but keep the skeleton + d3.
  teardownGraph();
  await buildGraph();
}

// Called by the inspector when the query-plan tab becomes visible. Node sizes
// can only be measured once the pane is actually displayed, so first layout is
// deferred to here; subsequent shows keep the user's current pan/zoom.
export function onShow() {
  maybeLayout();
}

export function destroy() {
  if (_unsub) {
    _unsub();
    _unsub = null;
  }
  if (_resizeObs) {
    _resizeObs.disconnect();
    _resizeObs = null;
  }
  teardownGraph();
  if (_container) _container.innerHTML = "";
  _root = _viewport = _edgesSvg = _edgesG = _nodeLayer = null;
  _minimap = _minimapSvg = _emptyEl = null;
  _container = null;
  _graph = null;
  _transform = null;
  _zoom = null;
  _opIdToRowId = new Map();
  _hasOpId.clear();
  _laidOut = false;
}

function teardownGraph() {
  if (_nodeLayer) _nodeLayer.innerHTML = "";
  if (_edgesG) _edgesG.innerHTML = "";
  if (_minimapSvg) _minimapSvg.innerHTML = "";
  _graph = null;
  _laidOut = false;
}

// ---------------------------------------------------------------------------
// Skeleton DOM (built once)
// ---------------------------------------------------------------------------

function ensureSkeleton(container) {
  container.innerHTML = "";
  container.className = "qp-root";

  const toolbar = document.createElement("div");
  toolbar.className = "qp-toolbar";
  toolbar.innerHTML = `
    <button type="button" class="qp-btn" data-act="expand">Expand all</button>
    <button type="button" class="qp-btn" data-act="collapse">Collapse all</button>
    <span class="qp-toolbar-spacer"></span>
    <button type="button" class="qp-btn" data-act="fit">Fit</button>
  `;
  toolbar.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "expand") setAllExpanded(true);
    else if (act === "collapse") setAllExpanded(false);
    else if (act === "fit") fit();
  });

  const viewport = document.createElement("div");
  viewport.className = "qp-viewport";

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("qp-edges");
  const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
  svg.appendChild(g);

  const nodeLayer = document.createElement("div");
  nodeLayer.className = "qp-nodes";

  const empty = document.createElement("div");
  empty.className = "qp-empty";
  empty.style.display = "none";

  const minimap = document.createElement("div");
  minimap.className = "qp-minimap";
  const mmSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  mmSvg.classList.add("qp-minimap-svg");
  minimap.appendChild(mmSvg);

  viewport.appendChild(svg);
  viewport.appendChild(nodeLayer);
  viewport.appendChild(empty);
  viewport.appendChild(minimap);

  container.appendChild(toolbar);
  container.appendChild(viewport);

  _root = container;
  _viewport = viewport;
  _edgesSvg = svg;
  _edgesG = g;
  _nodeLayer = nodeLayer;
  _emptyEl = empty;
  _minimap = minimap;
  _minimapSvg = mmSvg;

  // Relayout/refit reactions to size changes (sidebar resize, window, etc.).
  // Node positions are size-independent, so we only recompute the fit transform
  // and the minimap viewport rect here — except the very first time the pane
  // gains a nonzero size, when we run the deferred initial layout.
  _resizeObs = new ResizeObserver(() => {
    if (!_graph) return;
    if (!_laidOut) maybeLayout();
    else updateMinimapViewport();
  });
  _resizeObs.observe(viewport);

  wireMinimap();
}

// ---------------------------------------------------------------------------
// Graph construction from the plan JSON
// ---------------------------------------------------------------------------

async function buildGraph() {
  if (!_plan || !Array.isArray(_plan.nodes) || _plan.nodes.length === 0) {
    showEmpty("No query plan is available for this partition.");
    return;
  }
  hideEmpty();

  // Build the operator_id -> row id bridge for selection (best-effort).
  await buildOperatorIdMap();

  // A shared producer can appear in the plan once per consumer (i.e. once per
  // outgoing edge). Keep the first occurrence of each id and drop the rest so
  // every operator is modeled — and drawn — exactly once. Edges still resolve
  // through `byId`, so the deduped node is the one every consumer points at.
  const byId = new Map();
  const nodes = [];
  for (const raw of _plan.nodes) {
    const id = String(raw.id);
    if (byId.has(id)) continue; // redundant copy of an already-seen node
    const n = {
      id,
      raw,
      type: raw.type,
      target: (raw.target || "").toLowerCase(),
      table: raw.table || null,
      operatorIds: normalizeOpIds(raw.operatorIds, raw.operator_id),
      metrics: raw.metrics || {},
      inputs: (raw.inputs || []).map((i) => ({
        from: String(i.from),
        rows: numberOr(i.rows, null),
      })),
      expanded: false,
      // filled by layout:
      x: 0, y: 0, w: 0, h: 0, rank: 0,
      el: null, bodyEl: null,
    };
    byId.set(id, n);
    nodes.push(n);
  }

  // Edges (child -> parent). Each input declares an incoming edge.
  const edges = [];
  for (const n of nodes) {
    for (const inp of n.inputs) {
      const child = byId.get(inp.from);
      if (!child) continue; // dangling reference -> skip defensively
      edges.push({
        from: child, // lower in the graph (source side)
        to: n, // higher (consumer side)
        rows: inp.rows,
        chain: [], // virtual waypoints (filled by buildRoutingChains)
        pathEl: null,
        labelEl: null,
      });
    }
  }

  let maxRows = 0;
  for (const e of edges) if (e.rows != null && e.rows > maxRows) maxRows = e.rows;

  let totalCycles = _plan.total_cycles;
  _graph = {
    nodes, edges, byId,
    virtuals: [], layoutNodes: nodes, segments: [],
    totalCycles, maxRows, w: 0, h: 0,
  };

  rankNodes(_graph);
  buildRoutingChains(_graph);
  renderNodes(); // create DOM (needed before we can measure)
  initZoom();
  // Lay out now if the pane is already visible; otherwise onShow()/resize will.
  _laidOut = false;
  maybeLayout();
}

function normalizeOpIds(arr, single) {
  const out = [];
  const push = (v) => {
    const n = Number(v);
    if (Number.isFinite(n)) out.push(n);
  };
  if (Array.isArray(arr)) arr.forEach(push);
  else if (arr != null) push(arr);
  if (single != null) push(single);
  return out;
}

async function buildOperatorIdMap() {
  _opIdToRowId = new Map();
  try {
    const r = await duckdb.query("SELECT id, operator_id FROM operators");
    for (const row of r.rows) {
      if (row.operator_id != null) {
        _opIdToRowId.set(Number(row.operator_id), Number(row.id));
      }
    }
  } catch (err) {
    // No operators table / no operator_id column -> selection just won't
    // light up; the plan still renders.
    console.warn("query-plan: could not build operator_id map:", err);
  }
}

// ---------------------------------------------------------------------------
// Layering + coordinate assignment (pure-ish; operates on _graph)
// ---------------------------------------------------------------------------

// Longest-path ranking from the roots. A node's rank = 1 + max(rank of the
// nodes consuming it); roots (no consumers) get rank 0. Sources fall
// naturally into the rank directly below their deepest consumer.
function rankNodes(graph) {
  const { nodes } = graph;

  // 1. Build a reverse mapping of consumers so we can traverse top-down
  const consumers = new Map();
  for (const n of nodes) consumers.set(n.id, []);

  for (const n of nodes) {
    for (const inp of n.inputs) {
      const consumerList = consumers.get(inp.from);
      if (consumerList) consumerList.push(n);
    }
  }

  const memo = new Map();
  const visiting = new Set();

  // 2. Recursive function to find the longest path from a root
  function getRank(n) {
    if (memo.has(n.id)) return memo.get(n.id);
    if (visiting.has(n.id)) return 0; // cycle guard (plans are DAGs, but be safe)

    visiting.add(n.id);

    let r = 0;
    const parentConsumers = consumers.get(n.id);
    for (const consumer of parentConsumers) {
      r = Math.max(r, getRank(consumer) + 1);
    }

    visiting.delete(n.id);
    memo.set(n.id, r);
    return r;
  }

  // 3. Assign ranks and determine the graph's maximum rank
  let maxDepth = 0;
  for (const n of nodes) {
    n.rank = getRank(n);
    if (n.rank > maxDepth) maxDepth = n.rank;
  }

  graph.maxRank = maxDepth;
}

// Split edges spanning >1 rank into chains of zero-width virtual nodes (one per
// intermediate rank). They take part in ordering/barycenter/transpose like real
// nodes, so the layout reserves a vertical "lane" per long edge and routes it
// through the gaps between boxes instead of straight under them. Short edges
// get chain: []. Also derive the segmented adjacency used by the layout: after
// virtual insertion every segment connects two *adjacent* ranks, which keeps
// crossing counting trivial.
function buildRoutingChains(graph) {
  const virtuals = [];
  let vid = 0;
  for (const e of graph.edges) {
    const top = e.to.rank; // parent: higher on screen, smaller rank
    const bot = e.from.rank; // child:  lower on screen, larger rank
    e.chain = []; // ordered parent-side -> child-side
    for (let r = top + 1; r < bot; r++) {
      const v = {
        id: `__v${vid++}`,
        virtual: true,
        rank: r,
        x: 0, y: 0, w: 0, h: 0,
        edge: e,
      };
      virtuals.push(v);
      e.chain.push(v);
    }
  }
  graph.virtuals = virtuals;
  graph.layoutNodes = graph.nodes.concat(virtuals);

  // Segment adjacency: each vertically-consecutive pair of vertices on an edge
  // (hi = smaller rank / upper, lo = larger rank / lower).
  const segments = [];
  for (const e of graph.edges) {
    const c = e.chain;
    if (c.length === 0) {
      segments.push({ hi: e.to, lo: e.from, edge: e });
    } else {
      segments.push({ hi: e.to, lo: c[0], edge: e });
      for (let i = 0; i < c.length - 1; i++) {
        segments.push({ hi: c[i], lo: c[i + 1], edge: e });
      }
      segments.push({ hi: c[c.length - 1], lo: e.from, edge: e });
    }
  }
  graph.segments = segments;
}

// Assign x (centers) + y (tops) in graph coordinate space using measured node
// sizes. Initial left-to-right order comes from a DFS down from the roots so a
// branch's vertices stay grouped; barycenter sweeps then center parents over
// children, a transpose pass clears the trivial residual crossings, and a final
// pair of coordinate passes turns the settled order into x positions. Overlaps
// are removed per row by a left-to-right min-gap pass throughout.
function layout(graph) {
  const verts = graph.layoutNodes;

  // Group into rows by rank.
  const rows = [];
  for (const n of verts) (rows[n.rank] ||= []).push(n);
  for (let r = 0; r < rows.length; r++) rows[r] ||= [];

  // Parents/children adjacency over the segmented graph (adjacent ranks only).
  const parentsOf = new Map(); // vertex -> [upper vertices]
  const childrenOf = new Map(); // vertex -> [lower vertices]
  for (const n of verts) {
    parentsOf.set(n.id, []);
    childrenOf.set(n.id, []);
  }
  for (const s of graph.segments) {
    parentsOf.get(s.lo.id).push(s.hi);
    childrenOf.get(s.hi.id).push(s.lo);
  }

  // Initial order: DFS from roots (rank 0), visiting children left-to-right.
  const order = new Map();
  let counter = 0;
  const seen = new Set();
  const dfs = (n) => {
    if (seen.has(n.id)) return;
    seen.add(n.id);
    order.set(n.id, counter++);
    for (const c of childrenOf.get(n.id)) dfs(c);
  };
  (rows[0] || []).slice().forEach(dfs);
  // Any vertices not reached from a root (shouldn't happen) get appended.
  for (const n of verts) if (!order.has(n.id)) order.set(n.id, counter++);
  for (const row of rows) row.sort((a, b) => order.get(a.id) - order.get(b.id));

  // Seed x by order, spaced by each pair's min gap (refined below).
  for (const row of rows) {
    let x = 0, prev = null;
    for (const n of row) {
      if (prev) x += gapBetween(prev, n);
      n.x = x + n.w / 2;
      x += n.w;
      prev = n;
    }
  }

  const barycenter = (n, neighbors) => {
    if (!neighbors.length) return n.x;
    return neighbors.reduce((s, m) => s + m.x, 0) / neighbors.length;
  };

  // A handful of down/up sweeps. Down aligns a row to its parents (above);
  // up aligns a row to its children (below). resolveRow may reorder a row to
  // match barycenter intent. Cheap and effective for <=50 vertices.
  const SWEEPS = 6;
  for (let s = 0; s < SWEEPS; s++) {
    for (let r = 1; r < rows.length; r++) {
      for (const n of rows[r]) n._desired = barycenter(n, parentsOf.get(n.id));
      resolveRow(rows[r]);
    }
    for (let r = rows.length - 2; r >= 0; r--) {
      for (const n of rows[r]) n._desired = barycenter(n, childrenOf.get(n.id));
      resolveRow(rows[r]);
    }
  }

  // Transpose: clear the trivial crossings barycenter leaves behind by swapping
  // adjacent same-rank vertices whenever that strictly lowers the crossing
  // count against the neighbouring ranks. Only mutates row order.
  minimizeCrossings(rows, parentsOf, childrenOf);

  // Final coordinate passes: honour the now-fixed order (no reordering) while
  // pulling each vertex toward its barycenter without overlapping.
  for (let s = 0; s < 2; s++) {
    for (let r = 1; r < rows.length; r++) {
      for (const n of rows[r]) n._desired = barycenter(n, parentsOf.get(n.id));
      packRow(rows[r]);
    }
    for (let r = rows.length - 2; r >= 0; r--) {
      for (const n of rows[r]) n._desired = barycenter(n, childrenOf.get(n.id));
      packRow(rows[r]);
    }
  }

  // Vertical: stack rows top->bottom, each band as tall as its tallest node;
  // center each node vertically within its band. Virtuals are 0-tall, so they
  // sit at the band's vertical center — a natural waypoint for routing.
  let y = 0;
  for (let r = 0; r < rows.length; r++) {
    const rowH = rows[r].reduce((m, n) => Math.max(m, n.h), 0);
    for (const n of rows[r]) n.y = y + (rowH - n.h) / 2;
    y += rowH + (r < rows.length - 1 ? V_GAP : 0);
  }

  // Normalize to a (0,0)-anchored box and record graph extent. Extent is taken
  // over real nodes (what the user sees), but every vertex is shifted so the
  // virtual waypoints stay aligned with their boxes.
  let minX = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const n of graph.nodes) {
    minX = Math.min(minX, n.x - n.w / 2);
    maxX = Math.max(maxX, n.x + n.w / 2);
    maxY = Math.max(maxY, n.y + n.h);
  }
  if (!Number.isFinite(minX)) {
    minX = 0; maxX = 0; maxY = 0;
  }
  for (const n of verts) n.x -= minX;
  graph.w = maxX - minX;
  graph.h = maxY;
}

// Min horizontal gap between two row neighbours. Routing lanes (zero-width
// virtuals) pack tighter than real boxes.
function gapBetween(a, b) {
  return a.virtual || b.virtual ? LANE_GAP : H_GAP;
}

// Place a row left-to-right honoring each vertex's `_desired` center but never
// letting boxes overlap (min half-widths + gap between centers). Sorting by
// desired keeps the barycenter intent while guaranteeing separation.
function resolveRow(row) {
  row.sort((a, b) => (a._desired ?? a.x) - (b._desired ?? b.x));
  packRow(row);
}

// Like resolveRow but keeps the current order (used after transpose has fixed
// the ordering, so we must not reorder here).
function packRow(row) {
  let prev = null;
  for (const n of row) {
    let want = n._desired ?? n.x;
    if (prev) {
      const minCenter = prev.x + prev.w / 2 + gapBetween(prev, n) + n.w / 2;
      if (want < minCenter) want = minCenter;
    }
    n.x = want;
    prev = n;
  }
}

// Transpose heuristic. Repeatedly walk every rank and swap each adjacent pair
// when doing so reduces the number of edge crossings against the rank above and
// the rank below. Because virtual nodes make all segments connect adjacent
// ranks, "crossings between two adjacent vertices" reduces to counting, on each
// side, neighbour-position pairs that are out of order.
function minimizeCrossings(rows, parentsOf, childrenOf) {
  const pos = new Map();
  for (const row of rows) row.forEach((n, i) => pos.set(n.id, i));
  const idxs = (arr) => arr.map((m) => pos.get(m.id));

  let improved = true;
  let guard = 0;
  while (improved && guard++ < 8) {
    improved = false;
    for (const row of rows) {
      for (let i = 0; i + 1 < row.length; i++) {
        const v = row[i], w = row[i + 1];
        const vU = idxs(parentsOf.get(v.id)), wU = idxs(parentsOf.get(w.id));
        const vD = idxs(childrenOf.get(v.id)), wD = idxs(childrenOf.get(w.id));
        // Crossings with v left of w, vs. with w left of v.
        const cur = inversions(vU, wU) + inversions(vD, wD);
        const swp = inversions(wU, vU) + inversions(wD, vD);
        if (swp < cur) {
          row[i] = w;
          row[i + 1] = v;
          pos.set(w.id, i);
          pos.set(v.id, i + 1);
          improved = true;
        }
      }
    }
  }
}

// Number of pairs (x in a, y in b) with x > y — i.e. crossings produced when
// the owner of `a` sits to the left of the owner of `b`.
function inversions(a, b) {
  let c = 0;
  for (const x of a) for (const y of b) if (x > y) c++;
  return c;
}

// ---------------------------------------------------------------------------
// Node rendering
// ---------------------------------------------------------------------------

function renderNodes() {
  _nodeLayer.innerHTML = "";
  for (const n of _graph.nodes) {
    const el = document.createElement("div");
    el.className = "qp-node";
    el.dataset.id = n.id;
    const accent = colorForOperatorType(n.type);
    el.style.setProperty("--node-accent", accent);
    el.appendChild(buildNodeHead(n, accent));
    const body = document.createElement("div");
    body.className = "qp-node-body";
    el.appendChild(body);
    el.appendChild(buildNodeFoot(n));
    n.el = el;
    n.bodyEl = body;
    renderNodeBody(n);

    el.addEventListener("click", (e) => {
      if (e.target.closest(".qp-expand-btn")) return; // handled on the button
      if (e.altKey) selectNodeChildren(n, e.shiftKey);
      else selectNodeOperators(n, e.shiftKey);
    });

    _nodeLayer.appendChild(el);
  }
  applySelectionClasses(getState().selection);
}

function buildNodeHead(n, accent) {
  const head = document.createElement("div");
  head.className = "qp-node-head";

  const titleWrap = document.createElement("div");
  titleWrap.className = "qp-node-titlewrap";
  const title = document.createElement("div");
  title.className = "qp-node-title";
  title.textContent = operatorLabel(n.type);
  titleWrap.appendChild(title);
  if (n.table) {
    const tbl = document.createElement("div");
    tbl.className = "qp-node-table";
    tbl.textContent = n.table;
    titleWrap.appendChild(tbl);
  }
  head.appendChild(titleWrap);
  head.appendChild(buildArc(n, accent));
  return head;
}

// Radial progress (time as % of summed node time) with percentage in center.
function buildArc(n, accent) {
  const pct = timePct(n);
  // Extract the absolute time to use in the label and title
  const absTime = numberOr(n.metrics.cycles, 0) || 0;

  const wrap = document.createElement("div");
  wrap.className = "qp-arc-wrap";

  const NS = "http://www.w3.org/2000/svg";
  const r = 10, cx = 13, cy = 13, C = 2 * Math.PI * r;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("class", "qp-arc");
  svg.setAttribute("viewBox", "0 0 26 26");

  const bg = document.createElementNS(NS, "circle");
  bg.setAttribute("class", "qp-arc-bg");
  bg.setAttribute("cx", cx); bg.setAttribute("cy", cy); bg.setAttribute("r", r);

  const fg = document.createElementNS(NS, "circle");
  fg.setAttribute("class", "qp-arc-fg");
  fg.setAttribute("cx", cx); fg.setAttribute("cy", cy); fg.setAttribute("r", r);
  fg.setAttribute("stroke", accent);
  const arc = (Math.max(0, Math.min(100, pct)) / 100) * C;
  fg.setAttribute("stroke-dasharray", `${arc} ${C - arc}`);
  fg.setAttribute("transform", `rotate(-90 ${cx} ${cy})`);

  const textPct = document.createElementNS(NS, "text");
  textPct.setAttribute("x", cx);
  textPct.setAttribute("y", cy);
  textPct.setAttribute("text-anchor", "middle"); // Centers horizontally
  textPct.setAttribute("dominant-baseline", "central"); // Centers vertically
  textPct.setAttribute("font-size", "6.5"); // Sized to fit inside the circle
  textPct.textContent = `${pct < 1 ? pct.toFixed(1) : Math.round(pct)}%`;

  svg.appendChild(bg);
  svg.appendChild(fg);
  svg.appendChild(textPct);

  const label = document.createElement("span");
  label.className = "qp-arc-label";

  wrap.appendChild(svg);
  wrap.appendChild(label);
  return wrap;
}

function buildNodeFoot(n) {
  const foot = document.createElement("div");
  foot.className = "qp-node-foot";

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "qp-expand-btn";
  btn.setAttribute("aria-label", "Toggle metrics");
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleExpand(n);
  });
  foot.appendChild(btn);

  if (n.target) {
    const pill = document.createElement("span");
    pill.className = `qp-pill qp-pill-${n.target}`;
    pill.textContent = n.target.toUpperCase();
    foot.appendChild(pill);
  }
  return foot;
}

function renderNodeBody(n) {
  const body = n.bodyEl;
  body.innerHTML = "";

  const keys = n.expanded
    ? Object.keys(n.metrics).filter((k) => k !== "time")
    : summaryKeysFor(n).filter((k) => k !== "time" && n.metrics[k] != null);

  for (const k of keys) {
    if (n.metrics[k] == null) continue;
    body.appendChild(metricRow(metricLabel(k), fmtMetric(k, n.metrics[k])));
  }

  n.el?.classList.toggle("qp-expanded", n.expanded);
  const btn = n.el?.querySelector(".qp-expand-btn");
  if (btn) btn.textContent = n.expanded ? "Less ▴" : "More ▾";
}

function metricRow(k, v) {
  const row = document.createElement("div");
  row.className = "qp-metric";
  const ke = document.createElement("span");
  ke.className = "qp-metric-k";
  ke.textContent = k;
  const ve = document.createElement("span");
  ve.className = "qp-metric-v";
  ve.textContent = v;
  row.appendChild(ke);
  row.appendChild(ve);
  return row;
}

// ---------------------------------------------------------------------------
// Expand / collapse
// ---------------------------------------------------------------------------

function toggleExpand(n) {
  n.expanded = !n.expanded;
  renderNodeBody(n);
  relayout();
}

function setAllExpanded(v) {
  if (!_graph) return;
  for (const n of _graph.nodes) {
    if (n.expanded !== v) {
      n.expanded = v;
      renderNodeBody(n);
    }
  }
  relayout();
}

// Re-measure (content changed), re-run layout, re-position, redraw edges. Node
// position changes animate via the CSS transition on .qp-node. Ranks and
// routing chains are unaffected by expand/collapse, so they're reused.
function relayout() {
  if (!_graph || !_laidOut) return;
  measureNodes();
  layout(_graph);
  positionNodes();
  drawEdges();
  renderMinimap();
  updateMinimapViewport();
}

// ---------------------------------------------------------------------------
// Layout application: measure -> position -> edges
// ---------------------------------------------------------------------------

function maybeLayout() {
  if (!_graph || _laidOut) return;
  const rect = _viewport.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return; // still hidden; wait for onShow
  measureNodes();
  layout(_graph);
  positionNodes();
  drawEdges();
  _laidOut = true;
  renderMinimap();
  fit();
}

function measureNodes() {
  for (const n of _graph.nodes) {
    // offsetWidth/Height are layout-position independent; safe to read here.
    n.w = n.el.offsetWidth || 160;
    n.h = n.el.offsetHeight || 64;
  }
}

function positionNodes() {
  for (const n of _graph.nodes) {
    n.el.style.left = `${n.x - n.w / 2}px`;
    n.el.style.top = `${n.y}px`;
  }
}

// ---------------------------------------------------------------------------
// Edges
// ---------------------------------------------------------------------------

function drawEdges() {
  _edgesG.innerHTML = "";
  // Assign port slots so multiple edges to/from a node spread along its border.
  const inSlots = new Map(); // nodeId -> ordered incoming edges
  const outSlots = new Map(); // nodeId -> ordered outgoing edges
  for (const n of _graph.nodes) {
    inSlots.set(n.id, []);
    outSlots.set(n.id, []);
  }
  for (const e of _graph.edges) {
    inSlots.get(e.to.id).push(e);
    outSlots.get(e.from.id).push(e);
  }
  // Order anchors by the adjacent waypoint's x (the near virtual for long
  // edges, else the opposite node) so edges don't needlessly cross at a port.
  const childSideX = (e) => (e.chain.length ? e.chain[e.chain.length - 1].x : e.to.x);
  const parentSideX = (e) => (e.chain.length ? e.chain[0].x : e.from.x);
  for (const arr of inSlots.values()) arr.sort((a, b) => parentSideX(a) - parentSideX(b));
  for (const arr of outSlots.values()) arr.sort((a, b) => childSideX(a) - childSideX(b));

  const NS = "http://www.w3.org/2000/svg";
  for (const e of _graph.edges) {
    const ins = inSlots.get(e.to.id);
    const outs = outSlots.get(e.from.id);
    const inIdx = ins.indexOf(e);
    const outIdx = outs.indexOf(e);

    // Start = child (lower) TOP border; end = parent (higher) BOTTOM border.
    const sx = e.from.x - e.from.w / 2 + (e.from.w * (outIdx + 1)) / (outs.length + 1);
    const sy = e.from.y; // top of child
    const ex = e.to.x - e.to.w / 2 + (e.to.w * (inIdx + 1)) / (ins.length + 1);
    const ey = e.to.y + e.to.h; // bottom of parent

    // Waypoints child -> parent: child top, virtuals (child-side first), parent
    // bottom. e.chain is parent-side -> child-side, so iterate it in reverse.
    const pts = [{ x: sx, y: sy }];
    for (let i = e.chain.length - 1; i >= 0; i--) {
      pts.push({ x: e.chain[i].x, y: e.chain[i].y });
    }
    pts.push({ x: ex, y: ey });

    const path = document.createElementNS(NS, "path");
    path.setAttribute("class", "qp-edge");
    path.setAttribute("d", edgePathD(pts));
    path.setAttribute("stroke-width", edgeWidth(e.rows));
    _edgesG.appendChild(path);
    e.pathEl = path;

    if (e.rows != null) {
      // Label at the midpoint of the central routed segment.
      const mi = pts.length >> 1;
      const a = pts[Math.max(0, mi - 1)], b = pts[mi];
      const label = document.createElementNS(NS, "text");
      label.setAttribute("class", "qp-edge-label");
      label.setAttribute("x", (a.x + b.x) / 2);
      label.setAttribute("y", (a.y + b.y) / 2);
      label.textContent = fmtInt(e.rows);
      _edgesG.appendChild(label);
      e.labelEl = label;
    }
  }
}

// Smooth vertical-flow curve through the waypoints (vertical tangents at each,
// so the path leaves/enters every box and lane straight up-and-down).
function edgePathD(pts) {
  let d = `M ${pts[0].x} ${pts[0].y}`;
  for (let i = 1; i < pts.length; i++) {
    const p0 = pts[i - 1], p1 = pts[i];
    const my = (p0.y + p1.y) / 2;
    d += ` C ${p0.x} ${my} ${p1.x} ${my} ${p1.x} ${p1.y}`;
  }
  return d;
}

function edgeWidth(rows) {
  if (rows == null || _graph.maxRows <= 0) return 1.2;
  return 1.2 + 30 * Math.pow(Math.max(0, rows) / _graph.maxRows, 0.75);
}

// ---------------------------------------------------------------------------
// Zoom / pan (d3) + fit
// ---------------------------------------------------------------------------

function initZoom() {
  if (_zoom) return;
  _zoom = _d3
    .zoom()
    .scaleExtent([0.15, 4])
    .filter((event) => {
      // Wheel always zooms (except over the minimap). Drag-pan only from empty
      // canvas — not from a node (so nodes stay clickable) or the minimap.
      if (event.target.closest && event.target.closest(".qp-minimap")) return false;
      if (event.type === "wheel") return true;
      return !(event.target.closest && event.target.closest(".qp-node"));
    })
    .on("zoom", (event) => applyTransform(event.transform));
  _d3.select(_viewport).call(_zoom).on("dblclick.zoom", null);
}

function applyTransform(t) {
  _transform = t;
  _edgesG.setAttribute("transform", `translate(${t.x},${t.y}) scale(${t.k})`);
  _nodeLayer.style.transform = `translate(${t.x}px,${t.y}px) scale(${t.k})`;
  updateMinimapViewport();
}

function fit() {
  if (!_graph || !_laidOut || !_zoom) return;
  const rect = _viewport.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;
  const gw = _graph.w || 1, gh = _graph.h || 1;
  const k = Math.min(
    (rect.width - 2 * FIT_PAD) / gw,
    (rect.height - 2 * FIT_PAD) / gh,
    1.4,
  );
  const kk = Math.max(0.15, k);
  const tx = (rect.width - gw * kk) / 2;
  const ty = (rect.height - gh * kk) / 2;
  const t = _d3.zoomIdentity.translate(tx, ty).scale(kk);
  _d3.select(_viewport).call(_zoom.transform, t);
}

// ---------------------------------------------------------------------------
// Minimap
// ---------------------------------------------------------------------------

const MM_W = 168, MM_H = 120, MM_PAD = 8;

function minimapScale() {
  if (!_graph || !_graph.w || !_graph.h) return { s: 1, ox: 0, oy: 0 };
  const s = Math.min(
    (MM_W - 2 * MM_PAD) / _graph.w,
    (MM_H - 2 * MM_PAD) / _graph.h,
  );
  const ox = (MM_W - _graph.w * s) / 2;
  const oy = (MM_H - _graph.h * s) / 2;
  return { s, ox, oy };
}

function renderMinimap() {
  if (!_graph) return;
  _minimapSvg.setAttribute("viewBox", `0 0 ${MM_W} ${MM_H}`);
  _minimapSvg.innerHTML = "";
  const NS = "http://www.w3.org/2000/svg";
  const { s, ox, oy } = minimapScale();

  for (const e of _graph.edges) {
    const line = document.createElementNS(NS, "line");
    line.setAttribute("class", "qp-mm-edge");
    line.setAttribute("x1", ox + e.from.x * s);
    line.setAttribute("y1", oy + e.from.y * s);
    line.setAttribute("x2", ox + e.to.x * s);
    line.setAttribute("y2", oy + (e.to.y + e.to.h) * s);
    _minimapSvg.appendChild(line);
  }
  for (const n of _graph.nodes) {
    const rect = document.createElementNS(NS, "rect");
    rect.setAttribute("class", "qp-mm-node");
    rect.setAttribute("x", ox + (n.x - n.w / 2) * s);
    rect.setAttribute("y", oy + n.y * s);
    rect.setAttribute("width", Math.max(2, n.w * s));
    rect.setAttribute("height", Math.max(2, n.h * s));
    rect.setAttribute("fill", colorForOperatorType(n.type));
    _minimapSvg.appendChild(rect);
  }
  const vp = document.createElementNS(NS, "rect");
  vp.setAttribute("class", "qp-mm-viewport");
  _minimapSvg.appendChild(vp);
  _mmViewportRect = vp;
  updateMinimapViewport();
}

let _mmViewportRect = null;

function updateMinimapViewport() {
  if (!_mmViewportRect || !_transform || !_graph) return;
  const rect = _viewport.getBoundingClientRect();
  const t = _transform;
  const { s, ox, oy } = minimapScale();
  // Visible graph-space region = inverse of the current transform.
  const gx = -t.x / t.k;
  const gy = -t.y / t.k;
  const gw = rect.width / t.k;
  const gh = rect.height / t.k;
  _mmViewportRect.setAttribute("x", ox + gx * s);
  _mmViewportRect.setAttribute("y", oy + gy * s);
  _mmViewportRect.setAttribute("width", gw * s);
  _mmViewportRect.setAttribute("height", gh * s);
}

function wireMinimap() {
  let dragging = false;
  const centerOn = (clientX, clientY) => {
    if (!_graph || !_transform || !_zoom) return;
    const box = _minimapSvg.getBoundingClientRect();
    const { s, ox, oy } = minimapScale();
    // minimap pixel -> svg viewBox coord -> graph coord
    const mx = ((clientX - box.left) / box.width) * MM_W;
    const my = ((clientY - box.top) / box.height) * MM_H;
    const gx = (mx - ox) / s;
    const gy = (my - oy) / s;
    const rect = _viewport.getBoundingClientRect();
    const k = _transform.k;
    const tx = rect.width / 2 - gx * k;
    const ty = rect.height / 2 - gy * k;
    _d3.select(_viewport).call(_zoom.transform, _d3.zoomIdentity.translate(tx, ty).scale(k));
  };
  _minimap.addEventListener("pointerdown", (e) => {
    dragging = true;
    _minimap.setPointerCapture(e.pointerId);
    centerOn(e.clientX, e.clientY);
  });
  _minimap.addEventListener("pointermove", (e) => {
    if (dragging) centerOn(e.clientX, e.clientY);
  });
  _minimap.addEventListener("pointerup", (e) => {
    dragging = false;
    try { _minimap.releasePointerCapture(e.pointerId); } catch {}
  });
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

function operatorRowIds(n) {
  const ids = [];
  for (const oid of n.operatorIds) {
    const rid = _opIdToRowId.get(oid);
    if (rid != null) ids.push(rid);
  }
  return ids;
}

// Plain click: select this node's operator row(s). Shift -> additive toggle.
function selectNodeOperators(n, additive) {
  const items = operatorRowIds(n).map((id) => ({ type: "operators", id }));
  if (!items.length) return;
  commitSelection(items, additive);
}

// Alt click: select the operator(s) + all their kernels (and memcpys/memsets
// where linkable) via operator_id — same set the timeline's operator-click
// produces, but keyed on the foreign key instead of time containment.
async function selectNodeChildren(n, additive) {
  const items = operatorRowIds(n).map((id) => ({ type: "operators", id }));
  const opIds = n.operatorIds.filter((v) => Number.isFinite(v));
  if (opIds.length) {
    const inList = opIds.join(",");
    for (const t of ["kernels", "memcpys", "memsets"]) {
      if (!(await tableHasOperatorId(t))) continue;
      try {
        const r = await duckdb.query(`SELECT id FROM ${t} WHERE operator_id IN (${inList})`);
        for (const row of r.rows) items.push({ type: t, id: Number(row.id) });
      } catch (err) {
        console.warn(`query-plan: child query on ${t} failed:`, err);
      }
    }
  }
  if (!items.length) return;
  commitSelection(items, additive);
}

function commitSelection(items, additive) {
  if (additive) {
    const next = new Set(getState().selection);
    // Toggle: if the whole set is already selected, remove it; else add it.
    const keys = items.map((it) => selectionKey(it.type, it.id));
    const allPresent = keys.every((k) => next.has(k));
    for (const k of keys) {
      if (allPresent) next.delete(k);
      else next.add(k);
    }
    setSelection([...next]);
  } else {
    setSelection(items);
  }
}

async function tableHasOperatorId(table) {
  if (_hasOpId.has(table)) return _hasOpId.get(table);
  let has = false;
  try {
    const r = await duckdb.query(`SELECT * FROM ${table} LIMIT 0`);
    has = r.schema.some((c) => c.name === "operator_id");
  } catch {
    has = false;
  }
  _hasOpId.set(table, has);
  return has;
}

function onStateChange(state, changed) {
  if (!_graph) return;
  if (changed.includes("selection")) applySelectionClasses(state.selection);
}

function applySelectionClasses(selection) {
  if (!_graph) return;
  for (const n of _graph.nodes) {
    const sel = operatorRowIds(n).some((rid) =>
      selection.has(selectionKey("operators", rid)),
    );
    n.el?.classList.toggle("qp-selected", sel);
  }
}

// ---------------------------------------------------------------------------
// Plan-driven labels / metric formatting
// ---------------------------------------------------------------------------

function operatorLabel(type) {
  const ot = _plan?.operatorTypes?.[type];
  return (ot && ot.label) || type || "operator";
}

function summaryKeysFor(n) {
  const ot = _plan?.operatorTypes?.[n.type];
  if (ot && Array.isArray(ot.summaryMetrics)) return ot.summaryMetrics;
  if (Array.isArray(_plan?.summaryMetrics)) return _plan.summaryMetrics; // legacy global
  return n.metrics.output_rows != null ? ["output_rows"] : [];
}

function metricMeta(key) {
  return _plan?.metricMeta?.[key] || null;
}

function metricLabel(key) {
  const m = metricMeta(key);
  return (m && m.label) || key;
}

function fmtMetric(key, value) {
  const m = metricMeta(key);
  const fmt = m && m.format;
  let out;
  if (fmt === "int") out = fmtInt(value);
  else if (fmt === "float") out = typeof value === "number" ? value.toFixed(2) : String(value);
  else if (typeof value === "number") out = Number.isInteger(value) ? fmtInt(value) : value.toFixed(2);
  else out = String(value);
  if (m && m.unit && fmt !== "duration") out += ` ${m.unit}`;
  return out;
}

function timePct(n) {
  const t = numberOr(n.metrics.cycles, 0) || 0;
  if (!_graph || _graph.totalCycles <= 0) return 0;
  return (t / _graph.totalCycles) * 100;
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function numberOr(v, fallback) {
  if (v == null) return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtInt(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  return Math.round(n).toLocaleString();
}

function showEmpty(msg) {
  if (_emptyEl) {
    _emptyEl.textContent = msg;
    _emptyEl.style.display = "flex";
  }
  if (_nodeLayer) _nodeLayer.innerHTML = "";
  if (_edgesG) _edgesG.innerHTML = "";
  if (_minimap) _minimap.style.display = "none";
}

function hideEmpty() {
  if (_emptyEl) _emptyEl.style.display = "none";
  if (_minimap) _minimap.style.display = "";
}
