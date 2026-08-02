// js/views/query.js
//
// Query view (main-area tab, alongside timeline / query plan).
//
// Shows the canonical TPC-H SQL text for the active query as read-only,
// code-formatted text. The 22 queries are fixed across all datasets, so
// the text is a single static asset (data/tpch-queries.json), fetched once
// and cached for the page's lifetime — it is NOT partition data.
//
// Lifecycle matches the other main-area views: mount() once into a pane that
// inspector.js shows/hides; the view subscribes to state and re-renders when
// `query` changes (a subbar-driven query switch reloads in place via
// switchPartition(), which never remounts this view).
import { getState, subscribe } from "../state.js";

let _container = null;
let _unsubscribe = null;
let _queries = null;        // { "1": "SELECT ...", ... } once loaded
let _loadPromise = null;    // de-dupe concurrent loads
let _renderedQuery = null;  // guard so we only re-render when the number changes
let _hljsPromise = null;    // de-dupe the highlight.js loader

// Lazily load highlight.js (core + SQL grammar + a theme) from CDN once.
// Resolves to the global `hljs` object, or null if the CDN is unreachable —
// in which case we fall back to plain, unhighlighted text.
function loadHljs() {
  if (window.hljs) return Promise.resolve(window.hljs);
  if (_hljsPromise) return _hljsPromise;

  const VERSION = "11.9.0";
  const base = `https://cdnjs.cloudflare.com/ajax/libs/highlight.js/${VERSION}`;

  const loadScript = (src) =>
    new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error(`failed to load ${src}`));
      document.head.appendChild(s);
    });

  // Theme stylesheet (non-blocking; highlighting still works without it).
  if (!document.querySelector('link[data-hljs-theme]')) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = `${base}/styles/github.min.css`;
    link.setAttribute("data-hljs-theme", "");
    document.head.appendChild(link);
  }

  _hljsPromise = loadScript(`${base}/highlight.min.js`)
    .then(() => loadScript(`${base}/languages/sql.min.js`))
    .then(() => window.hljs)
    .catch((err) => {
      console.warn("query view: syntax highlighting unavailable:", err);
      return null;
    });

  return _hljsPromise;
}

// Fetch the static query set once. Cached forever (refresh cadence is months,
// and these never change across datasets anyway).
function loadQueries() {
  if (_queries) return Promise.resolve(_queries);
  if (_loadPromise) return _loadPromise;
  _loadPromise = fetch("data/tpch-queries.json")
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((j) => {
      _queries = j;
      return j;
    });
  return _loadPromise;
}

export function mount(container) {
  _container = container;
  container.classList.add("query-view");
  container.innerHTML = `
    <div class="query-view-inner">
      <pre class="query-view-code"><code class="language-sql"></code></pre>
      <div class="query-view-status"></div>
      <div class="query-view-attribution">
        Query text from the
        <a href="https://duckdb.org/docs/current/core_extensions/tpch"
           target="_blank" rel="noopener noreferrer">DuckDB TPC-H extension</a>.
      </div>
    </div>
  `;
  _unsubscribe = subscribe(onStateChange);
  loadHljs();
  render();
}

function onStateChange(state, changed) {
  // Only the active query number affects this view. Datasets/config/sf don't
  // change the canonical SQL text.
  if (changed.includes("query")) render();
}

// Apply highlight.js to the code element if it's available, else leave the
// plain text in place. Safe to call repeatedly on the same element.
function highlight(codeEl) {
  const hljs = window.hljs;
  if (!hljs) {
    // Highlighter not ready yet — load it and re-highlight on arrival, but
    // only if we're still showing the same content.
    loadHljs().then((h) => {
      if (h && _container && codeEl.isConnected) highlight(codeEl);
    });
    return;
  }
  // hljs sets a `data-highlighted` attr and skips re-runs; clear it so a
  // query switch re-highlights the freshly-set text.
  delete codeEl.dataset.highlighted;
  codeEl.className = "language-sql";
  hljs.highlightElement(codeEl);
}

function render() {
  if (!_container) return;
  const q = getState().query;
  const codeEl = _container.querySelector("code");
  const statusEl = _container.querySelector(".query-view-status");

  if (!_queries) {
    // Not loaded yet (or first paint). Show a placeholder, kick the fetch,
    // and let it re-enter render() once resolved.
    codeEl.textContent = "";
    statusEl.textContent = "Loading query text…";
    loadQueries()
      .then(() => {
        // Only repaint if we're still on the same view instance.
        if (_container) render();
      })
      .catch((err) => {
        if (statusEl.isConnected) {
          statusEl.textContent = `Failed to load query text: ${err.message}`;
        }
      });
    return;
  }

  const sql = _queries[String(q)];
  if (sql == null) {
    // textContent (not innerHTML) — the SQL is plain text, never markup.
    codeEl.textContent = "";
    statusEl.textContent = `No canonical text on file for query ${q}.`;
  } else {
    codeEl.textContent = sql;
    statusEl.textContent = "";
    highlight(codeEl);
  }
  _renderedQuery = q;
}

export function destroy() {
  if (_unsubscribe) _unsubscribe();
  _unsubscribe = null;
  if (_container) {
    _container.classList.remove("query-view");
    _container.innerHTML = "";
  }
  _container = null;
  _renderedQuery = null;
  // Intentionally keep _queries / _loadPromise cached at module scope — the
  // text is identical across every partition and dataset, so there's no
  // reason to refetch if the inspector remounts.
  // (_hljsPromise / window.hljs also stay cached — the library is page-global.)
}
