// Client-side router for the single-page app.
//
// One shell (#app). Five views (title, overview, inspector, schema, about),
// each an ES module exporting:
//     async mount(container, ctx)   // ctx = { manifest, router, params }
//     destroy()                     // teardown; optional
//
// Navigation uses the History API with query-param URLs (?view=...&ds=...),
// so static hosting needs no path rewrites — the server only ever serves
// index.html. Back/forward is handled via popstate.
//
// The DuckDB instance lives in duckdb.js as a module singleton and survives
// across view swaps (that's the whole point of the SPA): the ~1.5s engine
// instantiate is paid once per session, not per navigation.

import { resolveView, buildURL } from "./url.js";

let _container = null;
let _manifest = null;
let _views = null; // { name -> module }
let _current = null; // { name, module }

/**
 * Initialize the router.
 *   container : the #app element
 *   manifest  : loaded manifest.json
 *   views     : { title, overview, inspector, schema, about } -> view modules
 */
export function initRouter({ container, manifest, views }) {
  _container = container;
  _manifest = manifest;
  _views = views;

  window.addEventListener("popstate", () => {
    const { view, params } = resolveView();
    void swap(view, params);
  });
}

/**
 * Resolve the current URL and mount the matching view. Call once at boot.
 */
export async function start() {
  const { view, params } = resolveView();
  // Normalize the URL so a legacy/implicit boot gets an explicit ?view=...
  // without adding a history entry.
  const normalized = buildURL(view, params);
  if (window.location.search !== normalized) {
    window.history.replaceState({ view }, "", normalized);
  }
  await swap(view, params);
}

/**
 * Navigate to a view. Pushes a history entry (unless replace=true), then
 * swaps the mounted view.
 *   view   : "title" | "overview" | "inspector" | "schema" | "about"
 *   params : { dataset, config, sf, query, activeTableTab, sql, mode }
 */
export async function navigate(view, params = {}, { replace = false } = {}) {
  const url = buildURL(view, params);
  if (replace) window.history.replaceState({ view }, "", url);
  else window.history.pushState({ view }, "", url);
  await swap(view, params);
}

async function swap(view, params) {
  // Unknown view names fall back to the title page; in practice resolveView
  // already does this, but defending against a stale view name here keeps the
  // shell robust to programmatic navigate() typos.
  const module = _views[view] || _views.title;
  // Tear down the outgoing view.
  if (_current && _current.module && typeof _current.module.destroy === "function") {
    try {
      _current.module.destroy();
    } catch (err) {
      console.error(`view ${_current.name} destroy() threw:`, err);
    }
  }
  _container.innerHTML = "";
  _current = { name: view, module };
  try {
    await module.mount(_container, { manifest: _manifest, router: routerApi, params });
  } catch (err) {
    console.error(`view ${view} mount() threw:`, err);
    _container.innerHTML =
      `<div class="fatal-error"><h2>Failed to load ${view}</h2><pre>${
        (err && err.message) || err
      }</pre></div>`;
  }
}

export function currentView() {
  return _current ? _current.name : null;
}

// Stable handle passed to views so they don't import the module directly
// (avoids cycles and keeps the surface explicit).
const routerApi = {
  navigate,
  currentView,
  buildURL,
};

export { routerApi };
