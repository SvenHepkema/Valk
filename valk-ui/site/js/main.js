// Single-page-app entry point.
//
// Responsibilities:
//   1. Load manifest.json once.
//   2. PREWARM DuckDB-WASM (fire-and-forget) so the ~1.5s engine instantiate
//      overlaps with the user reading the title/overview page. The instance
//      is a module singleton in duckdb.js and survives every in-app
//      navigation.
//   3. Register the five views with the router and start routing.

import { loadManifest } from "./manifest.js";
import { initDB } from "./duckdb.js";
import { initRouter, start } from "./router.js";

import * as title from "./pages/title.js";
import * as overview from "./pages/overview.js";
import * as inspector from "./pages/inspector.js";
import * as schema from "./pages/schema.js";
import * as about from "./pages/about.js";

async function boot() {
  const app = document.getElementById("app");

  // Prewarm the DuckDB engine immediately. Ignore errors here; the inspector
  // view will surface any real failure when it actually queries.
  initDB().catch((err) => console.warn("DuckDB prewarm failed:", err));

  let manifest;
  try {
    manifest = await loadManifest();
  } catch (err) {
    app.innerHTML =
      `<div class="fatal-error"><h2>Failed to start</h2><pre>Could not load manifest.json: ${
        (err && err.message) || err
      }</pre></div>`;
    return;
  }

  initRouter({
    container: app,
    manifest,
    views: { title, overview, inspector, schema, about },
  });
  await start();
}

boot();
