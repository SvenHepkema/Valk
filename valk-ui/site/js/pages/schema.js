// Schema reference view.
//
// Flat rendering of columns.json for the active dataset, grouped by table.
// Router-mounted view. Uses the unified topbar; the dataset selector lives
// in a small subhead row directly below it.

import { loadColumns } from "../columns.js";
import { mountTopbar } from "../components/topbar.js";

let _ctx = null;
let _container = null;
let _datasetId = null;

const LAYOUT = `
  <header id="schema-topbar" class="topbar"></header>
  <div class="schema-subhead">
    <span class="schema-page-label">Schema reference</span>
    <label class="topbar-field">
      <span class="topbar-field-label">dataset</span>
      <select id="schema-dataset" class="topbar-select"></select>
    </label>
  </div>
  <main id="schema-content" class="schema-content"></main>
`;

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

export async function mount(container, ctx) {
  _ctx = ctx;
  _container = container;
  container.classList.add("schema-page");
  container.innerHTML = LAYOUT;

  const manifest = ctx.manifest;
  const params = ctx.params || {};
  _datasetId = params.dataset || manifest.default_dataset || manifest.datasets[0].id;

  mountTopbar(container.querySelector("#schema-topbar"), {
    manifest,
    router: ctx.router,
    currentView: "schema",
    params: { dataset: _datasetId },
  });

  const sel = container.querySelector("#schema-dataset");
  for (const d of manifest.datasets) {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = d.name;
    if (d.id === _datasetId) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.addEventListener("change", () => {
    _datasetId = sel.value;
    // Update URL in place (replaceState — switching the schema dataset isn't
    // a distinct "page" worth a back step) and re-render. Also remount the
    // topbar so its links pick up the new dataset.
    ctx.router.navigate("schema", { dataset: _datasetId }, { replace: true });
    mountTopbar(container.querySelector("#schema-topbar"), {
      manifest,
      router: ctx.router,
      currentView: "schema",
      params: { dataset: _datasetId },
    });
    render(_datasetId);
  });

  await render(_datasetId);
}

export function destroy() {
  if (_container) _container.classList.remove("schema-page");
  _ctx = null;
  _container = null;
}

async function render(datasetId) {
  const content = _container.querySelector("#schema-content");
  content.innerHTML = "<p>Loading…</p>";
  let cols;
  try {
    cols = await loadColumns(datasetId);
  } catch (err) {
    content.innerHTML = `<p class="empty-state">Failed to load columns.json for ${escapeHtml(
      datasetId,
    )}: ${escapeHtml((err && err.message) || String(err))}</p>`;
    return;
  }
  const tables = Object.keys(cols).sort();
  if (!tables.length) {
    content.innerHTML = `<p class="empty-state">No columns.json entries for ${escapeHtml(
      datasetId,
    )}.</p>`;
    return;
  }
  const out = [];
  for (const t of tables) {
    out.push(`<section class="schema-table"><h2>${escapeHtml(t)}</h2>`);
    const entries = Object.entries(cols[t]);
    out.push(
      `<table class="data-table"><thead><tr><th>source</th><th>metric</th><th>unit</th><th>description</th><th>formula</th></tr></thead><tbody>`,
    );
    for (const [name, entry] of entries) {
      out.push(`<tr>
        <td><code>${escapeHtml(entry.source)}</code></td>
        <td><code>${escapeHtml(name)}</code></td>
        <td>${escapeHtml(entry.unit || "")}</td>
        <td>${escapeHtml(entry.description || "")}</td>
        <td>${entry.formula ? `<code>${escapeHtml(entry.formula)}</code>` : ""}</td>
      </tr>`);
    }
    out.push(`</tbody></table></section>`);
  }
  content.innerHTML = out.join("");
}
