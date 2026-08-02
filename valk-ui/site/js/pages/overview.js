// Overview page (was: landing.js).
//
// Renders one matrix per config in the current dataset, stacked vertically.
// The matrix is reachable from the title page; clicking a valid cell drills
// into the inspector.
//
// Page structure:
//   [unified topbar]
//   [overview controls bar: dataset / color mode / show-aggregates]
//   [dataset description + links + meta]
//   [stacked per-config matrices]
//
// The unified topbar carries no per-page state — it's the same on every page.
// The controls bar below it is overview-local.
//
// Color mode is "time" (default) or "speedup:<configId>". It is persisted in
// the URL (replaceState) so a permalink restores both the color mode and the
// reference config used for speedup.

import { getDataset } from "../manifest.js";
import { mountMatrix } from "../components/matrix.js";
import { mountTopbar } from "../components/topbar.js";
import { buildURL } from "../url.js";

let _ctx = null; // { manifest, router, params }
let _els = null;
let _datasetId = null;
let _mode = "time"; // "time" | "speedup:<config>"
let _showTotals = false;

const TEMPLATE = `
  <header id="overview-topbar" class="topbar"></header>

  <div class="overview-subhead">
    <div class="overview-controls">
      <label class="topbar-field">
        <span class="topbar-field-label">dataset</span>
        <select id="overview-dataset" class="topbar-select"></select>
      </label>
      <label class="topbar-field">
        <span class="topbar-field-label">color</span>
        <select id="overview-mode" class="topbar-select"></select>
      </label>
      <label class="topbar-field overview-totals-field">
        <input type="checkbox" id="overview-totals" />
        <span class="topbar-field-label">Show Aggregates</span>
      </label>
      <span class="overview-controls-spacer"></span>
      <span id="overview-dataset-meta" class="overview-dataset-meta"></span>
    </div>

    <p id="overview-description" class="overview-description"></p>
    <div id="overview-links" class="overview-links"></div>
  </div>

  <main id="overview-matrix" class="overview-matrix"></main>
`;

export async function mount(container, ctx) {
  _ctx = ctx;
  container.classList.add("overview-page");
  container.innerHTML = TEMPLATE;

  _els = {
    topbar: container.querySelector("#overview-topbar"),
    datasetSel: container.querySelector("#overview-dataset"),
    modeSel: container.querySelector("#overview-mode"),
    totalsChk: container.querySelector("#overview-totals"),
    matrix: container.querySelector("#overview-matrix"),
    datasetMeta: container.querySelector("#overview-dataset-meta"),
    description: container.querySelector("#overview-description"),
    links: container.querySelector("#overview-links"),
    container,
  };

  const manifest = ctx.manifest;
  const params = ctx.params || {};
  _datasetId = params.dataset || manifest.default_dataset || manifest.datasets[0].id;
  _mode = normalizeMode(params.mode, _datasetId);

  mountTopbar(_els.topbar, {
    manifest,
    router: ctx.router,
    currentView: "overview",
    params: { dataset: _datasetId },
  });

  populateDatasetSelect();
  populateModeSelect();
  _els.totalsChk.checked = _showTotals;

  _els.datasetSel.addEventListener("change", onDatasetChange);
  _els.modeSel.addEventListener("change", onModeChange);
  _els.totalsChk.addEventListener("change", onTotalsChange);

  await refresh({ replaceUrl: true });
}

export function destroy() {
  if (_els && _els.container) {
    _els.container.classList.remove("overview-page");
  }
  _ctx = null;
  _els = null;
  _datasetId = null;
  _mode = "time";
  _showTotals = false;
}

// Coerce a (possibly stale / cross-dataset) mode string into something valid
// for the given dataset. "speedup:<config>" is only valid if <config> exists
// in the dataset; otherwise fall back to raw time.
function normalizeMode(mode, datasetId) {
  if (!mode || mode === "time") return "time";
  if (mode.startsWith("speedup:")) {
    const ref = mode.slice("speedup:".length);
    const d = getDataset(_ctx.manifest, datasetId);
    if (d && d.configs.includes(ref) && d.configs.length > 1) return `speedup:${ref}`;
  }
  return "time";
}

function onDatasetChange() {
  _datasetId = _els.datasetSel.value;
  // Re-validate the mode against the new dataset's config set, then rebuild
  // the mode options (the per-config speedup entries change with the dataset).
  _mode = normalizeMode(_mode, _datasetId);
  populateModeSelect();
  // Remount the topbar so its Inspector link picks up the new dataset's
  // defaults (otherwise clicking Inspector would land in the old dataset).
  mountTopbar(_els.topbar, {
    manifest: _ctx.manifest,
    router: _ctx.router,
    currentView: "overview",
    params: { dataset: _datasetId },
  });
  refresh({ replaceUrl: true });
}

function onModeChange() {
  _mode = _els.modeSel.value;
  refresh({ replaceUrl: true });
}

function onTotalsChange() {
  _showTotals = _els.totalsChk.checked;
  refresh();
}

function populateDatasetSelect() {
  const manifest = _ctx.manifest;
  _els.datasetSel.innerHTML = "";
  for (const d of manifest.datasets) {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = d.name;
    if (d.id === _datasetId) opt.selected = true;
    _els.datasetSel.appendChild(opt);
  }
}

// Mode options: "Execution time" plus one "Speedup vs <CONFIG>" per config in
// the dataset (flat list). Speedup entries only make sense with >1 config.
function populateModeSelect() {
  const d = getDataset(_ctx.manifest, _datasetId);
  _els.modeSel.innerHTML = "";

  const timeOpt = document.createElement("option");
  timeOpt.value = "time";
  timeOpt.textContent = "Execution time";
  _els.modeSel.appendChild(timeOpt);

  if (d && d.configs.length > 1) {
    for (const c of d.configs) {
      const opt = document.createElement("option");
      opt.value = `speedup:${c}`;
      opt.textContent = `Speedup vs ${c.toUpperCase()}`;
      _els.modeSel.appendChild(opt);
    }
  }

  _els.modeSel.value = _mode;
}

async function refresh({ replaceUrl = false } = {}) {
  const d = getDataset(_ctx.manifest, _datasetId);
  if (!d) return;

  // Keep the URL in sync (replaceState — overview control tweaks shouldn't
  // each create a back-button step).
  if (replaceUrl) {
    const url = buildURL("overview", { dataset: _datasetId, mode: _mode });
    window.history.replaceState(history.state, "", url);
  }

  // Date stays in the small meta line; description is its own prominent
  // paragraph; links render as a row of anchors.
  _els.datasetMeta.textContent = d.date ? d.date : "";
  _els.description.textContent = d.description || "";
  _els.description.style.display = d.description ? "" : "none";

  _els.links.innerHTML = "";
  const links = Array.isArray(d.links) ? d.links : [];
  for (const lnk of links) {
    if (!lnk || !lnk.url) continue;
    const a = document.createElement("a");
    a.className = "overview-link";
    a.href = lnk.url;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = lnk.label || lnk.url;
    _els.links.appendChild(a);
  }
  _els.links.style.display = links.length ? "" : "none";

  // Decode mode -> (mode, referenceConfig) for the matrix component.
  let matrixMode = "time";
  let referenceConfig = null;
  if (_mode.startsWith("speedup:")) {
    matrixMode = "speedup";
    referenceConfig = _mode.slice("speedup:".length);
  }

  // Optional per-config inline label, keyed by config id in dataset meta.
  // config_meta: { "<id>": { label: "CUDA 12.4, pinned" }, ... }  (all optional)
  const configMeta = d.config_meta || {};

  // Render one titled matrix per config, in manifest order. Build all section
  // shells synchronously so order is deterministic, then mount matrices into
  // them (each mount is async — they share the cached summary.json fetch).
  _els.matrix.innerHTML = "";
  const mounts = [];
  for (const config of d.configs) {
    const section = document.createElement("section");
    section.className = "overview-config-section";

    const title = document.createElement("h2");
    title.className = "overview-config-title";

    const name = document.createElement("span");
    name.className = "overview-config-name";
    name.textContent = config.toUpperCase();
    title.appendChild(name);

    // Optional short inline config description, right of the name.
    const label = configMeta[config] && configMeta[config].label;
    if (label) {
      const desc = document.createElement("span");
      desc.className = "overview-config-desc";
      desc.textContent = label;
      title.appendChild(desc);
    }

    if (referenceConfig && config === referenceConfig) {
      const badge = document.createElement("span");
      badge.className = "overview-config-ref-badge";
      badge.textContent = "reference";
      title.appendChild(badge);
    }

    // Grand-total headline slot — filled once the matrix resolves.
    const total = document.createElement("span");
    total.className = "overview-config-total";
    title.appendChild(total);

    section.appendChild(title);

    const matrixHost = document.createElement("div");
    section.appendChild(matrixHost);
    _els.matrix.appendChild(section);

    mounts.push(
      mountMatrix(matrixHost, {
        dataset: d,
        config,
        mode: matrixMode,
        referenceConfig,
        router: _ctx.router,
        showTotals: _showTotals,
      }).then((res) => {
        if (res && res.grandTotal) {
          total.textContent =
            (matrixMode === "speedup" ? "Speedup Geometric Mean: " : "Total Execution Time: ") + res.grandTotal;
        }
      }),
    );
  }
  await Promise.all(mounts);
}
