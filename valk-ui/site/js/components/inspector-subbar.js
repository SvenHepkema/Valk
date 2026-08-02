// Inspector subbar — the row of partition selectors that sits directly under
// the unified topbar on the inspector page.
//
// This used to be crammed into the topbar; pulling it out keeps the topbar
// identical across every page (the inspector's selectors don't have analogs
// on overview/schema/about, so trying to share a single chrome was confusing).
//
// Layout (left to right):
//   [dataset ▾] [config ▾] [SF ▾] [Q ▾]    ...    [copy link]
//
// Each dropdown change calls onChange({ dataset?, config?, sf?, query? })
// with a partial patch — the page wires that to its own switchPartition().

import { getState } from "../state.js";
import { copyPermalink } from "../url.js";

export function mountInspectorSubbar(container, { manifest, onChange }) {
  container.innerHTML = "";
  container.className = "subbar";

  const state = getState();
  const dataset =
    manifest.datasets.find((d) => d.id === state.dataset) ?? manifest.datasets[0];

  // Dataset
  const datasetSel = makeSelect(
    "dataset",
    manifest.datasets.map((d) => ({ value: d.id, label: d.name })),
    state.dataset,
  );
  datasetSel.addEventListener("change", () => onChange({ dataset: datasetSel.value }));
  container.appendChild(labeled("dataset", datasetSel));

  // Config (was: GPU)
  const configSel = makeSelect(
    "config",
    dataset.configs.map((c) => ({ value: c, label: configLabel(dataset, c) })),
    state.config,
  );
  configSel.addEventListener("change", () => onChange({ config: configSel.value }));
  container.appendChild(labeled("config", configSel));

  // SF
  const sfSel = makeSelect(
    "sf",
    dataset.scale_factors.map((sf) => ({ value: String(sf), label: String(sf) })),
    state.sf != null ? String(state.sf) : null,
  );
  sfSel.addEventListener("change", () => onChange({ sf: Number(sfSel.value) }));
  container.appendChild(labeled("sf", sfSel));

  // Query
  const qSel = makeSelect(
    "q",
    dataset.queries.map((q) => ({ value: String(q), label: `Q${q}` })),
    state.query != null ? String(state.query) : null,
  );
  qSel.addEventListener("change", () => onChange({ query: Number(qSel.value) }));
  container.appendChild(labeled("query", qSel));

  const spacer = document.createElement("span");
  spacer.className = "subbar-spacer";
  container.appendChild(spacer);

  // Permalink button — copies the current full URL (encodes the partition+sql).
  const permalinkBtn = document.createElement("button");
  permalinkBtn.className = "topbar-button";
  permalinkBtn.type = "button";
  permalinkBtn.textContent = "copy link";
  permalinkBtn.addEventListener("click", async () => {
    const ok = await copyPermalink();
    permalinkBtn.textContent = ok ? "copied" : "failed";
    setTimeout(() => {
      permalinkBtn.textContent = "copy link";
    }, 1500);
  });
  container.appendChild(permalinkBtn);
}

// Compose a friendly config dropdown label: "H100" or "H100 — CUDA 12.4".
// The config_meta map is optional; we use it only when an entry exists with
// a non-empty `label`.
function configLabel(dataset, configId) {
  const base = configId.toUpperCase();
  const meta = dataset.config_meta && dataset.config_meta[configId];
  if (meta && meta.label) return `${base} — ${meta.label}`;
  return base;
}

function labeled(label, el) {
  const wrap = document.createElement("label");
  wrap.className = "topbar-field";
  const lbl = document.createElement("span");
  lbl.className = "topbar-field-label";
  lbl.textContent = label;
  wrap.appendChild(lbl);
  wrap.appendChild(el);
  return wrap;
}

function makeSelect(name, options, selectedValue) {
  const sel = document.createElement("select");
  sel.name = name;
  sel.className = "topbar-select";
  for (const opt of options) {
    const o = document.createElement("option");
    o.value = opt.value;
    o.textContent = opt.label;
    if (opt.value === selectedValue) o.selected = true;
    sel.appendChild(o);
  }
  return sel;
}
