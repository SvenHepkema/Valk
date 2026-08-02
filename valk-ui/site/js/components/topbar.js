// Unified topbar for every page except the title page.
//
// Layout (left to right):
//   [logo] [Valk · TPC-H Trace Inspector]   [nav]   [systems logo] [eth logo]
//
// Where [nav] is the page links in the order Overview · Inspector · Schema ·
// About. The link for the currently active page is visually marked.
//
// The inspector view does NOT cram its dataset/config/sf/query selectors into
// the topbar — those live in a subbar below it (see inspector-subbar.js). That
// way the topbar is identical across every page.
//
// `currentView` decides which nav link gets the active class. `params` carries
// the relevant context (dataset, config, sf, query) so each nav link's URL
// preserves what's already known. Specifically:
//   - Overview link  : carries the current dataset.
//   - Inspector link : carries dataset + config + sf + query. If config/sf/q
//                      aren't set, the inspector page will fall back to the
//                      first available value from the dataset.
//   - Schema link    : carries the current dataset.
//   - About link     : carries the current dataset (so the about page can
//                      link back into context).
//
// `manifest` is used so the topbar's "Inspector" link can pre-fill defaults
// (first config / first sf / first query of the current dataset) when the
// user clicks it without ever having opened the inspector. This matches the
// product decision that all four links are always visible.

import { getDataset } from "../manifest.js";

/**
 * mountTopbar(container, {
 *   manifest, router, currentView,
 *   params: { dataset, config, sf, query },
 * }) -> { refresh(activeView?) }
 *
 * Re-mounting the topbar (rather than refreshing it in place) is cheap and
 * keeps the component stateless. Pages call mountTopbar on mount; they don't
 * need to update it again because the topbar has no per-partition selectors.
 */
export function mountTopbar(container, { manifest, router, currentView, params }) {
  container.innerHTML = "";
  container.className = "topbar";

  // --- Left cluster: logo + title + subtitle ---
  const leftWrap = document.createElement("a");
  leftWrap.className = "topbar-brand";
  leftWrap.href = "#";
  leftWrap.addEventListener("click", (e) => {
    e.preventDefault();
    router.navigate("title", {});
  });

  const logo = document.createElement("img");
  logo.src = "/assets/logo_wide.svg";
  logo.alt = "Valk";
  logo.className = "topbar-logo";
  leftWrap.appendChild(logo);

  const titles = document.createElement("span");
  titles.className = "topbar-brand-text";

  const title = document.createElement("span");
  title.className = "topbar-title";
  title.textContent = "Valk";
  titles.appendChild(title);

  const subtitle = document.createElement("span");
  subtitle.className = "topbar-subtitle";
  subtitle.textContent = "TPC-H Trace Inspector";
  titles.appendChild(subtitle);

  leftWrap.appendChild(titles);
  container.appendChild(leftWrap);

  // Spinner sits next to the brand; pages flip its .active class.
  const spinner = document.createElement("span");
  spinner.className = "topbar-spinner";
  spinner.setAttribute("aria-hidden", "true");
  container.appendChild(spinner);

  // --- Nav links (always all four, current one marked active) ---
  const nav = document.createElement("nav");
  nav.className = "topbar-nav";

  const dataset = params?.dataset || manifest.default_dataset || manifest.datasets[0]?.id;

  // For the Inspector link, pre-resolve a complete (config, sf, query) tuple
  // against the current dataset, so the link works even when the user has
  // never opened the inspector yet (the product decision was: all four nav
  // links always present, clicking Inspector with no selection lands on the
  // first query of the dataset).
  const ds = dataset ? getDataset(manifest, dataset) : null;
  const inspectorParams = resolveInspectorDefaults(ds, params);

  const linkDefs = [
    { id: "home", label: "Home", params: { } },
    { id: "overview", label: "Overview", params: { dataset } },
    { id: "inspector", label: "Inspector", params: inspectorParams },
    { id: "schema", label: "Schema", params: { dataset } },
    { id: "about", label: "About", params: { dataset } },
  ];

  for (const def of linkDefs) {
    const a = document.createElement("a");
    a.className = "topbar-nav-link";
    if (def.id === currentView) a.classList.add("active");
    a.textContent = def.label;
    a.href = router.buildURL(def.id, def.params);
    a.addEventListener("click", (e) => {
      e.preventDefault();
      router.navigate(def.id, def.params);
    });
    // Inspector link is disabled if there's no dataset to land in.
    if (def.id === "inspector" && !inspectorParams.dataset) {
      a.classList.add("disabled");
      a.addEventListener("click", (e) => e.preventDefault(), { capture: true });
    }
    nav.appendChild(a);
  }
  container.appendChild(nav);

  // --- Right cluster: institutional logos ---
  const right = document.createElement("div");
  right.className = "topbar-right";

  const systems = document.createElement("img");
  systems.src = "/assets/systems-group-logo-no-text.svg";
  systems.alt = "Systems Group@ETH Zurich";
  systems.className = "topbar-systems-logo";
  right.appendChild(systems);

  const eth = document.createElement("img");
  eth.src = "/assets/eth-logo-pos.svg";
  eth.alt = "ETH Zurich";
  eth.className = "topbar-eth-logo";
  right.appendChild(eth);

  container.appendChild(right);

  return {
    /** Show or hide the loading spinner next to the brand. */
    setLoading(active) {
      spinner.classList.toggle("active", !!active);
    },
  };
}

// Build a (dataset, config, sf, query) tuple for the inspector link.
// Carries over any params already known; fills the rest from the dataset's
// first available config / sf / query. Returns {dataset:null} if no dataset
// is known so the caller can disable the link.
function resolveInspectorDefaults(dataset, params) {
  if (!dataset) return { dataset: null };
  const known = params || {};
  const config =
    known.config && dataset.configs && dataset.configs.includes(known.config)
      ? known.config
      : (dataset.configs && dataset.configs[0]) || null;
  const sf =
    known.sf != null &&
    dataset.scale_factors &&
    dataset.scale_factors.includes(known.sf)
      ? known.sf
      : (dataset.scale_factors && dataset.scale_factors[0]) || null;
  const query =
    known.query != null &&
    dataset.queries &&
    dataset.queries.includes(known.query)
      ? known.query
      : (dataset.queries && dataset.queries[0]) || null;
  return { dataset: dataset.id, config, sf, query };
}
