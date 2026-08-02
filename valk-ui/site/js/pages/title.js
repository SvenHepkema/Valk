// Title page — the first-impression entry point.
//
// What goes on the screen:
//   - Big Valk logo and project title, subtitle, short description.
//   - A decorative geometric pattern (purely aesthetic, not data) filling the
//     hero area so the page doesn't feel empty.
//   - Institutional logos (Systems Group, ETH).
//   - "Pick a dataset" cards, one per dataset in the manifest. Clicking a card
//     navigates to the overview page for that dataset.
//
// There is NO unified topbar on this page — the title page IS the brand. The
// other four pages share the topbar; this one stands alone.
//
// Selection of a dataset is the only interaction; everything else is read-only
// chrome.

let _ctx = null;
let _container = null;

const TEMPLATE = `
  <div class="title-page">

    <header class="title-header">
      <div class="title-header-left">
        <img class="title-logo" src="/assets/logo_wide.svg" alt="Valk" />
      </div>
      <div class="title-header-right">
        <img class="topbar-systems-logo" src="/assets/systems-group-logo-no-text.svg" alt="Systems Group@ETH Zurich" />
        <img class="topbar-eth-logo" src="/assets/eth-logo-pos.svg" alt="ETH Zurich" />
      </div>
    </header>

    <section class="title-hero">
      <div class="title-hero-deco" aria-hidden="true">${decorativePattern()}</div>
      <div class="title-hero-content">
        <h1 class="title-name">Valk</h1>
        <p class="title-tagline">TPC-H Trace Inspector</p>
        <p class="title-blurb">
          A performance analysis tool for GPU data processing workloads. 
        </p>
      </div>
    </section>

    <section class="title-picker">
      <h2 class="title-picker-heading">Choose a dataset</h2>
      <div id="title-cards" class="title-cards"></div>
    </section>

    <footer class="title-footer">
      <a href="#" data-nav="about">About</a>
    </footer>

  </div>
`;

export async function mount(container, ctx) {
  _ctx = ctx;
  _container = container;
  container.classList.add("title-route");
  container.innerHTML = TEMPLATE;

  const manifest = ctx.manifest;
  const cardsEl = container.querySelector("#title-cards");
  const defaultId = manifest.default_dataset;

  for (const ds of manifest.datasets) {
    cardsEl.appendChild(buildCard(ds, false));
  }

  // Footer links go through the router so we stay an SPA.
  for (const a of container.querySelectorAll('[data-nav]')) {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      const view = a.getAttribute("data-nav");
      // No specific dataset context yet — these land on the default (or
      // first) dataset, which the page itself will figure out.
      ctx.router.navigate(view, {});
    });
  }
}

export function destroy() {
  if (_container) _container.classList.remove("title-route");
  _ctx = null;
  _container = null;
}

// Build a single dataset card.
function buildCard(ds, isDefault) {
  const card = document.createElement("a");
  card.className = "title-card";
  card.href = _ctx.router.buildURL("overview", { dataset: ds.id });
  card.addEventListener("click", (e) => {
    e.preventDefault();
    _ctx.router.navigate("overview", { dataset: ds.id });
  });

  if (isDefault) {
    const badge = document.createElement("span");
    badge.className = "title-card-badge";
    badge.textContent = "default";
    card.appendChild(badge);
  }

  const name = document.createElement("h3");
  name.className = "title-card-name";
  name.textContent = ds.name || ds.id;
  card.appendChild(name);

  if (ds.date) {
    const date = document.createElement("div");
    date.className = "title-card-date";
    date.textContent = ds.date;
    card.appendChild(date);
  }

  if (ds.description) {
    const desc = document.createElement("p");
    desc.className = "title-card-desc";
    desc.textContent = ds.description;
    card.appendChild(desc);
  }

  // Compact stats line: configs / SFs / queries.
  const stats = document.createElement("div");
  stats.className = "title-card-stats";
  const cfgs = (ds.configs && ds.configs.length) || 0;
  const sfs = (ds.scale_factors && ds.scale_factors.length) || 0;
  const qs = (ds.queries && ds.queries.length) || 0;
  stats.append(
    statChip(`${cfgs} ${cfgs === 1 ? "config" : "configs"}`),
    statChip(`${sfs} SF${sfs === 1 ? "" : "s"}`),
    statChip(`${qs} ${qs === 1 ? "query" : "queries"}`),
  );
  card.appendChild(stats);

  // Tiny chip per config id, so users see at a glance what's inside.
  if (ds.configs && ds.configs.length > 0) {
    const cfgRow = document.createElement("div");
    cfgRow.className = "title-card-configs";
    for (const c of ds.configs) {
      const chip = document.createElement("span");
      chip.className = "title-card-config-chip";
      chip.textContent = c.toUpperCase();
      cfgRow.appendChild(chip);
    }
    card.appendChild(cfgRow);
  }

  return card;
}

function statChip(text) {
  const el = document.createElement("span");
  el.className = "title-card-stat";
  el.textContent = text;
  return el;
}

// Decorative geometric SVG pattern for the hero. Pure aesthetic — no data, no
// IP, just an abstract grid of nested squares with subtle accent dots. Sized
// to fill its container via 100% width/height + preserveAspectRatio="none"
// would distort, so we use a fixed viewBox and let CSS contain it.
function decorativePattern() {
  // 12-column grid of nested concentric squares with phase-offset opacity, so
  // it reads as a soft repeating motif rather than rigid graph paper.
  const cells = [];
  const cols = 14;
  const rows = 8;
  const cellSize = 60;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = c * cellSize;
      const y = r * cellSize;
      // Wavy intensity so adjacent cells don't all weigh the same.
      const intensity =
        0.04 +
        0.08 * (0.5 + 0.5 * Math.sin((c + r * 0.7) * 0.6)) +
        ((c + r) % 5 === 0 ? 0.05 : 0);
      const inner = cellSize - 12;
      const innerOffset = (cellSize - inner) / 2;
      const dotR = (c * 7 + r * 11) % 9 < 2 ? 2.4 : 0;
      cells.push(`
        <rect x="${x + innerOffset}" y="${y + innerOffset}"
              width="${inner}" height="${inner}" rx="2"
              fill="none" stroke="currentColor" stroke-width="1"
              opacity="${intensity.toFixed(3)}" />
        ${
          dotR > 0
            ? `<circle cx="${x + cellSize / 2}" cy="${y + cellSize / 2}" r="${dotR}" fill="currentColor" opacity="0.18" />`
            : ""
        }
      `);
    }
  }
  return `
    <svg viewBox="0 0 ${cols * cellSize} ${rows * cellSize}"
         preserveAspectRatio="xMidYMid slice"
         xmlns="http://www.w3.org/2000/svg">
      ${cells.join("")}
    </svg>
  `;
}
