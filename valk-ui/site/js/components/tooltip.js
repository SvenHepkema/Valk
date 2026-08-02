// Tooltip helper for column documentation.
//
// attachTooltip(el, { table, column }) attaches a hover tooltip showing the
// description / formula / unit from the active columns.json. Silent no-op if
// no entry exists for that (table, column). The columns object is passed
// in at attach time (callers grab it from columns.js).

let _tipEl = null;
let _activeTarget = null;

function ensureTipEl() {
  if (_tipEl) return _tipEl;
  _tipEl = document.createElement("div");
  _tipEl.className = "tooltip";
  _tipEl.style.position = "fixed";
  _tipEl.style.display = "none";
  _tipEl.style.pointerEvents = "none";
  document.body.appendChild(_tipEl);
  return _tipEl;
}

function show(target, entry) {
  const tip = ensureTipEl();
  let html = "";
  if (entry.description) {
    html += `<div class="tooltip-desc">${escapeHtml(entry.description)}</div>`;
  }
  if (entry.formula) {
    html += `<div class="tooltip-formula"><code>${escapeHtml(entry.formula)}</code></div>`;
  }
  if (entry.unit) {
    html += `<div class="tooltip-unit">unit: ${escapeHtml(entry.unit)}</div>`;
  }
  if (entry.unit) {
    html += `<div class="tooltip-source">source: ${escapeHtml(entry.source)}</div>`;
  }
  if (!html) return;
  tip.innerHTML = html;
  tip.style.display = "block";

  const rect = target.getBoundingClientRect();
  // Position above the target by default, fall back to below if near the top.
  const tipRect = tip.getBoundingClientRect();
  let top = rect.top - tipRect.height - 8;
  if (top < 8) top = rect.bottom + 8;
  let left = rect.left;
  if (left + tipRect.width > window.innerWidth - 8) {
    left = window.innerWidth - tipRect.width - 8;
  }
  tip.style.top = `${top}px`;
  tip.style.left = `${left}px`;
}

function hide() {
  if (_tipEl) _tipEl.style.display = "none";
  _activeTarget = null;
}

function escapeHtml(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[c],
  );
}

/**
 * Attach a column-doc tooltip to `el`. `entryProvider` is a function returning
 * the columns entry (or null) at hover time; this lets the tooltip stay
 * accurate when the partition switches.
 */
export function attachTooltip(el, entryProvider) {
  let entered = false;
  el.addEventListener("mouseenter", () => {
    entered = true;
    const entry = entryProvider();
    if (!entry) return;
    _activeTarget = el;
    show(el, entry);
  });
  el.addEventListener("mouseleave", () => {
    entered = false;
    if (_activeTarget === el) hide();
  });
  el.addEventListener("mousedown", () => {
    if (entered) hide();
  });
}
