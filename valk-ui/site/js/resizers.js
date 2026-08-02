// resizers.js
//
// Lightweight pointer-based splitters. Each resizer is a thin draggable bar
// between two flex siblings; dragging drives an explicit pixel size on the
// "primary" element (width or height) with flex:none, letting its sibling
// absorb the remaining space via its own flex:1.
//
// Disabled below the mobile breakpoint where the layout stacks vertically.

const MOBILE_QUERY = "(max-width: 900px)";

export function makeColResizer(handle, target, opts = {}) {
  return install(handle, {
    axis: "x",
    getSize: () => target.getBoundingClientRect().width,
    setSize: (px) => { target.style.width = `${px}px`; target.style.flex = "none"; },
    reset: () => { target.style.width = ""; target.style.flex = ""; },
    target, ...withDefaults(opts),
  });
}

export function makeRowResizer(handle, target, opts = {}) {
  return install(handle, {
    axis: "y",
    getSize: () => target.getBoundingClientRect().height,
    setSize: (px) => { target.style.height = `${px}px`; target.style.flex = "none"; },
    reset: () => { target.style.height = ""; target.style.flex = ""; },
    target, ...withDefaults(opts),
  });
}

function withDefaults({ min = 80, max = Infinity, invert = false } = {}) {
  // min/max may be numbers or zero-arg functions (resolved live each move, so
  // window-driven maxes like () => innerHeight*0.7 stay correct on resize).
  const resolve = (v) => (typeof v === "function" ? v() : v);
  return { getMin: () => resolve(min), getMax: () => resolve(max), invert };
}

function install(handle, opts) {
  const mql = window.matchMedia(MOBILE_QUERY);
  let startPos = 0, startSize = 0, dragging = false;

  function onDown(e) {
    if (mql.matches) return; // stacked mobile layout — no resizing
    dragging = true;
    startPos = opts.axis === "x" ? e.clientX : e.clientY;
    startSize = opts.getSize();
    handle.setPointerCapture(e.pointerId);
    handle.classList.add("resizing");
    document.body.classList.add(opts.axis === "x" ? "resizing-col" : "resizing-row");
    e.preventDefault();
  }

  function onMove(e) {
    if (!dragging) return;
    const pos = opts.axis === "x" ? e.clientX : e.clientY;
    let delta = pos - startPos;
    if (opts.invert) delta = -delta;
    const next = Math.max(opts.getMin(), Math.min(opts.getMax(), startSize + delta));
    opts.setSize(next);
    window.dispatchEvent(new Event("resize")); // ECharts views re-measure
  }

  function onUp(e) {
    if (!dragging) return;
    dragging = false;
    try { handle.releasePointerCapture(e.pointerId); } catch {}
    handle.classList.remove("resizing");
    document.body.classList.remove("resizing-col", "resizing-row");
    window.dispatchEvent(new Event("resize"));
  }

  function onDblClick() {
    opts.reset();
    window.dispatchEvent(new Event("resize"));
  }

  handle.addEventListener("pointerdown", onDown);
  handle.addEventListener("pointermove", onMove);
  handle.addEventListener("pointerup", onUp);
  handle.addEventListener("pointercancel", onUp);
  handle.addEventListener("dblclick", onDblClick);

  return {
    destroy() {
      handle.removeEventListener("pointerdown", onDown);
      handle.removeEventListener("pointermove", onMove);
      handle.removeEventListener("pointerup", onUp);
      handle.removeEventListener("pointercancel", onUp);
      handle.removeEventListener("dblclick", onDblClick);
    },
  };
}
