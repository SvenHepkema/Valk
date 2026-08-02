// Central shared state with subscribe/notify.
//
// Plain JS pub/sub. Subscribers receive the new state and a `changes` object
// listing the top-level keys that changed in this update. This lets views
// cheaply skip work when the change is irrelevant to them.
//
// `selection` is a Set of keys formatted "type:id" (e.g. "kernels:42").
// `preview` is {type, ids:Set} — a transient hover overlay. Set while a user
//   hovers a bubble to preview that kernel on the timeline WITHOUT committing
//   to it; cleared on mouseout. Views that drive their own layout from
//   selection (e.g. the roofline) ignore preview so hovering never relays them;
//   the timeline honors it as a transient highlight on top of the selection.
// `annotation` is {type, column, source, values} — single global slot.
//   `values` is a Map<id:number, value> taken from the table's query result at
//   annotate time (and rebuilt on re-run / partition switch). It lets the
//   timeline draw computed/derived columns (e.g. `ipc * 2 AS double_ipc`) that
//   don't exist on the base parquet table: the timeline looks the value up by
//   row id instead of re-deriving it. `values` is null when the annotation was
//   set without an `id`-bearing result, in which case the timeline falls back
//   to the base-table column value.
// `sqlQueries` persists across partition switches.
const DEFAULT_STATE = {
  dataset: null,
  config: null,
  sf: null,
  query: null,
  selection: new Set(),
  preview: { type: null, ids: new Set() },
  annotation: { type: null, column: null, source: null, values: null },
  sqlQueries: {},
  activeTableTab: "kernels",
  activeMainTab: "timeline",
  // Loading / error surface for the topbar.
  loading: false,
  error: null,
};
let _state = { ...DEFAULT_STATE };
const _subs = new Set();
export function getState() {
  return _state;
}
/**
 * Apply a patch to state. `patch` is a shallow merge over top-level keys.
 * Subscribers are notified with (newState, changedKeys).
 *
 * For nested fields the caller passes the full replacement object (e.g.
 * to clear preview: { preview: { type: null, ids: new Set() } }).
 */
export function setState(patch) {
  const changed = [];
  for (const k of Object.keys(patch)) {
    if (_state[k] !== patch[k]) changed.push(k);
  }
  if (changed.length === 0) return;
  _state = { ..._state, ...patch };
  for (const fn of _subs) {
    try {
      fn(_state, changed);
    } catch (err) {
      console.error("state subscriber threw:", err);
    }
  }
}
export function subscribe(fn) {
  _subs.add(fn);
  return () => _subs.delete(fn);
}
// --- selection helpers ---
export function selectionKey(type, id) {
  return `${type}:${id}`;
}
export function parseSelectionKey(key) {
  const i = key.indexOf(":");
  if (i < 0) return null;
  return { type: key.slice(0, i), id: Number(key.slice(i + 1)) };
}
export function setSelection(items) {
  // items: iterable of {type, id} or "type:id" strings
  const next = new Set();
  for (const it of items) {
    if (typeof it === "string") next.add(it);
    else next.add(selectionKey(it.type, it.id));
  }
  setState({ selection: next });
}
export function toggleSelection(type, id, additive = false) {
  const key = selectionKey(type, id);
  const cur = _state.selection;
  let next;
  if (additive) {
    next = new Set(cur);
    if (next.has(key)) next.delete(key);
    else next.add(key);
  } else {
    if (cur.size === 1 && cur.has(key)) next = new Set(); // toggle off
    else next = new Set([key]);
  }
  setState({ selection: next });
}
export function clearSelection() {
  if (_state.selection.size === 0) return;
  setState({ selection: new Set() });
}
// --- preview helpers ---
// Transient hover overlay. Distinct channel from selection so that hovering a
// bubble in one view previews it on the timeline without perturbing the
// hovering view's own selection-driven layout.
export function setPreview(type, ids) {
  setState({ preview: { type, ids: new Set(ids) } });
}
export function clearPreview() {
  if (_state.preview.type === null && _state.preview.ids.size === 0) return;
  setState({ preview: { type: null, ids: new Set() } });
}
// --- annotation helpers ---
export function setAnnotation(type, column, source = null, values = null) {
  setState({ annotation: { type, column, source, values } });
}
export function clearAnnotation() {
  if (_state.annotation.type === null && _state.annotation.column === null) return;
  setState({ annotation: { type: null, column: null, source: null, values: null } });
}
// --- sql persistence ---
export function setSql(table, sql) {
  if (_state.sqlQueries[table] === sql) return;
  setState({ sqlQueries: { ..._state.sqlQueries, [table]: sql } });
}
export function getSql(table) {
  return _state.sqlQueries[table] ?? defaultSql(table);
}
export function defaultSql(table) {
  return `SELECT * FROM ${table}`;
}
