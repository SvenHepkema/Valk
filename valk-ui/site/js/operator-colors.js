// Central operator color registry.
//
// Single source of truth for "what color is a HASH_JOIN", shared by the
// timeline and the query-plan view so the two always agree. Colors are
// resolved through a small palette keyed by a `colorKey` (a *category*), which
// makes "all the join variants share one color" a one-line edit: HASH_JOIN /
// INNER_JOIN / LEFT_JOIN / RIGHT_JOIN all map to colorKey "join".
//
// Per partition, the query-plan.json may override colors via:
//   {
//     "palette":       { "join": "#d62728", ... },        // colorKey -> hex
//     "operatorTypes": { "HASH_JOIN": { "colorKey": "join" } | { "color": "#.." } }
//   }
// Anything the plan doesn't specify falls back to the defaults below, and any
// operator type that isn't registered at all falls back to palette.default.
// This keeps the unbounded-operator-set requirement honest: unknown operators
// still render with a sane color.
//
// ingestPlanColors(plan) is called once per partition switch (in inspector.js)
// BEFORE any view renders, so the timeline picks up the same colors on its
// very first paint. Passing null resets to defaults (a partition with no plan
// must not inherit the previous partition's overrides).

// colorKey -> hex. Mirrors the prototype's timeline palette.
const DEFAULT_PALETTE = {
  join: "#d62728",
  filter: "#1f77b4",
  project: "#2ca02c",
  aggregate: "#ffce00",
  scan: "#8c564b",
  default: "#17becf",
};

// Built-in operator-type -> colorKey map. Extended/overridden by the plan.
// Unknown types resolve to palette.default.
const DEFAULT_TYPE_KEYS = {
  HASH_JOIN: "join",
  INNER_JOIN: "join",
  LEFT_JOIN: "join",
  RIGHT_JOIN: "join",
  FILTER: "filter",
  PROJECT: "project",
  GROUP_BY: "aggregate",
  TABLE_SCAN: "scan",
  TABLE_SOURCE: "scan",
};

let _palette = { ...DEFAULT_PALETTE };
let _typeColor = {}; // resolved operator type -> hex

function rebuild(operatorTypes) {
  _typeColor = {};
  // Seed from the built-in type->key map.
  for (const [type, key] of Object.entries(DEFAULT_TYPE_KEYS)) {
    _typeColor[type] = _palette[key] || _palette.default;
  }
  // Apply the plan's per-type overrides (explicit color wins over colorKey).
  if (operatorTypes) {
    for (const [type, def] of Object.entries(operatorTypes)) {
      if (!def) continue;
      if (def.color) _typeColor[type] = def.color;
      else if (def.colorKey) _typeColor[type] = _palette[def.colorKey] || _palette.default;
    }
  }
}

rebuild(null);

/**
 * Merge a plan's color registry over the defaults. `plan` may be null (resets
 * to defaults). Safe to call on every partition switch.
 */
export function ingestPlanColors(plan) {
  _palette = { ...DEFAULT_PALETTE, ...(plan && plan.palette ? plan.palette : {}) };
  rebuild(plan ? plan.operatorTypes : null);
}

/** Resolve the accent color for an operator type, with fallback. */
export function colorForOperatorType(type) {
  return _typeColor[type] || _palette.default;
}

/** The current default/fallback color (for callers that need it directly). */
export function defaultOperatorColor() {
  return _palette.default;
}
