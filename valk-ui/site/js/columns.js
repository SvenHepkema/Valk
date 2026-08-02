// Loads and exposes the per-dataset columns.json.
//
// columns.json shape:
//   { kernels: { col_name: { description, formula, unit } }, memcpys: {...}, ... }
//
// `lookup(table, column)` returns the entry or null. `format(value, table, column)`
// formats a value with the column's unit, falling back to plain stringification.

import { datasetPath } from "./manifest.js";

const _cache = new Map(); // datasetId -> parsed json

export async function loadColumns(datasetId) {
  if (_cache.has(datasetId)) return _cache.get(datasetId);
  const url = `${datasetPath(datasetId)}/columns.json`;
  try {
    const res = await fetch(url);
    if (!res.ok) {
      // Missing columns.json is non-fatal — just no tooltips.
      _cache.set(datasetId, {});
      return {};
    }
    const j = await res.json();
    _cache.set(datasetId, j);
    return j;
  } catch (err) {
    console.warn("columns.json load failed:", err);
    _cache.set(datasetId, {});
    return {};
  }
}

export function lookup(columns, table, column) {
  const t = columns?.[table];
  if (!t) return null;
  return t[column] ?? null;
}

export function hasColumnDoc(columns, table, column) {
  return lookup(columns, table, column) !== null;
}

/**
 * Format a number "in full": never scientific notation, with a thousands
 * separator (comma) grouping the integer part. Accepts Number or BigInt;
 * anything else is stringified.
 *
 * Integers (and BigInts) are grouped as-is. Floats use JS's shortest
 * round-trip decimal (`Number.prototype.toString`), with any exponent expanded
 * back to plain decimal — so we neither show scientific notation nor expose
 * floating-point noise digits (e.g. 0.1 stays "0.1", not "0.1000000000000…").
 * Very small values like 3.4e-7 render in full as "0.00000034".
 */
export function formatNumberFull(value) {
  if (value == null) return "";
  if (typeof value === "bigint") return groupDecimalString(value.toString());
  if (typeof value !== "number") return String(value);
  if (!Number.isFinite(value)) return String(value); // NaN / Infinity
  // toPlainDecimalString is a no-op for numbers toString() already renders in
  // plain form (the common case); it only does work for magnitudes large or
  // small enough that toString() switches to exponential — including large
  // integers like 1e21, which Number.isInteger() reports true for.
  return groupDecimalString(toPlainDecimalString(value));
}

// Expand a JS number's string form to a plain (non-exponential) decimal.
// `toString()` already gives the shortest round-trip digits but switches to
// exponential notation for very large/small magnitudes; this reverses that.
function toPlainDecimalString(num) {
  let s = num.toString();
  if (s.indexOf("e") < 0 && s.indexOf("E") < 0) return s;
  let sign = "";
  if (s[0] === "-") {
    sign = "-";
    s = s.slice(1);
  } else if (s[0] === "+") {
    s = s.slice(1);
  }
  s = s.toLowerCase();
  const eIdx = s.indexOf("e");
  const mant = s.slice(0, eIdx);
  const exp = parseInt(s.slice(eIdx + 1), 10);
  const dot = mant.indexOf(".");
  const intDigits = dot < 0 ? mant : mant.slice(0, dot);
  const fracDigits = dot < 0 ? "" : mant.slice(dot + 1);
  const digits = intDigits + fracDigits;
  const pointPos = intDigits.length + exp; // decimal point offset from the left
  let out;
  if (pointPos <= 0) {
    out = "0." + "0".repeat(-pointPos) + digits;
  } else if (pointPos >= digits.length) {
    out = digits + "0".repeat(pointPos - digits.length);
  } else {
    out = digits.slice(0, pointPos) + "." + digits.slice(pointPos);
  }
  if (out.indexOf(".") >= 0) {
    out = out.replace(/0+$/, "").replace(/\.$/, "");
  }
  return sign + out;
}

// Insert thousands separators into the integer part of a plain decimal string.
// Handles an optional leading sign and an optional fractional part.
function groupDecimalString(s) {
  let sign = "";
  if (s[0] === "-" || s[0] === "+") {
    sign = s[0];
    s = s.slice(1);
  }
  const dot = s.indexOf(".");
  const intPart = dot < 0 ? s : s.slice(0, dot);
  const fracPart = dot < 0 ? "" : s.slice(dot); // includes the "."
  const grouped = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return sign + grouped + fracPart;
}

/**
 * Format a value for display inside a timeline annotation / inspector. Numbers
 * are written in full (no scientific notation, comma-grouped); null/undefined
 * return "". The `entry` arg is accepted for call-site symmetry (unit/formula
 * live there) but numeric formatting does not currently vary by unit.
 */
export function formatValue(value, entry) {
  if (value == null) return "";
  if (typeof value === "number" || typeof value === "bigint") {
    return formatNumberFull(value);
  }
  return String(value);
}
