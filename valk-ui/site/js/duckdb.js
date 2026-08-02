// DuckDB-WASM integration.
//
// Design (SPA hot-set model):
// - Loads DuckDB-WASM from jsDelivr. We let selectBundle pick the bundle
//   (EH on modern browsers) — measured faster to instantiate than forcing MVP,
//   and MVP's exception-emulation glue (_setThrew) was unreliable in our
//   hand-rolled worker setup.
// - Parquet is loaded by FETCHING each file ourselves into an ArrayBuffer and
//   registering it as a DuckDB file buffer (registerFileBuffer). read_parquet
//   then reads from memory — no HTTPFS, no range-request-vs-cache question,
//   works identically over file:// and http(s)://.
// - HOT SET: we keep recently-used partitions resident simultaneously (their
//   buffers stay registered and per-partition views stay defined) so that
//   going back-and-forth across a small set of traces is instant. Eviction is
//   by a byte budget, LRU order. The ACTIVE partition is always resident even
//   if it alone exceeds the budget.
// - Per-partition table names are qualified (e.g. "k__<key>__kernels"); the
//   six unqualified base-table views (kernels, memcpys, ...) are repointed to
//   the active partition on switch, so view modules and user SQL keep saying
//   `SELECT * FROM kernels` unchanged.
// - Per-(partition, sql) in-memory result cache so the same query is instant.
//   Evicted for a partition when that partition is evicted.
//
// Public API (stable in shape; renamed arguments dataset/config):
//   await initDB()                                       -> db (prewarmable)
//   await registerPartition(dataset, config, sf, query)  -> makes it the active partition
//   await query(sql)                                     -> { rows, schema } or throws
//   getCurrentPartition()                                -> {dataset, config, sf, query} | null
//   await dropPartition()                                -> evict everything, reset
//   invalidateQueryCache()                               -> clear result cache (all partitions)
//   prefetchPartition(dataset, config, sf, query)        -> warm a partition into the
//                                                           hot set without making it active
//                                                           (fire-and-forget friendly)
//   BASE_TABLE_NAMES

import { partitionPath } from "./manifest.js";

const DUCKDB_CDN = "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.29.0/+esm";

const BASE_TABLES = [
  "kernels",
  "memcpys",
  "memsets",
  "overheads",
  "operators",
  "sampling_metrics",
];

// Byte budget for resident parquet buffers across the hot set. When the sum of
// resident partition sizes exceeds this, least-recently-used partitions are
// evicted (except the active one). Tune here. ~512 MB is comfortable for
// SF<=10; large SF=100 partitions may exceed it alone and simply won't share
// residence with others.
const HOT_SET_BYTE_BUDGET = 512 * 1024 * 1024;

let _db = null;
let _conn = null;
let _initPromise = null;

let _currentPartition = null; // {dataset, config, sf, query}

// Resident partitions: key -> {
//   key, part:{dataset,config,sf,query}, bytes:Number,
//   files: Map<table, registeredFileName>,
//   lastUsed: Number (monotonic)
// }
const _resident = new Map();
// In-flight registrations: key -> Promise, to dedupe concurrent prefetch+switch.
const _inflight = new Map();
let _useTick = 0;

let _resultCache = new Map(); // key: `${partKey}::${sql}` -> {rows, schema}

function partKey(p) {
  return p ? `${p.dataset}/${p.config}/sf${p.sf}/q${p.query}` : null;
}

// Registered DuckDB file name for a (partitionKey, table) parquet buffer.
function bufferName(key, table) {
  // Slashes are fine in DuckDB file names, but keep it flat and unambiguous.
  const safe = key.replace(/[^A-Za-z0-9]+/g, "_");
  return `p__${safe}__${table}.parquet`;
}

// Per-partition view name (qualified). The unqualified `kernels` etc. views
// are aliases repointed to the active partition.
function qualifiedView(key, table) {
  const safe = key.replace(/[^A-Za-z0-9]+/g, "_");
  return `v__${safe}__${table}`;
}

export async function initDB() {
  if (_db) return _db;
  if (_initPromise) return _initPromise;

  _initPromise = (async () => {
    const duckdb = await import(DUCKDB_CDN);
    const bundles = duckdb.getJsDelivrBundles();
    // Let selectBundle choose (EH on modern browsers). Do NOT force MVP.
    const bundle = await duckdb.selectBundle(bundles);

    const workerBlob = new Blob([`importScripts("${bundle.mainWorker}");`], {
      type: "text/javascript",
    });
    const workerUrl = URL.createObjectURL(workerBlob);

    const worker = new Worker(workerUrl);
    const logger = new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING);
    const db = new duckdb.AsyncDuckDB(logger, worker);
    await db.instantiate(bundle.mainModule, bundle.pthreadWorker);

    _conn = await db.connect();
    _db = db;
    try {
      URL.revokeObjectURL(workerUrl);
    } catch {}
    return _db;
  })();

  return _initPromise;
}

export function getCurrentPartition() {
  return _currentPartition;
}

// --- residency management -------------------------------------------------

function residentBytes() {
  let sum = 0;
  for (const e of _resident.values()) sum += e.bytes;
  return sum;
}

/**
 * Evict least-recently-used resident partitions until residentBytes fits the
 * budget. Never evicts `keepKey` (the active/just-loaded partition).
 */
async function enforceBudget(keepKey) {
  if (residentBytes() <= HOT_SET_BYTE_BUDGET) return;
  // Candidates sorted oldest-first, excluding keepKey.
  const candidates = [..._resident.values()]
    .filter((e) => e.key !== keepKey)
    .sort((a, b) => a.lastUsed - b.lastUsed);
  for (const e of candidates) {
    if (residentBytes() <= HOT_SET_BYTE_BUDGET) break;
    await evictPartition(e.key);
  }
}

async function evictPartition(key) {
  const e = _resident.get(key);
  if (!e) return;
  // Drop qualified views, then drop the file buffers.
  for (const t of BASE_TABLES) {
    try {
      await _conn.query(`DROP VIEW IF EXISTS ${qualifiedView(key, t)}`);
    } catch (err) {
      console.warn(`evict: failed to drop view ${qualifiedView(key, t)}:`, err);
    }
  }
  for (const [, fname] of e.files) {
    try {
      // dropFile releases the registered buffer's memory.
      await _db.dropFile(fname);
    } catch (err) {
      console.warn(`evict: failed to drop file ${fname}:`, err);
    }
  }
  _resident.delete(key);
  // Drop this partition's cached query results.
  const prefix = `${key}::`;
  for (const k of [..._resultCache.keys()]) {
    if (k.startsWith(prefix)) _resultCache.delete(k);
  }
}

/**
 * Ensure a partition's parquet is fetched, registered as file buffers, and has
 * its qualified views defined. Idempotent and deduped across concurrent calls.
 * Does NOT make it active and does NOT repoint the unqualified views.
 * Returns the resident entry.
 */
async function ensureResident(dataset, config, sf, query) {
  await initDB();
  const part = { dataset, config, sf, query };
  const key = partKey(part);

  const existing = _resident.get(key);
  if (existing) {
    existing.lastUsed = ++_useTick;
    return existing;
  }
  if (_inflight.has(key)) return _inflight.get(key);

  const job = (async () => {
    const base = partitionPath(dataset, config, sf, query);
    // Fetch all six parquet files in parallel.
    const fetched = await Promise.all(
      BASE_TABLES.map(async (t) => {
        const url = `${base}/${t}.parquet`;
        const res = await fetch(url);
        if (!res.ok) throw new Error(`${t}.parquet: ${res.status} ${res.statusText}`);
        const buf = new Uint8Array(await res.arrayBuffer());
        return { table: t, buf };
      }),
    );

    let bytes = 0;
    const files = new Map();
    for (const { table, buf } of fetched) {
      const fname = bufferName(key, table);
      // Register the buffer with DuckDB's virtual filesystem.
      await _db.registerFileBuffer(fname, buf);
      files.set(table, fname);
      bytes += buf.byteLength;
      // Define the qualified view for this (partition, table).
      await _conn.query(
        `CREATE OR REPLACE VIEW ${qualifiedView(key, table)} AS SELECT * FROM read_parquet('${fname}')`,
      );
    }

    const entry = { key, part, bytes, files, lastUsed: ++_useTick };
    _resident.set(key, entry);
    // Make room if we've gone over budget (won't evict this key).
    await enforceBudget(key);
    return entry;
  })();

  _inflight.set(key, job);
  try {
    return await job;
  } finally {
    _inflight.delete(key);
  }
}

/**
 * Repoint the unqualified base-table views (kernels, memcpys, ...) at a
 * resident partition's qualified views.
 */
async function pointAliasesTo(key) {
  for (const t of BASE_TABLES) {
    await _conn.query(
      `CREATE OR REPLACE VIEW ${t} AS SELECT * FROM ${qualifiedView(key, t)}`,
    );
  }
}

// --- public partition API --------------------------------------------------

/**
 * Make (dataset, config, sf, query) the active partition. Fetches+registers it
 * if not already resident (hot set), then repoints the unqualified views. If
 * the partition is already resident (revisit), this is just an alias repoint —
 * no fetch. Touches LRU and enforces the byte budget.
 */
export async function registerPartition(dataset, config, sf, query) {
  const entry = await ensureResident(dataset, config, sf, query);
  entry.lastUsed = ++_useTick;
  await pointAliasesTo(entry.key);
  _currentPartition = { dataset, config, sf, query };
  // Enforce budget now that the new active partition counts; keep it resident.
  await enforceBudget(entry.key);
  return _currentPartition;
}

/**
 * Warm a partition into the hot set WITHOUT making it active. Safe to call
 * fire-and-forget (e.g. on matrix-cell mousedown). Swallows errors.
 */
export function prefetchPartition(dataset, config, sf, query) {
  // Return the promise for callers who want it; ignore rejections by default.
  const p = ensureResident(dataset, config, sf, query).catch((err) => {
    console.warn("prefetchPartition failed:", err);
    return null;
  });
  return p;
}

/**
 * Evict everything and reset partition state. Useful for a hard reset.
 */
export async function dropPartition() {
  if (!_conn) return;
  // Drop unqualified aliases.
  for (const t of BASE_TABLES) {
    try {
      await _conn.query(`DROP VIEW IF EXISTS ${t}`);
    } catch {}
  }
  // Evict every resident partition.
  for (const key of [..._resident.keys()]) {
    await evictPartition(key);
  }
  _currentPartition = null;
  _resultCache.clear();
}

/**
 * Run SQL against the active partition's (unqualified) views.
 * Returns { rows, schema }. Throws on SQL error for inline display.
 * Caching: (active partition, sql) hits return immediately.
 */
export async function query(sql) {
  await initDB();
  if (!_currentPartition) {
    throw new Error("No partition loaded. Select a partition first.");
  }
  const key = `${partKey(_currentPartition)}::${sql}`;
  if (_resultCache.has(key)) return _resultCache.get(key);

  const result = await _conn.query(sql);
  // DuckDB returns 64-bit integer columns (BIGINT) as JS BigInt through Arrow.
  // ECharts and most numeric JS code cannot consume BigInt ("Cannot convert a
  // BigInt value to a number"), so normalize BigInt -> Number at this boundary.
  // Values beyond Number.MAX_SAFE_INTEGER lose precision; that's acceptable for
  // ids/counts/timings here and astronomically unlikely, but we keep them as
  // BigInt in that rare case rather than silently corrupting them.
  const rows = result.toArray().map((r) => normalizeRow(r.toJSON()));
  const schema = result.schema.fields.map((f) => ({
    name: f.name,
    type: String(f.type),
  }));
  const out = { rows, schema };
  _resultCache.set(key, out);
  return out;
}

export function invalidateQueryCache() {
  _resultCache.clear();
}

// Convert a row object's BigInt values to Number. Leaves non-BigInt values
// untouched. Keeps a value as BigInt only if it exceeds safe-integer range
// (precision would be lost) — vanishingly rare for ids/counts/timings.
function normalizeValue(v) {
  if (typeof v === "bigint") {
    if (v <= 9007199254740991n && v >= -9007199254740991n) return Number(v);
    return v;
  }
  return v;
}

function normalizeRow(row) {
  for (const k in row) {
    const v = row[k];
    if (typeof v === "bigint") row[k] = normalizeValue(v);
  }
  return row;
}

// Introspection for debugging / future "release partition" UI.
export function residencyInfo() {
  return {
    budgetBytes: HOT_SET_BYTE_BUDGET,
    residentBytes: residentBytes(),
    partitions: [..._resident.values()].map((e) => ({
      key: e.key,
      bytes: e.bytes,
      lastUsed: e.lastUsed,
      active: _currentPartition && partKey(_currentPartition) === e.key,
    })),
  };
}

export const BASE_TABLE_NAMES = BASE_TABLES;
