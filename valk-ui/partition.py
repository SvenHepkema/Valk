#!/usr/bin/env python3
"""
partition.py — postprocessed parquet -> website `data/` tree.

This is the website-only reshaping layer. It does NO metric math: every derived
column already exists in the postprocessed tree (see postprocess.py). Here we
only slice that data into the static layout the frontend consumes:

    data/
      manifest.json
      datasets/<version-id>/
        meta.json
        columns.json                 (copied from postprocessed/schema.json)
        summary.json                 (one row per gpu x sf x query)
        partitions/<gpu>/sf<sf>/q<q>/
          kernels.parquet  memcpys.parquet  memsets.parquet
          overheads.parquet  operators.parquet  sampling_metrics.parquet
          query-plan.json  meta.json

Per-partition responsibilities (the frontend contract):
  1. Every row gets a monotonic `id` in start-time order (timestamp order for
     sampling_metrics), stable per (partition, table).
  2. Time columns (start/end/timestamp) are zero-relative to the trace start.
  3. roofline peaks come from the per-GPU postprocessed roofline_peaks table.
  4. The cartesian universe of (gpu, sf, query) is filled: present cells get a
     partition; absent cells are recorded in summary.json with status `missing`.

Run:
    python partition.py \
        --source ./postprocessed \
        --out ./data \
        --version-id v2025-paper-submission \
        --version-name "Paper submission 2025" \
        --baseline-gpu l4 \
        [--description "..."] [--date 2025-09-15] [--default-version] \
        [--gpus l4,h100] [--sfs 1,10,30] [--queries 1,3,6]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
from dataclasses import dataclass

import polars as pl

from query_plan import build_query_plan

# --------------------------------------------------------------------------
# Contract constants
# --------------------------------------------------------------------------

BASE_TABLES = [
    "kernels",
    "memcpys",
    "memsets",
    "overheads",
    "operators",
    "sampling_metrics",
]

TIME_COLS = {
    "kernels": ["start", "end"],
    "memcpys": ["start", "end"],
    "memsets": ["start", "end"],
    "overheads": ["start", "end"],
    "operators": ["start", "end"],
    "sampling_metrics": ["timestamp"],
}

ID_ORDER_COL = {
    "kernels": "start",
    "memcpys": "start",
    "memsets": "start",
    "overheads": "start",
    "operators": "start",
    "sampling_metrics": "timestamp",
}

# Source (postprocessed) table feeding query-plan.json port stats. Renamed from
# the raw `operators` table by postprocess.py to avoid colliding with the
# website `operators` output.
OPERATOR_STATS_TABLE = "operator_stats"

# Raw operator regions (node cycle spans, absolute times) used to apportion
# query-plan timing. Carried through unchanged by postprocess.py.
NSYS_OPERATORS_TABLE = "nsys_operators"

# Status for cartesian cells with no source rows.
MISSING_STATUS = "missing"


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class PartCoord:
    gpu: str
    sf: int
    query: int


# --------------------------------------------------------------------------
# Source access
# --------------------------------------------------------------------------


def source_path(root: str, table: str) -> str:
    return os.path.join(root, f"{table}.parquet")


def scan_source(root: str, table: str) -> pl.LazyFrame:
    p = source_path(root, table)
    if not os.path.exists(p):
        raise FileNotFoundError(f"postprocessed table not found: {p}")
    return pl.scan_parquet(p)


def filter_coord(lf: pl.LazyFrame, c: PartCoord) -> pl.LazyFrame:
    return lf.filter(
        (pl.col("query") == c.query) & (pl.col("sf") == c.sf) & (pl.col("gpu") == c.gpu)
    )


# --------------------------------------------------------------------------
# Universe discovery
# --------------------------------------------------------------------------


def _coord_table(root: str) -> str:
    return (
        "sampling_metrics"
        if os.path.exists(source_path(root, "sampling_metrics"))
        else "kernels"
    )


def discover_axes(root: str):
    distinct = scan_source(root, _coord_table(root)).select("gpu", "sf", "query").unique().collect()
    gpus = sorted(distinct["gpu"].unique().to_list())
    sfs = sorted(int(x) for x in distinct["sf"].unique().to_list())
    queries = sorted(int(x) for x in distinct["query"].unique().to_list())
    return gpus, sfs, queries


def present_coords(root: str) -> set[tuple[str, int, int]]:
    distinct = scan_source(root, _coord_table(root)).select("gpu", "sf", "query").unique().collect()
    return {(r["gpu"], int(r["sf"]), int(r["query"])) for r in distinct.iter_rows(named=True)}


def load_roofline_peaks(root: str) -> dict[str, dict]:
    """Per-GPU roofline ceilings, shaped for meta.json. Non-finite values -> None."""
    p = source_path(root, "roofline_peaks")
    if not os.path.exists(p):
        return {}

    def clean(v):
        return v if (v is not None and math.isfinite(v)) else None

    peaks: dict[str, dict] = {}
    for r in pl.read_parquet(p).iter_rows(named=True):
        peaks[r["gpu"]] = {
            "peak_ops_per_second": clean(r["peak_ops_per_second"]),
            "bandwidths": {
                "DRAM": clean(r["peak_dram_bw"]),
                "L2": clean(r["peak_l2_bw"]),
                "L1": clean(r["peak_l1_bw"]),
            },
        }
    return peaks


# --------------------------------------------------------------------------
# id + time normalization
# --------------------------------------------------------------------------


def zero_relative(df: pl.DataFrame, table: str, t0) -> pl.DataFrame:
    if df.is_empty():
        return df
    cols = [c for c in TIME_COLS.get(table, []) if c in df.columns]
    return df.with_columns([(pl.col(c) - t0) for c in cols]) if cols else df


def add_id(df: pl.DataFrame, table: str) -> pl.DataFrame:
    """Monotonic `id` (0..n-1) in ID_ORDER_COL order, as the first column."""
    if df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Int64).alias("id"))
    order_col = ID_ORDER_COL.get(table, "start")
    if order_col in df.columns:
        df = df.sort(order_col, maintain_order=True)
    df = df.with_row_index(name="id").with_columns(pl.col("id").cast(pl.Int64))
    return df.select(["id", *[c for c in df.columns if c != "id"]])


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


# --------------------------------------------------------------------------
# Partition processing
# --------------------------------------------------------------------------


def _write_query_plan(
    root: str,
    c: PartCoord,
    queries: pl.DataFrame,
    nsys_ops: pl.DataFrame,
    exec_time_ns,
    total_cycles: int,
    part_dir: str,
) -> None:
    """Build partitions/.../query-plan.json from the queries-row plan, the
    operator port stats, and the nsys_operators cycle regions (absolute times,
    as the plan builder expects). Best-effort: a bad/missing plan is logged and
    skipped, leaving the rest of the partition intact."""
    try:
        plan_raw = queries["plan"].first()
        if plan_raw is None or exec_time_ns is None:
            return
        plan_dict = json.loads(plan_raw)
        op_stats = filter_coord(scan_source(root, OPERATOR_STATS_TABLE), c).collect().to_dicts()
        nsys_regions = nsys_ops.select("node_id", "start", "end").to_dicts()
        plan_json = build_query_plan(plan_dict, op_stats, nsys_regions, total_cycles)
        _write_json(os.path.join(part_dir, "query-plan.json"), plan_json)
    except Exception as e:  # noqa: BLE001 — a bad plan shouldn't fail the partition
        print(
            f"  [warn]    {c.gpu}/sf{c.sf}/q{c.query}: query-plan.json skipped: {e}",
            file=sys.stderr,
        )


def process_partition(
    root: str,
    out_root: str,
    version_id: str,
    c: PartCoord,
    peaks_by_gpu: dict[str, dict],
    schema: dict[str, dict],
) -> dict:
    """Build and write one partition. Returns its summary entry. Assumes present."""
    sampling = filter_coord(scan_source(root, "sampling_metrics"), c).collect()
    t0 = sampling["timestamp"].min()
    t1 = sampling["timestamp"].max()

    queries = filter_coord(scan_source(root, "queries"), c).collect()
    assert queries.height == 1

    kernels = filter_coord(scan_source(root, "kernels"), c).collect()
    memcpys = filter_coord(scan_source(root, "memcpys"), c).collect()
    memsets = filter_coord(scan_source(root, "memsets"), c).collect()
    overheads = filter_coord(scan_source(root, "overheads"), c).collect()
    operators = filter_coord(scan_source(root, "operators"), c).collect()

    # Raw operator regions (absolute times) for query-plan timing — kept
    # distinct from the zeroed `operators` output table above.
    nsys_ops = filter_coord(scan_source(root, NSYS_OPERATORS_TABLE), c).collect()

    frames = {
        "kernels": kernels,
        "memcpys": memcpys,
        "memsets": memsets,
        "overheads": overheads,
        "operators": operators,
        "sampling_metrics": sampling,
    }

    for f in (kernels, memcpys, memsets, overheads, operators):
        col_min = f["start"].min() if "start" in f.columns else None
        if col_min is not None:
            t0 = min(t0, col_min)
        col_max = f["end"].max() if "end" in f.columns else None
        if col_max is not None:
            t1 = max(t1, col_max)

    total_cycles = t1 - t0

    for tbl in BASE_TABLES:
        df = frames[tbl]
        # Restrict to the documented schema columns — this drops the coordinate
        # columns from the transformed tables (kernels, operators) while leaving
        # the carried-through tables unchanged (their schema lists every column).
        wanted = [col for col in schema.get(tbl, {}) if col in df.columns]
        if wanted:
            df = df.select(wanted)
        df = zero_relative(df, tbl, t0)
        frames[tbl] = add_id(df, tbl)

    status = "valid"
    exec_time_ns = queries["default_executor_time_ns"].first()
    query_time_ms = exec_time_ns / (1000 * 1000)

    part_dir = os.path.join(
        out_root, "datasets", version_id, "partitions", c.gpu, f"sf{c.sf}", f"q{c.query}"
    )
    os.makedirs(part_dir, exist_ok=True)
    for tbl in BASE_TABLES:
        frames[tbl].write_parquet(os.path.join(part_dir, f"{tbl}.parquet"))

    _write_query_plan(
        root, c, queries, nsys_ops, exec_time_ns, int(total_cycles), part_dir
    )

    meta = {
        "total_runtime": query_time_ms * 1000,  # microseconds
        "roofline_peaks": peaks_by_gpu.get(
            c.gpu, {"peak_ops_per_second": None, "bandwidths": {"DRAM": None, "L2": None, "L1": None}}
        ),
        "query_time": query_time_ms,  # milliseconds
        "status": status,
    }
    _write_json(os.path.join(part_dir, "meta.json"), meta)

    return {
        "config": c.gpu,
        "sf": c.sf,
        "query": c.query,
        "query_time": query_time_ms,
        "status": status,
    }


# --------------------------------------------------------------------------
# columns.json (from postprocessed schema.json)
# --------------------------------------------------------------------------


def load_schema(root: str) -> dict:
    """The schema authored by postprocess.py is the single source of truth for
    column documentation and for which columns each table keeps."""
    p = os.path.join(root, "schema.json")
    if not os.path.exists(p):
        print(f"WARNING: no schema.json at {p}; columns are undocumented.", file=sys.stderr)
        return {}
    with open(p) as f:
        return json.load(f)


# --------------------------------------------------------------------------
# manifest.json
# --------------------------------------------------------------------------


def update_manifest(out_root: str, version_meta: dict, make_default: bool) -> None:
    manifest_path = os.path.join(out_root, "manifest.json")
    manifest = {"datasets": [], "default_version": None}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
        except json.JSONDecodeError:
            print("WARNING: existing manifest.json is invalid; recreating.", file=sys.stderr)
            manifest = {"datasets": [], "default_version": None}

    entry = {
        "id": version_meta["id"],
        "name": version_meta["name"],
        "date": version_meta["date"],
        "description": version_meta["description"],
        "configs": version_meta["gpus"],
        "scale_factors": version_meta["scale_factors"],
        "queries": version_meta["queries"],
    }
    datasets = [v for v in manifest.get("datasets", []) if v.get("id") != entry["id"]]
    datasets.append(entry)
    datasets.sort(key=lambda v: (v.get("date") or "", v.get("id") or ""))
    manifest["datasets"] = datasets

    if make_default or not manifest.get("default_version"):
        manifest["default_version"] = entry["id"]

    _write_json(manifest_path, manifest)
    print(f"  manifest.json updated (default_version={manifest['default_version']}).")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Valk partitioning: postprocessed -> site data/.")
    ap.add_argument("--source", required=True, help="Postprocessed data root (from postprocess.py).")
    ap.add_argument("--out", default="./data", help="Output data root (default ./data).")
    ap.add_argument("--version-id", required=True, help="Version id, e.g. v2025-paper-submission.")
    ap.add_argument("--version-name", required=True, help='Human name, e.g. "Paper submission 2025".')
    ap.add_argument("--baseline-gpu", required=True, help="Baseline GPU id for speedup mode, e.g. l4.")
    ap.add_argument("--description", default="", help="Version description.")
    ap.add_argument("--date", default=None, help="Version date YYYY-MM-DD (default: today).")
    ap.add_argument(
        "--default-version",
        action="store_true",
        help="Mark this version as manifest.default_version.",
    )
    ap.add_argument("--gpus", default=None, help="Comma-separated gpu ids to override discovery.")
    ap.add_argument("--sfs", default=None, help="Comma-separated scale factors to override discovery.")
    ap.add_argument("--queries", default=None, help="Comma-separated query numbers to override discovery.")
    args = ap.parse_args(argv)

    root = args.source
    out_root = args.out
    version_id = args.version_id

    if not os.path.isdir(root):
        print(f"ERROR: --source is not a directory: {root}", file=sys.stderr)
        return 2

    disc_gpus, disc_sfs, disc_queries = discover_axes(root)
    gpus = [g.strip() for g in (args.gpus.split(",") if args.gpus else disc_gpus)]
    sfs = [int(x) for x in args.sfs.split(",")] if args.sfs else disc_sfs
    queries = [int(x) for x in args.queries.split(",")] if args.queries else disc_queries

    if args.baseline_gpu not in gpus:
        print(
            f"WARNING: baseline gpu '{args.baseline_gpu}' is not in the gpu axis {gpus}.",
            file=sys.stderr,
        )

    present = present_coords(root)
    peaks_by_gpu = load_roofline_peaks(root)
    schema = load_schema(root)

    print(f"Version : {version_id} ({args.version_name})")
    print(f"GPUs    : {gpus}")
    print(f"SFs     : {sfs}")
    print(f"Queries : {queries}")
    print(f"Present partitions: {len(present)} of {len(gpus)*len(sfs)*len(queries)} cartesian cells")

    summary: list[dict] = []
    n_done = 0
    for gpu in gpus:
        for sf in sfs:
            for q in queries:
                coord = PartCoord(gpu=gpu, sf=sf, query=q)
                if (gpu, sf, q) not in present:
                    summary.append(
                        {"config": gpu, "sf": sf, "query": q, "query_time": None, "status": MISSING_STATUS}
                    )
                    continue
                try:
                    entry = process_partition(root, out_root, version_id, coord, peaks_by_gpu, schema)
                    summary.append(entry)
                    n_done += 1
                    print(
                        f"  [ok]      {gpu}/sf{sf}/q{q}  "
                        f"status={entry['status']} query_time={entry['query_time']:.1f}ms"
                    )
                except Exception as e:  # noqa: BLE001 — one bad partition shouldn't kill the run
                    summary.append(
                        {"config": gpu, "sf": sf, "query": q, "query_time": None, "status": "crashed"}
                    )
                    print(f"  [FAILED]  {gpu}/sf{sf}/q{q}: {e}", file=sys.stderr)

    if n_done == 0:
        print("ERROR: no present partitions were processed; nothing written.", file=sys.stderr)
        return 1

    version_dir = os.path.join(out_root, "datasets", version_id)

    _write_json(os.path.join(version_dir, "summary.json"), summary)

    date = args.date or _dt.date.today().isoformat()
    version_meta = {
        "id": version_id,
        "name": args.version_name,
        "date": date,
        "description": args.description,
        "baseline_gpu": args.baseline_gpu,
        "gpus": gpus,
        "scale_factors": sfs,
        "queries": queries,
    }
    _write_json(os.path.join(version_dir, "meta.json"), version_meta)

    # columns.json comes straight from the postprocessed schema (single source
    # of truth); descriptions are edited in postprocess.py, not here.
    columns = {tbl: schema[tbl] for tbl in BASE_TABLES if tbl in schema}
    _write_json(os.path.join(version_dir, "columns.json"), columns)
    print(f"  wrote columns.json ({sum(len(v) for v in columns.values())} columns)")

    update_manifest(out_root, version_meta, make_default=args.default_version)

    print(f"\nDone. {n_done} partitions written under {version_dir}/partitions/")
    print(
        f"Matrix: {len(summary)} cells in summary.json "
        f"({sum(1 for s in summary if s['status']=='valid')} valid)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
