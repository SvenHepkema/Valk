#!/usr/bin/env python3

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

import capture
import misc
import operators as ops
import tables

CATALOG_NAME = "catalog.parquet"
PARSED_DIR_NAME = "parsed"
PASSTHROUGH_TABLES = ("memcpys", "memsets", "overheads", "syncs", "sampling_metrics", "nsys_operators", "system")
NO_METADATA_TABLES = frozenset({"system"})
KERNEL_KEYS = ("run_signature", "kernel_index", "kernel_name")
ROOFLINE_SUFFIX = "_roofline"
SEQUENCE_COLUMN = "kernel_sequence"
KERNEL_TABLE_NAMES = {
    capture.Profiler.NSYS: "nsys_kernels",
    capture.Profiler.NCU: "ncu_kernels",
    capture.Profiler.NCU_ROOFLINE: "ncu_roofline_kernels",
}
NCU_PROFILERS = (capture.Profiler.NCU, capture.Profiler.NCU_ROOFLINE)
NSYS_TIMING_WARNING_LIMIT = 1.1


@dataclass(frozen=True)
class CatalogEntry:
    source_dir: str
    tag: str
    metadata: dict[str, Any]


def load_catalog(output_root: Path) -> list[CatalogEntry]:
    catalog = pl.read_parquet(output_root / CATALOG_NAME)
    entries = []

    for row in catalog.to_dicts():
        source_dir = row.pop("source_dir")
        tag = row.pop("tag")
        metadata = {k: v for k, v in row.items() if v is not None}
        entries.append(CatalogEntry(source_dir=source_dir, tag=tag, metadata=metadata))

    return entries


def group_by_identity(entries: list[CatalogEntry]) -> dict[frozenset, list[CatalogEntry]]:
    groups: dict[frozenset, list[CatalogEntry]] = defaultdict(list)
    for entry in entries:
        groups[capture.identity_key(entry.metadata)].append(entry)

    return groups


def strip_metadata(df: pl.DataFrame, metadata: dict[str, Any]) -> pl.DataFrame:
    drop_cols = [c for c in df.columns if c in metadata or c in ("source_dir", "tag")]
    return df.drop(drop_cols)


def tag(df: pl.DataFrame, **columns: Any) -> pl.DataFrame:
    return df.with_columns([pl.lit(v).alias(k) for k, v in columns.items()])


def parse_plan(queries: pl.DataFrame) -> ops.QueryPlan | None:
    if queries.height == 0:
        return None
    return ops.QueryPlan.from_json(json.loads(queries["plan_json"][0]))


def warn_on_plan_mismatch(plans: list[tuple[str, ops.QueryPlan]], context: str) -> None:
    reference_tag, reference = plans[0]

    for entry_tag, plan in plans[1:]:
        if plan != reference:
            logging.warning(f"Query plan mismatch for {context}: {entry_tag} differs from {reference_tag}")


def warn_on_timing_mismatch(default_queries: pl.DataFrame | None, nsys_queries: pl.DataFrame | None, context: str) -> None:
    if default_queries is None or default_queries.height == 0 or nsys_queries is None or nsys_queries.height == 0:
        return

    default_min_ns = default_queries["executor_time_ns"].min()
    nsys_min_ns = nsys_queries["executor_time_ns"].min()

    if default_min_ns > nsys_min_ns * NSYS_TIMING_WARNING_LIMIT:
        logging.warning(
            f"Timing mismatch for {context}: default executor time {default_min_ns / 1_000_000:.2f}ms "
            f"is {NSYS_TIMING_WARNING_LIMIT:.2f} greater than nsys executor time {nsys_min_ns / 1_000_000:.2f}ms"
        )


def suffix_roofline_columns(kernels: pl.DataFrame) -> pl.DataFrame:
    return kernels.rename({c: f"{c}{ROOFLINE_SUFFIX}" for c in kernels.columns if c not in KERNEL_KEYS})


def signature_frame(identity: frozenset[tuple[str, Any]], sequences: list[str]) -> pl.DataFrame:
    unique = sorted(set(sequences))
    return pl.DataFrame(
        {
            SEQUENCE_COLUMN: unique,
            "run_signature": [capture.run_signature(identity, s) for s in unique],
        },
        schema={SEQUENCE_COLUMN: pl.String, "run_signature": pl.UInt64},
    )


def executor_times(entry_tables: dict[str, pl.DataFrame], metadata: dict[str, Any]) -> pl.DataFrame | None:
    queries = entry_tables.get("queries")
    if queries is None:
        return None

    return strip_metadata(queries, metadata).select("repetition", "executor_time_ns")


def profiled_ncu_repetition(entry_tables: dict[str, pl.DataFrame], metadata: dict[str, Any]) -> pl.DataFrame | None:
    times = executor_times(entry_tables, metadata)
    if times is None:
        return None

    return (
        times.sort("repetition")
        .tail(1)
        .rename({"repetition": "ncu_repetition", "executor_time_ns": "ncu_executor_time_ns"})
    )


def nsys_kernels(
    entry: CatalogEntry, entry_tables: dict[str, pl.DataFrame], identity: frozenset[tuple[str, Any]], sample: int
) -> pl.DataFrame | None:
    kernels = entry_tables.get("kernels_nsys")
    if kernels is None:
        return None

    kernels = strip_metadata(kernels, entry.metadata)
    kernels = kernels.join(signature_frame(identity, kernels[SEQUENCE_COLUMN].to_list()), on=SEQUENCE_COLUMN).drop(
        SEQUENCE_COLUMN
    )

    times = executor_times(entry_tables, entry.metadata)
    if times is not None:
        kernels = kernels.join(times, on="repetition", how="left")

    return tag(kernels, sample=sample)


def ncu_kernels(
    entry: CatalogEntry,
    entry_tables: dict[str, pl.DataFrame],
    identity: frozenset[tuple[str, Any]],
    sample: int,
    profiler: capture.Profiler,
) -> pl.DataFrame | None:
    kernels = entry_tables.get("kernels_ncu")
    if kernels is None:
        return None

    kernels = strip_metadata(kernels, entry.metadata).sort("kernel_index")
    sequence = capture.kernel_sequence(kernels["kernel_name"].to_list())

    kernels = kernels.with_columns(
        pl.lit(capture.run_signature(identity, sequence), dtype=pl.UInt64).alias("run_signature"),
        pl.lit(sample).alias("ncu_sample"),
    )

    profiled = profiled_ncu_repetition(entry_tables, entry.metadata)
    if profiled is None:
        logging.warning(f"No queries table for {entry.tag}, the profiled repetition is unknown")
    else:
        kernels = kernels.join(profiled, how="cross")

    if profiler is capture.Profiler.NCU_ROOFLINE:
        return suffix_roofline_columns(kernels)

    return kernels


def combine_measurement_set(
    identity: frozenset[tuple[str, Any]], entries: list[CatalogEntry], parsed_root: Path
) -> dict[str, pl.DataFrame]:
    identity_metadata = dict(identity)

    queries_frames = []
    operators_frames = []
    kernel_frames: dict[str, list[pl.DataFrame]] = defaultdict(list)
    passthrough_frames: dict[str, list[pl.DataFrame]] = defaultdict(list)
    default_queries_by_sample: dict[int, list[pl.DataFrame]] = defaultdict(list)
    nsys_queries_by_sample: dict[int, pl.DataFrame] = {}
    plans: list[tuple[str, ops.QueryPlan]] = []

    for entry in entries:
        info = capture.parse_capture_info(entry.metadata)
        if info is None:
            continue

        entry_tables = tables.read_tables(parsed_root / entry.source_dir / entry.tag)
        sample = info.sample

        queries = entry_tables.get("queries")
        if queries is not None:
            queries_frames.append(
                tag(strip_metadata(queries, entry.metadata), sample=sample, profiler=info.profiler.value)
            )
            if info.profiler is capture.Profiler.NONE:
                default_queries_by_sample[sample].append(queries)
            if info.profiler is capture.Profiler.NSYS:
                nsys_queries_by_sample[sample] = queries
            plan = parse_plan(queries)
            if plan is not None:
                plans.append((entry.tag, plan))

        operators_table = entry_tables.get("operators")
        if operators_table is not None:
            operators_frames.append(
                tag(strip_metadata(operators_table, entry.metadata), sample=sample, profiler=info.profiler.value)
            )

        if info.profiler is capture.Profiler.NSYS:
            kernels = nsys_kernels(entry, entry_tables, identity, sample)
            if kernels is not None:
                kernel_frames[KERNEL_TABLE_NAMES[capture.Profiler.NSYS]].append(kernels)
            else:
                logging.warning(f"No nsys kernels for {entry.tag}")

            for name in PASSTHROUGH_TABLES:
                df = entry_tables.get(name)
                if df is not None:
                    passthrough_frames[name].append(tag(strip_metadata(df, entry.metadata), sample=sample))

        if info.profiler in NCU_PROFILERS:
            kernels = ncu_kernels(entry, entry_tables, identity, sample, info.profiler)
            if kernels is not None:
                kernel_frames[KERNEL_TABLE_NAMES[info.profiler]].append(kernels)
            else:
                logging.warning(f"No ncu kernels for {entry.tag}")

    if plans:
        warn_on_plan_mismatch(plans, str(identity_metadata))

    for sample, default_frames in default_queries_by_sample.items():
        warn_on_timing_mismatch(
            pl.concat(default_frames, how="diagonal_relaxed"),
            nsys_queries_by_sample.get(sample),
            f"{identity_metadata} sample={sample}",
        )

    def finalize(name: str, frames: list[pl.DataFrame]) -> pl.DataFrame:
        combined = pl.concat(frames, how="diagonal_relaxed")
        if name in NO_METADATA_TABLES:
            return combined.drop("sample")
        return combined.with_columns([pl.lit(v).alias(k) for k, v in identity_metadata.items()])

    result: dict[str, pl.DataFrame] = {}
    if queries_frames:
        result["queries"] = finalize("queries", queries_frames)
    if operators_frames:
        result["operators"] = finalize("operators", operators_frames)
    for name, frames in kernel_frames.items():
        result[name] = finalize(name, frames)
    for name, frames in passthrough_frames.items():
        result[name] = finalize(name, frames)

    return result


def log_link_summary(combined: dict[str, pl.DataFrame]) -> None:
    nsys = combined.get(KERNEL_TABLE_NAMES[capture.Profiler.NSYS])
    if nsys is None:
        logging.warning("No nsys kernels in the combined output, nothing for ncu kernels to link to")
        return

    nsys_signatures = nsys["run_signature"].unique()

    for profiler in NCU_PROFILERS:
        name = KERNEL_TABLE_NAMES[profiler]
        df = combined.get(name)
        if df is None:
            continue

        linked = df.filter(pl.col("run_signature").is_in(nsys_signatures.implode()))
        logging.info(
            f"{name}: {linked.height}/{df.height} rows and "
            f"{linked['run_signature'].n_unique()}/{df['run_signature'].n_unique()} distinct run signatures "
            f"link to an nsys run"
        )


def combine_directory(output_root: Path, combined_dir: Path) -> None:
    entries = load_catalog(output_root)
    groups = group_by_identity(entries)
    parsed_root = output_root / PARSED_DIR_NAME

    measurement_sets = [
        combine_measurement_set(identity, group_entries, parsed_root)
        for identity, group_entries in tqdm(groups.items())
    ]

    combined = tables.union_tables(measurement_sets)
    tables.write_tables(combined_dir, combined)
    log_link_summary(combined)

    logging.info(f"Combined {len(groups)} measurement sets into {combined_dir}")


def main(args: argparse.Namespace) -> None:
    output_root = Path(args.extracted_dir)
    assert misc.directory_exists(output_root)
    assert misc.directory_exists(args.output_dir)

    combine_directory(output_root, Path(args.output_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="combine")

    parser.add_argument(
        "extracted_dir",
        type=str,
        help="directory produced by extract.py (contains catalog.parquet and parsed/)",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="directory to write the combined parquet files to",
    )
    parser.add_argument(
        "-ll",
        "--logging-level",
        type=int,
        default=logging.INFO,
        choices=[logging.CRITICAL, logging.ERROR, logging.INFO, logging.DEBUG],
        help=f"logging level to use: {logging.CRITICAL}=CRITICAL, {logging.ERROR}=ERROR, {logging.INFO}=INFO, "
        + f"{logging.DEBUG}=DEBUG, higher number means less output",
    )

    args = parser.parse_args()
    logging.basicConfig(level=args.logging_level)
    logging.info(f"Started {os.path.basename(sys.argv[0])} with the following args: {args}")

    main(args)
