#!/usr/bin/env python3

import argparse
import json
import logging
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

import benchmarks
import capture
import misc
import ncu
import nsys_extract
import operators as ops
import tables

NCU_POOL_MAX_TASKS_PER_CHILD = 10
BENCHMARK_LOG_NAME = "benchmark-log.json"
INSTRUMENTATION_LOG_NAME = "instrumentation.log"
NCU_PROFILE_NAME = "profile.ncu-rep"
NCU_ROOFLINE_PROFILE_NAME = "roofline-profile.ncu-rep"


def parse_benchmark_log(path: Path) -> dict | None:
    if not path.is_file():
        logging.warning(f"No benchmark log at {path}")
        return None

    benchmark_log = json.loads(path.read_text(encoding="utf-8"))

    return benchmark_log


def parse_instrumentation_log(path: Path) -> dict[str, pl.DataFrame] | None:
    if not path.is_file():
        logging.warning(f"No instrumentation log at {path}")
        return None

    try:
        queries = ops.get_queries_from_file(str(path))
    except Exception as e:
        logging.warning(f"Failed to parse instrumentation log {path}: {e}")
        return None

    if not queries:
        logging.warning(f"No queries found in {path}")
        return None

    queries_df = pl.DataFrame(
        [
            {
                "repetition": q.repetition,
                "executor_time_ns": q.executor_time_ns,
                "barrier_time_ns": q.barrier_time_ns,
                "plan_json": json.dumps(q.plan.original_json),
            }
            for q in queries
        ]
    )

    operators_df = pl.concat(
        [q.operators_to_df().with_columns(pl.lit(q.repetition).alias("repetition")) for q in queries],
        how="diagonal_relaxed",
    )

    return {"queries": queries_df, "operators": operators_df}


def submit_ncu_parse(ncu_pool: ProcessPoolExecutor, path: Path) -> pl.DataFrame | None:
    if not path.is_file():
        logging.warning(f"No ncu report at {path}")
        return None

    try:
        return ncu_pool.submit(ncu.parse_report, str(path)).result()
    except Exception as e:
        logging.warning(f"Failed to parse ncu report {path}: {e}")
        return None


def attach_metadata(df: pl.DataFrame, bdir: benchmarks.BenchmarkDir) -> pl.DataFrame:
    literals = [pl.lit(bdir.source_dir).alias("source_dir"), pl.lit(bdir.tag).alias("tag")]
    literals += [pl.lit(v).alias(k) for k, v in bdir.metadata.items()]
    return df.with_columns(literals)


def extract_one(bdir: benchmarks.BenchmarkDir, ncu_pool: ProcessPoolExecutor, output_root: Path) -> bool:
    tables_out: dict[str, pl.DataFrame] = {}

    benchmark_log = parse_benchmark_log(bdir.path / BENCHMARK_LOG_NAME)
    if benchmark_log is None:
        logging.warning(f"Skipping {bdir.path}: benchmark log not found.")
        return False

    if benchmark_log["log"][-1]["status"] != "SUCCESS":
        logging.warning(f"Skipping {bdir.path}: benchmark did not finish with SUCCESS.")
        return False

    instrumentation = parse_instrumentation_log(bdir.path / INSTRUMENTATION_LOG_NAME)
    if instrumentation is not None:
        tables_out.update(instrumentation)

    capture_info = capture.parse_capture_info(bdir.metadata)
    if capture_info is None:
        logging.warning(f"Skipping {bdir.path}: unrecognized profiler metadata")
        return False

    if capture_info.profiler is capture.Profiler.NSYS:
        nsys_tables = nsys_extract.parse_nsys_dir(bdir.path)
        if nsys_tables is not None:
            tables_out.update(nsys_tables)
        else:
            logging.warning(f"Expected nsys data in {bdir.path} but found none")

    if capture_info.profiler in (capture.Profiler.NCU, capture.Profiler.NCU_ROOFLINE):
        ncu_file_name = (
            NCU_ROOFLINE_PROFILE_NAME if capture_info.profiler is capture.Profiler.NCU_ROOFLINE else NCU_PROFILE_NAME
        )
        kernels_ncu = submit_ncu_parse(ncu_pool, bdir.path / ncu_file_name)
        if kernels_ncu is not None:
            tables_out["kernels_ncu"] = kernels_ncu
        else:
            logging.warning(f"Expected ncu data in {bdir.path} but found none")

    if not tables_out:
        logging.warning(f"Nothing extractable from {bdir.path}")
        return False

    tagged_tables = {name: attach_metadata(df, bdir) for name, df in tables_out.items()}
    tables.write_tables(output_root / "parsed" / bdir.source_dir / bdir.tag, tagged_tables)
    return True


def build_catalog(bdirs: list[benchmarks.BenchmarkDir]) -> pl.DataFrame:
    rows = [{"source_dir": b.source_dir, "tag": b.tag, **b.metadata} for b in bdirs]
    return pl.DataFrame(rows, infer_schema_length=None)


def extract_directories(input_dirs: list[Path], output_root: Path) -> None:
    bdirs: list[benchmarks.BenchmarkDir] = []
    for input_dir in input_dirs:
        bdirs += benchmarks.discover_benchmark_dirs(input_dir)

    ncu_pool = ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=NCU_POOL_MAX_TASKS_PER_CHILD,
    )

    extracted = 0
    for bdir in tqdm(bdirs):
        if extract_one(bdir, ncu_pool, output_root):
            extracted += 1

    ncu_pool.shutdown()

    logging.info(f"Extracted {extracted}/{len(bdirs)} benchmark directories")

    catalog = build_catalog(bdirs)
    catalog.write_parquet(output_root / "catalog.parquet", compression="lz4")


def main(args: argparse.Namespace) -> None:
    input_dirs = [Path(p) for p in args.input_dir.split(",")]
    for p in input_dirs:
        assert misc.directory_exists(p)
    assert misc.directory_exists(args.output_dir)

    extract_directories(input_dirs, Path(args.output_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="extract")

    parser.add_argument(
        "input_dir",
        type=str,
        help="comma-separated list of directories to read raw benchmark results from",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="directory to write parsed parquet files and catalog.parquet to",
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
