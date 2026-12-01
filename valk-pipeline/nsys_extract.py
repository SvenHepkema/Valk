import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

import capture
import gpu_info
import nsys

NSYS_DIR_NAME = "profile_pqtdir"
REPETITION_PATTERN = r"^Repetition_(\d+)$"
EXECUTOR_REGION_PREFIX = "Executor::execute"


@dataclass(frozen=True)
class NSYSRepetition:
    repetition: int
    sampling_metrics: pl.DataFrame
    kernels: pl.DataFrame
    memcpys: pl.DataFrame
    memsets: pl.DataFrame
    overheads: pl.DataFrame
    syncs: pl.DataFrame
    operators: pl.DataFrame


def find_repetition_numbers(regions: pl.DataFrame) -> list[int]:
    matches = regions.filter(pl.col("region").str.contains(REPETITION_PATTERN))
    numbers = matches["region"].str.extract(REPETITION_PATTERN, 1).cast(pl.Int64)
    return sorted(numbers.to_list())


def parse_operators(regions: pl.DataFrame, time_span: nsys.TimeSpan) -> pl.DataFrame:
    return regions.filter(
        (pl.col("region").str.starts_with("OPERATOR"))
        & (pl.col("region").str.contains("GPU"))
        & (time_span.start < pl.col("start"))
        & (pl.col("end") < time_span.end)
    ).with_columns(
        pl.col("region").str.extract(r"^OPERATOR_(\d+)_", 1).cast(pl.Int64).alias("node_id"),
        pl.col("region").str.extract(r"^OPERATOR_\d+_(\d+)_", 1).cast(pl.Int64).alias("operator_id"),
        pl.col("region").str.extract(r"^OPERATOR_\d+_\d+_GPU_([A-Z0-9]+)_", 1).alias("engine"),
        pl.col("region").str.extract(r"^OPERATOR_\d+_\d+_GPU_[A-Z0-9]+_(.+)$", 1).alias("operator_type"),
        pl.col("start").alias("region_id"),
    )


def active_region_ids(
    operators: pl.DataFrame, kernels: pl.DataFrame, memcpys: pl.DataFrame, memsets: pl.DataFrame, overheads: pl.DataFrame
) -> pl.Series:
    keep_col = "region_id"
    return pl.concat(
        [
            nsys.join_range_dfs(memcpys, operators, [keep_col], none_allowed=True).filter(
                pl.col(keep_col).is_not_null()
            )[keep_col],
            nsys.join_range_dfs(memsets, operators, [keep_col], none_allowed=True).filter(
                pl.col(keep_col).is_not_null()
            )[keep_col],
            nsys.join_range_dfs(kernels, operators, [keep_col]).filter(pl.col(keep_col).is_not_null())[keep_col],
            nsys.join_range_dfs(overheads, operators, [keep_col], none_allowed=True).filter(
                pl.col(keep_col).is_not_null()
            )[keep_col],
        ]
    ).unique()


def parse_repetition(nsys_file: nsys.ParquetDir, regions: pl.DataFrame, repetition: int) -> NSYSRepetition | None:
    target_repetition = regions.filter(pl.col("region") == f"Repetition_{repetition}")
    if target_repetition.height != 1:
        logging.warning(
            f"Expected exactly one Repetition_{repetition} region, found {target_repetition.height}"
        )
        return None

    repetition_time_span = nsys.TimeSpan(target_repetition["start"][0], target_repetition["end"][0])
    kernels = nsys_file.query_kernels(time_span=repetition_time_span).with_row_index("kernel_index")
    kernels = kernels.with_columns(
        pl.lit(capture.kernel_sequence(kernels["kernel_name"].to_list())).alias("kernel_sequence")
    )

    repetition_regions = nsys_file.query_nvtx_regions(time_span=repetition_time_span)
    target_executor_region = repetition_regions.filter(pl.col("region").str.starts_with(EXECUTOR_REGION_PREFIX))
    if target_executor_region.height != 1:
        logging.warning(
            f"Expected exactly one {EXECUTOR_REGION_PREFIX} region in repetition {repetition}, "
            f"found {target_executor_region.height}"
        )
        return None

    executor_time_span = nsys.TimeSpan(target_executor_region["start"][0], target_executor_region["end"][0])

    sampling_metrics = nsys_file.query_gpu_metrics(
        [nsys.Metric.DRAM_READ, nsys.Metric.DRAM_WRITE, nsys.Metric.SM_ACTIVE, nsys.Metric.SM_ISSUE_THROUGHPUT],
        time_span=executor_time_span,
    ).with_columns((pl.col("read_dram_bw_pct") + pl.col("write_dram_bw_pct")).alias("total_dram_bw_pct"))

    memcpys = nsys_file.query_memory_copies(time_span=executor_time_span)
    memsets = nsys_file.query_memory_set(time_span=executor_time_span)
    overheads = nsys_file.query_overheads(time_span=executor_time_span)
    syncs = nsys_file.query_syncs(time_span=executor_time_span)
    operators = parse_operators(repetition_regions, executor_time_span)

    operators = operators.filter(
        pl.col("region_id").is_in(active_region_ids(operators, kernels, memcpys, memsets, overheads))
    ).sort(["start"])

    if operators.height == 0:
        logging.warning(f"No active GPU operators found in repetition {repetition}")
        return None

    gpu_operators_time_span = nsys.TimeSpan(start=operators["start"].first(), end=operators["end"].last())

    def with_operator_ids(df: pl.DataFrame, none_allowed: bool) -> pl.DataFrame:
        return nsys.join_range_dfs(df, operators, ["operator_type", "operator_id"], none_allowed=none_allowed)

    return NSYSRepetition(
        repetition=repetition,
        sampling_metrics=nsys.filter_df_on_timespan(sampling_metrics, gpu_operators_time_span),
        kernels=nsys.filter_df_on_timespan(with_operator_ids(kernels, none_allowed=False), gpu_operators_time_span),
        memcpys=nsys.filter_df_on_timespan(with_operator_ids(memcpys, none_allowed=True), gpu_operators_time_span),
        memsets=nsys.filter_df_on_timespan(with_operator_ids(memsets, none_allowed=True), gpu_operators_time_span),
        overheads=nsys.filter_df_on_timespan(with_operator_ids(overheads, none_allowed=True), gpu_operators_time_span),
        syncs=nsys.filter_df_on_timespan(with_operator_ids(syncs, none_allowed=True), gpu_operators_time_span),
        operators=nsys.filter_df_on_timespan(operators, gpu_operators_time_span),
    )


def stack_repetitions(repetitions: list[NSYSRepetition], field: str) -> pl.DataFrame:
    return pl.concat(
        [getattr(r, field).with_columns(pl.lit(r.repetition).alias("repetition")) for r in repetitions],
        how="diagonal_relaxed",
    )


def parse_nsys_dir(path: Path) -> dict[str, pl.DataFrame] | None:
    pqtdir = path / NSYS_DIR_NAME
    if not pqtdir.is_dir():
        return None

    nsys_file = nsys.ParquetDir(str(pqtdir))
    regions = nsys_file.query_nvtx_regions(time_span=None)
    repetition_numbers = find_repetition_numbers(regions)

    if not repetition_numbers:
        logging.warning(f"No repetition regions found in {pqtdir}")
        return None

    repetitions = [
        parsed
        for repetition in repetition_numbers
        if (parsed := parse_repetition(nsys_file, regions, repetition)) is not None
    ]

    if not repetitions:
        return None

    tables = {
        "sampling_metrics": stack_repetitions(repetitions, "sampling_metrics"),
        "kernels_nsys": stack_repetitions(repetitions, "kernels"),
        "memcpys": stack_repetitions(repetitions, "memcpys"),
        "memsets": stack_repetitions(repetitions, "memsets"),
        "overheads": stack_repetitions(repetitions, "overheads"),
        "syncs": stack_repetitions(repetitions, "syncs"),
        "nsys_operators": stack_repetitions(repetitions, "operators"),
    }

    system = gpu_info.process_gpu_and_system_env(nsys_file.query_gpu(), nsys_file.query_system_env())
    if system is not None:
        tables["system"] = system

    return tables
