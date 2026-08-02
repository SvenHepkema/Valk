import math
import os
from dataclasses import dataclass

import polars as pl

# Warp schedulers per SM; both Ada (L4) and Hopper (GH200) issue up to one
# instruction per scheduler per cycle, so this is the instructions-per-cycle
# ceiling of an SM.
WARP_SCHEDULERS_PER_SM = 4

# Bytes per DRAM sector, to convert a sectors/s bandwidth into bytes/s.
DRAM_SECTOR_BYTES = 32

def get_gpu_rooflines(data_dir: str) -> pl.LazyFrame:
    peaks = pl.scan_parquet(os.path.join(data_dir, "roofline_peaks.parquet"))

    return (
        peaks.with_columns(
            (pl.col("peak_ops_per_second") / pl.col("peak_dram_bw")).alias(
                "intensity_ridge"
            )
        )
        .select(
            [
                "gpu",
                "peak_ops_per_second",
                "peak_dram_bw",
                "intensity_ridge",
            ]
        )
    )

@dataclass(frozen=True)
class GPURoofline:
    ops: float  # instructions / s
    bw: float   # sectors / s

    @property
    def ridge(self) -> float:  # instructions / sector
        return self.ops / self.bw

    @property
    def ops_gips(self) -> float:  # instructions / s -> G inst. / s
        return self.ops / 1e9

    @property
    def bw_gb_s(self) -> float:  # sectors / s -> GB / s
        return self.bw * DRAM_SECTOR_BYTES / 1e9


def load_rooflines(data_dir: str) -> dict[str, GPURoofline]:
    df = get_gpu_rooflines(data_dir).collect()
    return {
        row["gpu"]: GPURoofline(ops=float(row["peak_ops_per_second"]), bw=float(row["peak_dram_bw"]))
        for row in df.iter_rows(named=True)
    }

def get_system(data_dir: str) -> pl.LazyFrame:
    return pl.scan_parquet(os.path.join(data_dir, "system.parquet"))


def get_sm_clock(data_dir: str, gpus: list[str] | None = None) -> pl.LazyFrame:
    sm_counts = get_system(data_dir).select(
        pl.col("id").alias("gpu"), pl.col("sm_count")
    )
    lf = (
        get_gpu_rooflines(data_dir)
        .join(sm_counts, on="gpu", how="inner")
        .select(
            "gpu",
            (
                pl.col("peak_ops_per_second")
                / (WARP_SCHEDULERS_PER_SM * pl.col("sm_count"))
            ).alias("clock_mean_hz"),
        )
    )
    if gpus is not None:
        lf = lf.filter(pl.col("gpu").is_in(gpus))
    return lf


def get_kernels(data_dir: str) -> pl.LazyFrame:
    roofline_peaks = get_gpu_rooflines(data_dir)
    kernels_df = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .join(roofline_peaks, on=["gpu"], how="inner")
        .with_columns(
            [
                pl.when(pl.col("rf_intensity_dram") >= pl.col("intensity_ridge"))
                .then(pl.lit("compute"))
                .otherwise(pl.lit("memory"))
                .alias("rf_bound_type"),
            ]
        )
        .select(
            [
                "gpu",
                "sf",
                "query",
                "nsys_time_s",
                "ncu_rf_time_s",
                "ipc",
                "rf_performance",
                "rf_intensity_dram",
                "rf_bandwidth_dram",
                "rf_bound_type",
                "dram_bw_pct",
                "l2_bw_pct",
                "l1_bw_pct",
                "l2_bytes",
                "l1_bytes",
                "peak_ops_per_second",
                "peak_dram_bw",
                "launch_waves_per_multiprocessor",
                "operator_type",
            ]
        )
    )

    return kernels_df


STALL_PCT_SUFFIX = "_stall_pct"


def get_kernel_saturation(data_dir: str) -> pl.LazyFrame:
    lf = pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
    stall_cols = [
        c for c in lf.collect_schema().names() if c.endswith(STALL_PCT_SUFFIX)
    ]
    return (
        lf.join(get_gpu_rooflines(data_dir), on=["gpu"], how="inner")
        .with_columns(
            pl.when(pl.col("rf_intensity_dram") >= pl.col("intensity_ridge"))
            .then(pl.lit("compute"))
            .otherwise(pl.lit("memory"))
            .alias("rf_bound_type")
        )
        .select(
            [
                "gpu",
                "sf",
                "query",
                "nsys_time_s",
                "ncu_rf_time_s",
                "ipc",
                "rf_bound_type",
                "dram_bw_pct",
                "l2_bw_pct",
                "l1_bw_pct",
                "l2_sector_hit_pct",
                "l1_sector_hit_pct",
                "achieved_occupancy_pct",
                "theoretical_occupancy_pct",
                "dram_bytes",
                "l2_bytes",
                "l1_bytes",
                *stall_cols,
            ]
        )
    )


MATCHED_KERNEL_COLS = [
    "ncu_rf_time_s",
]


def get_matched_kernels(
    data_dir: str, base_gpu: str, target_gpu: str
) -> pl.LazyFrame:
    kernels = pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
    group_keys = ["sf", "query"]
    join_keys = group_keys + ["short_name", "long_name", "occurrence"]

    def side(gpu: str, suffix: str) -> pl.LazyFrame:
        indexed = (
            kernels.filter(pl.col("gpu") == gpu)
            .sort(group_keys + ["start"])
            .with_columns(
                pl.int_range(pl.len())
                .over(group_keys + ["long_name"])
                .alias("occurrence")
            )
        )
        rename = {c: f"{c}{suffix}" for c in MATCHED_KERNEL_COLS}
        return indexed.select(join_keys + MATCHED_KERNEL_COLS).rename(rename)

    return side(base_gpu, "_base").join(
        side(target_gpu, "_target"), on=join_keys, how="inner"
    )


def get_matched_speedup_by_class(
    data_dir: str, base_gpu: str, target_gpu: str, sf: int
) -> pl.LazyFrame:
    weight = pl.col("ncu_rf_time_s_target")
    ratio = pl.col("ncu_rf_time_s_base") / pl.col("ncu_rf_time_s_target")
    return (
        get_matched_kernels(data_dir, base_gpu, target_gpu)
        .filter(pl.col("sf") == sf)
        .group_by("short_name")
        .agg(
            weight.sum().alias("speedup_weight_sum"),
            (weight * ratio).sum().alias("speedup_value_sum"),
        )
    )


# Ratio-valued per-kernel metrics for the kernel breakdown. They are aggregated
# across a kernel class (same short_name) as a time-weighted mean so that
# long-running invocations dominate the reported value.
KERNEL_BREAKDOWN_METRICS = [
    "ipc",
    "rf_bandwidth_dram",  # DRAM throughput (sectors / s)
    "rf_intensity_dram",
    "total_memory_amplification",
]


NCU_WEIGHTED_METRICS: list[tuple[str, str, bool]] = [
    ("ipc", "ipc", False),
    # rf_bandwidth_dram as % of peak DRAM bandwidth (derived pre-aggregation
    # in get_kernel_breakdown)
    ("dram_pct_rf", "dram_pct_rf", False),
]


# Single-letter tags (in display order) for the operator types a kernel class
# appears in, listed in the breakdown's ``Op`` column.
OPERATOR_LETTERS: list[tuple[str, str]] = [
    ("HASH_JOIN", "J"),
    ("GROUP_BY", "G"),
    ("FILTER", "F"),
    ("PROJECT", "P"),
    ("ORDER_BY", "O"),
]

_NCU_ACC_SUFFIXES = ("weight_sum", "value_sum", "square_sum")


def ncu_accumulator_cols() -> list[str]:
    return [f"{p}_{s}" for p, _, _ in NCU_WEIGHTED_METRICS for s in _NCU_ACC_SUFFIXES]


def combine_ncu_weighted(
    weight_sum: float | None,
    value_sum: float | None,
    square_sum: float | None,
    geometric: bool,
) -> tuple[float | None, float | None]:
    if not weight_sum or weight_sum <= 0:
        return None, None
    mean = value_sum / weight_sum
    variance = square_sum / weight_sum - mean * mean
    std = math.sqrt(variance) if variance > 0 else 0.0
    if geometric:
        return math.exp(mean), math.exp(std)
    return mean, std


def _add_time_shares(
    lf: pl.LazyFrame, group_col: str, time_col: str
) -> pl.LazyFrame:
    return (
        lf.with_columns([
            (pl.col(f"sum_{time_col}") / pl.col(f"sum_{time_col}").sum().over(group_col) * 100).alias(
                "sum_pct"
            ),
            (pl.col(f"mean_{time_col}") / pl.col(f"sum_{time_col}").sum().over(group_col) * 100).alias(
                "mean_pct"
            ),
            (pl.col(f"median_{time_col}") / pl.col(f"sum_{time_col}").sum().over(group_col) * 100).alias(
                "median_pct"
            ),
        ])
        .sort([group_col, f"sum_{time_col}"], descending=[False, True])
        .with_columns(pl.col("sum_pct").cum_sum().over(group_col).alias("cum_pct"))
    )


def get_kernel_breakdown(
    data_dir: str, gpus: list[str], sf: int
) -> pl.LazyFrame:
    w = pl.col("ncu_rf_time_ns")
    weighted = [
        ((pl.col(m) * w).sum() / w.sum()).alias(m)
        for m in KERNEL_BREAKDOWN_METRICS
    ]

    ncu_weight = pl.col("ncu_rf_time_ns")
    ncu_metrics = NCU_WEIGHTED_METRICS

    def weighted_moment_accumulators(
        prefix: str, value_col: str, geometric: bool
    ) -> list[pl.Expr]:
        is_finite = (
            pl.col(value_col).is_not_null()
            & pl.col(value_col).is_finite()
            & ncu_weight.is_not_null()
        )
        is_usable = is_finite & (pl.col(value_col) > 0) if geometric else is_finite
        # a geometric mean is an arithmetic mean of the logs, exponentiated back
        base_value = pl.col(value_col).log() if geometric else pl.col(value_col)
        weight = pl.when(is_usable).then(ncu_weight).otherwise(0.0)
        value = pl.when(is_usable).then(base_value).otherwise(0.0)
        return [
            weight.sum().alias(f"{prefix}_weight_sum"),
            (weight * value).sum().alias(f"{prefix}_value_sum"),
            (weight * value * value).sum().alias(f"{prefix}_square_sum"),
        ]

    def weighted_mean_std(prefix: str, geometric: bool) -> list[pl.Expr]:
        weight_sum = pl.col(f"{prefix}_weight_sum")
        mean = pl.col(f"{prefix}_value_sum") / weight_sum
        variance = pl.col(f"{prefix}_square_sum") / weight_sum - mean**2
        std = pl.when(variance > 0).then(variance.sqrt()).otherwise(0.0)
        centre, spread = (mean.exp(), std.exp()) if geometric else (mean, std)
        has_data = weight_sum > 0
        return [
            pl.when(has_data).then(centre).alias(f"{prefix}_avg"),
            pl.when(has_data).then(spread).alias(f"{prefix}_std"),
        ]

    ncu_accumulators = [
        expr
        for prefix, value_col, geometric in ncu_metrics
        for expr in weighted_moment_accumulators(prefix, value_col, geometric)
    ]

    rooflines = get_gpu_rooflines(data_dir).select(
        ["gpu", "intensity_ridge", "peak_dram_bw"]
    )
    is_memory_bound = pl.col("rf_intensity_dram") < pl.col("intensity_ridge")
    mem_bound_time = pl.when(is_memory_bound).then(w).otherwise(0.0)

    agg = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .filter((pl.col("gpu").is_in(gpus)) & (pl.col("sf") == sf))
        .join(rooflines, on="gpu", how="inner")
        .with_columns(
            (pl.col("rf_bandwidth_dram") / pl.col("peak_dram_bw") * 100).alias(
                "dram_pct_rf"
            )
        )
        .group_by(["gpu", "short_name"])
        .agg(
            pl.sum("ncu_rf_time_ns").alias("sum_time_s"),
            pl.mean("ncu_rf_time_ns").alias("mean_time_s"),
            pl.median("ncu_rf_time_ns").alias("median_time_s"),
            mem_bound_time.sum().alias("mem_bound_time_sum"),
            *weighted,
            *ncu_accumulators,
            *[
                (pl.col("operator_type") == op).any().alias(f"has_op_{letter}")
                for op, letter in OPERATOR_LETTERS
            ],
            pl.col("long_name").n_unique().alias("n_long_name"),
            pl.count("ncu_rf_time_ns").alias("count"),
        )
    )

    reductions = [
        expr
        for prefix, _, geometric in ncu_metrics
        for expr in weighted_mean_std(prefix, geometric)
    ]
    # Concatenate the per-operator presence flags into an ordered letter string
    # (e.g. "JGF"); absent operators contribute nothing.
    operators = pl.concat_str(
        [
            pl.when(pl.col(f"has_op_{letter}"))
            .then(pl.lit(letter))
            .otherwise(pl.lit(""))
            for _, letter in OPERATOR_LETTERS
        ]
    ).alias("operators")
    agg = agg.with_columns(*reductions).with_columns(
        (pl.col("mem_bound_time_sum") / pl.col("sum_time_s") * 100).alias(
            "mem_bound_pct"
        ),
        operators,
    )

    return _add_time_shares(agg, group_col="gpu", time_col="time_s")


INSTRUCTION_MIX_BUCKETS: list[tuple[str, list[str]]] = [
    ("Memory", ["memory"]),
    ("Control", ["control"]),
    ("Bitwise Operations", ["bit"]),
    ("Conversion", ["conversion"]),
    ("Uniform", ["uniform"]),
    ("Inter-thread Comm.", ["inter_thread_communication"]),
    ("Float Arithmetic", ["fp16", "fp32", "fp64", "fp8"]),
    ("Integer Arithmetic", ["integer"]),
    ("Other", ["misc"]),
]

def get_instruction_mix(
    data_dir: str, gpus: list[str],
) -> pl.LazyFrame:
    _INST_OP = "op_{}_inst_count"
    labels = [label for label, _ in INSTRUCTION_MIX_BUCKETS]
    op_cols = {
        op: _INST_OP.format(op)
        for _, ops in INSTRUCTION_MIX_BUCKETS
        for op in ops
    }

    per_gpu = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .filter((pl.col("gpu").is_in(gpus)))
        .group_by("gpu")
        .agg(*[pl.sum(col).alias(op) for op, col in op_cols.items()])
    )

    bucket_counts = [
        pl.sum_horizontal([pl.col(op) for op in ops]).alias(f"{label}_count")
        for label, ops in INSTRUCTION_MIX_BUCKETS
    ]
    counts = per_gpu.with_columns(bucket_counts).with_columns(
        pl.sum_horizontal([pl.col(f"{l}_count") for l in labels]).alias("total_count")
    )
    shares = [
        (pl.col(f"{l}_count") / pl.col("total_count") * 100).alias(f"{l}_pct")
        for l in labels
    ]
    return counts.with_columns(shares).select(
        ["gpu", "total_count"]
        + [f"{l}_count" for l in labels]
        + [f"{l}_pct" for l in labels]
    )


PROFILING_SETTINGS = [
    ("none", "default_executor_time_ns", None),
    ("nsys", "nsys_executor_time_ns", "nsys_time_s"),
    ("ncu_no_clock", "ncu-roofline_executor_time_ns", "ncu_rf_time_s"),
    ("ncu", "ncu_executor_time_ns", "ncu_time_s"),
]


def get_profiling_comparison(data_dir: str) -> pl.LazyFrame:
    kernel_time_cols = [c for _, _, c in PROFILING_SETTINGS if c is not None]
    kernels = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .group_by(["gpu", "sf", "query"])
        .agg([pl.sum(c).alias(f"kernel_{c}") for c in kernel_time_cols])
    )

    e2e = [
        (pl.col(e2e_col) / 1_000_000_000).alias(f"e2e_{key}_time_s")
        for key, e2e_col, _ in PROFILING_SETTINGS
    ]

    return (
        pl.scan_parquet(os.path.join(data_dir, "queries.parquet"))
        .filter((pl.col("processing_successful") == True))
        .with_columns(e2e)
        .join(kernels, on=["gpu", "sf", "query"], how="inner")
        .select(
            ["gpu", "sf", "query"]
            + [f"e2e_{key}_time_s" for key, _, _ in PROFILING_SETTINGS]
            + [f"kernel_{c}" for c in kernel_time_cols]
        )
    )


def get_queries(data_dir: str) -> pl.LazyFrame:
    kernels_df = (
        get_kernels(data_dir)
        .select(
            [
                "gpu",
                "sf",
                "query",
                "nsys_time_s",
                "ncu_rf_time_s",
            ]
        )
        .group_by(["gpu", "sf", "query"])
        .agg(
            pl.sum("nsys_time_s").alias("sum_kernels_nsys_time_s"),
            pl.sum("ncu_rf_time_s").alias("sum_kernels_ncu_rf_time_s"),
        )
    )

    queries = (
        (
            pl.scan_parquet(os.path.join(data_dir, "queries.parquet"))
            .filter(pl.col("processing_successful") == True)
            .with_columns(
                [
                    (
                        pl.col("nsys_executor_time_ns") / 1_000_000_000
                    ).alias("nsys_query_end_to_end_time_s"),
                ]
            )
            .join(kernels_df, on=["gpu", "sf", "query"], how="inner")
            .filter(pl.col("sf") <= 100)
        )
        .select(
            [
                "gpu",
                "sf",
                "query",
                "nsys_query_end_to_end_time_s",
                "sum_kernels_nsys_time_s",
                "sum_kernels_ncu_rf_time_s",
            ]
        )
        .with_columns(
            [
                (
                    pl.col("sum_kernels_nsys_time_s")
                    / pl.col("nsys_query_end_to_end_time_s")
                    * 100
                ).alias("time_spent_in_kernels_pct"),
            ]
        )
    )

    return queries
