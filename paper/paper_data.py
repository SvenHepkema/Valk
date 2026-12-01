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

# Every "share of kernel time" in the paper is weighted by this column. The
# nsys time is the lightly-perturbed real execution time and the column behind
# the speedup table and the query-time figure, so kernel-time shares stay
# consistent with the headline timings. The ncu_* times are replay times and
# must not be mixed in.
KERNEL_TIME_COL = "nsys_time_s"
KERNEL_TIME_SUM_COL = f"sum_{KERNEL_TIME_COL}"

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


def _scan_kernels(data_dir: str) -> pl.LazyFrame:
    return pl.scan_parquet(os.path.join(data_dir, "kernels.parquet")).filter(
        pl.col("ncu_rf_time_s").is_not_null()
    )


def get_kernels(data_dir: str) -> pl.LazyFrame:
    roofline_peaks = get_gpu_rooflines(data_dir)
    kernels_df = (
        _scan_kernels(data_dir)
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
                "dataset",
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


def _median_kernel_time_per_query(data_dir: str) -> pl.LazyFrame:
    """Per (gpu, dataset, sf, query): the median summed kernel time over its
    nsys runs, one run being a (sample, repetition) pair. The median rather
    than the last run is what the reviewers asked for, and it is the reduction
    every repeated measurement in this file uses."""
    group_keys = ["gpu", "dataset", "sf", "query"]
    per_run = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .group_by(group_keys + ["sample", "repetition"])
        .agg(pl.col("nsys_time_s").sum().alias("run_s"))
    )
    return per_run.group_by(group_keys).agg(
        pl.col("run_s").median().alias("median_run_s")
    )


def get_kernel_time_by_dataset(data_dir: str) -> pl.LazyFrame:
    median_per_query = _median_kernel_time_per_query(data_dir)

    scale_gpu_count = median_per_query.group_by("dataset", "sf").agg(
        pl.col("gpu").n_unique().alias("n_gpus_at_scale")
    )
    query_gpu_count = median_per_query.group_by("dataset", "sf", "query").agg(
        pl.col("gpu").n_unique().alias("n_gpus_for_query")
    )
    complete_queries = (
        query_gpu_count.join(
            scale_gpu_count, on=["dataset", "sf"], how="inner", nulls_equal=True
        )
        .filter(pl.col("n_gpus_for_query") == pl.col("n_gpus_at_scale"))
        .select("dataset", "sf", "query")
    )
    median_per_query = median_per_query.join(
        complete_queries, on=["dataset", "sf", "query"], how="inner", nulls_equal=True
    )

    return median_per_query.group_by("gpu", "dataset", "sf").agg(
        (pl.col("median_run_s").sum() * 1000).alias("ms")
    )


def get_query_time_breakdown(data_dir: str) -> pl.LazyFrame:
    """Per (gpu, dataset, sf, query): unprofiled end-to-end time (the median
    of its repetitions), the matching median-run sum of kernel times, and the
    remainder ("overhead"). A query that failed to complete on a GPU simply
    has no row for that GPU, same as every other query/kernel join in this
    file."""
    group_keys = ["gpu", "dataset", "sf", "query"]
    e2e = (
        pl.scan_parquet(os.path.join(data_dir, "queries.parquet"))
        .filter(pl.col("profiler") == "none")
        .group_by(group_keys)
        .agg((pl.col("executor_time_ns").median() / 1e9).alias("e2e_time_s"))
    )

    return (
        e2e.join(
            _median_kernel_time_per_query(data_dir),
            on=group_keys,
            how="left",
            nulls_equal=True,
        )
        .rename({"median_run_s": "kernel_time_s"})
        .with_columns(
            (pl.col("e2e_time_s") - pl.col("kernel_time_s")).alias("overhead_time_s")
        )
    )


STALL_PCT_SUFFIX = "_stall_pct"


def get_kernel_saturation(data_dir: str) -> pl.LazyFrame:
    lf = _scan_kernels(data_dir)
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
                "dataset",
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
    KERNEL_TIME_COL,
]


def get_matched_kernels(
    data_dir: str, dataset: str, base_gpu: str, target_gpu: str
) -> pl.LazyFrame:
    kernels = _scan_kernels(data_dir).filter(pl.col("dataset") == dataset)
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

    # nulls_equal: a dataset without a scale factor carries sf = null, and a
    # plain join drops it instead of matching null to null.
    return side(base_gpu, "_base").join(
        side(target_gpu, "_target"), on=join_keys, how="inner", nulls_equal=True
    )


def get_matched_speedup_by_class(
    data_dir: str, dataset: str, base_gpu: str, target_gpu: str, sf: int | None
) -> pl.LazyFrame:
    weight = pl.col(f"{KERNEL_TIME_COL}_target")
    ratio = pl.col(f"{KERNEL_TIME_COL}_base") / pl.col(f"{KERNEL_TIME_COL}_target")
    return (
        get_matched_kernels(data_dir, dataset, base_gpu, target_gpu)
        .filter(pl.col("sf").eq_missing(sf))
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
    group_total = pl.col(time_col).sum().over(group_col)
    return (
        lf.with_columns((pl.col(time_col) / group_total * 100).alias("sum_pct"))
        .sort([group_col, time_col], descending=[False, True])
        .with_columns(pl.col("sum_pct").cum_sum().over(group_col).alias("cum_pct"))
    )


def get_kernel_breakdown(
    data_dir: str, dataset: str, gpus: list[str], sf: int | None
) -> pl.LazyFrame:
    w = pl.col(KERNEL_TIME_COL)
    weighted = [
        ((pl.col(m) * w).sum() / w.sum()).alias(m)
        for m in KERNEL_BREAKDOWN_METRICS
    ]

    ncu_weight = pl.col(KERNEL_TIME_COL)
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
        _scan_kernels(data_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & (pl.col("gpu").is_in(gpus))
            & pl.col("sf").eq_missing(sf)
        )
        .join(rooflines, on="gpu", how="inner")
        .with_columns(
            (pl.col("rf_bandwidth_dram") / pl.col("peak_dram_bw") * 100).alias(
                "dram_pct_rf"
            )
        )
        .group_by(["gpu", "short_name"])
        .agg(
            pl.sum(KERNEL_TIME_COL).alias(KERNEL_TIME_SUM_COL),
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
        (pl.col("mem_bound_time_sum") / pl.col(KERNEL_TIME_SUM_COL) * 100).alias(
            "mem_bound_pct"
        ),
        operators,
    )

    return _add_time_shares(agg, group_col="gpu", time_col=KERNEL_TIME_SUM_COL)


INSTRUCTION_MIX_BUCKETS: list[tuple[str, list[str]]] = [
    ("Memory", ["memory"]),
    ("Control", ["control"]),
    ("Bitwise", ["bit"]),
    ("Conver.", ["conversion"]),
    ("Uniform", ["uniform"]),
    ("Comm.", ["inter_thread_communication"]),
    ("Float", ["fp16", "fp32", "fp64", "fp8"]),
    ("Integer", ["integer"]),
    ("Other", ["misc"]),
]

def _common_sfs(lf: pl.LazyFrame, dataset: str, gpus: list[str]) -> list[int | None]:
    df = (
        lf.filter((pl.col("dataset") == dataset) & pl.col("gpu").is_in(gpus))
        .select("gpu", "sf")
        .unique()
        .collect()
    )
    gpu_set = set(gpus)
    return sorted(
        (
            sf
            for sf in df["sf"].unique(maintain_order=True).to_list()
            if gpu_set <= set(df.filter(pl.col("sf").eq_missing(sf))["gpu"].to_list())
        ),
        key=lambda sf: (sf is None, sf),
    )


def _highest_common_sf(
    lf: pl.LazyFrame, dataset: str, gpus: list[str]
) -> int | None:
    common = _common_sfs(lf, dataset, gpus)
    assert common, (
        f"no scale of {dataset} was completed by all of {gpus}, so there is "
        "nothing the GPUs can be compared at"
    )
    scaled = [sf for sf in common if sf is not None]
    return max(scaled) if scaled else None


def get_common_sfs(data_dir: str, dataset: str, gpus: list[str]) -> list[int | None]:
    """Every sf value (None included, for datasets with no scale factor) for
    which every one of `gpus` has at least one NCU-profiled kernel of this
    dataset -- the scales a per-kernel figure can be drawn at."""
    return _common_sfs(_scan_kernels(data_dir), dataset, gpus)


def get_highest_common_sf(data_dir: str, dataset: str, gpus: list[str]) -> int | None:
    """The largest scale of `dataset` every one of `gpus` has NCU-profiled
    kernels for, or None for a dataset that has no scale factor."""
    return _highest_common_sf(_scan_kernels(data_dir), dataset, gpus)


def get_highest_common_query_sf(
    data_dir: str, dataset: str, gpus: list[str]
) -> int | None:
    """As get_highest_common_sf, but over the unprofiled query timings. Figures
    built from those must not have their scale chosen by NCU coverage, which is
    a property of a different run."""
    return _highest_common_sf(
        pl.scan_parquet(os.path.join(data_dir, "queries.parquet")).filter(
            pl.col("profiler") == "none"
        ),
        dataset,
        gpus,
    )


def get_instruction_mix(
    data_dir: str, gpus: list[str], dataset_scales: list[tuple[str, int | None]]
) -> pl.LazyFrame:
    _INST_OP = "op_{}_inst_count"
    labels = [label for label, _ in INSTRUCTION_MIX_BUCKETS]
    op_cols = {
        op: _INST_OP.format(op)
        for _, ops in INSTRUCTION_MIX_BUCKETS
        for op in ops
    }

    selection = pl.any_horizontal(
        [
            (pl.col("dataset") == dataset)
            & pl.col("sf").eq_missing(sf)
            for dataset, sf in dataset_scales
        ]
    )
    per_gpu = (
        _scan_kernels(data_dir)
        .filter(pl.col("gpu").is_in(gpus) & selection)
        .group_by("dataset", "gpu")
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
        ["dataset", "gpu", "total_count"]
        + [f"{l}_count" for l in labels]
        + [f"{l}_pct" for l in labels]
    )


# (our name for the setting, the `profiler` category it corresponds to in
# queries.parquet, the matching per-kernel time column in kernels.parquet).
PROFILING_SETTINGS = [
    ("none", "none", None),
    ("nsys", "nsys", "nsys_time_s"),
    ("ncu_no_clock", "ncu_roofline", "ncu_rf_time_s"),
    ("ncu", "ncu", "ncu_time_s"),
]


def get_profiling_comparison(data_dir: str) -> pl.LazyFrame:
    kernel_time_cols = [c for _, _, c in PROFILING_SETTINGS if c is not None]
    group_keys = ["gpu", "dataset", "sf", "query"]

    # A profiler's kernel time is only comparable against the nsys time of the
    # *same* kernels. NCU does not always return a kernel, so summing its
    # column over the whole query and dividing by the full nsys sum understates
    # the ratio wherever coverage is partial; each column therefore carries its
    # own matched nsys baseline.
    def matched_sums(c: str) -> list[pl.Expr]:
        both = pl.col(c).is_not_null() & pl.col(KERNEL_TIME_COL).is_not_null()
        return [
            pl.when(both.any())
            .then(pl.col(c).filter(both).sum())
            .alias(f"kernel_{c}"),
            pl.when(both.any())
            .then(pl.col(KERNEL_TIME_COL).filter(both).sum())
            .alias(f"base_{c}"),
        ]

    def null_safe_median(c: str) -> pl.Expr:
        return (
            pl.when(pl.col(c).null_count() == pl.len())
            .then(None)
            .otherwise(pl.col(c).median())
            .alias(c)
        )

    sum_cols = [f"{prefix}_{c}" for c in kernel_time_cols for prefix in ("kernel", "base")]
    kernels = (
        pl.scan_parquet(os.path.join(data_dir, "kernels.parquet"))
        .group_by(group_keys + ["sample", "repetition"])
        .agg([expr for c in kernel_time_cols for expr in matched_sums(c)])
        .group_by(group_keys)
        .agg([null_safe_median(c) for c in sum_cols])
    )

    queries = pl.scan_parquet(os.path.join(data_dir, "queries.parquet"))
    is_ncu_family = pl.col("profiler").is_in(["ncu", "ncu_roofline"])
    is_last_repetition = pl.col("repetition") == pl.col("repetition").max().over(
        group_keys + ["profiler", "sample"]
    )
    e2e_wide = (
        queries.filter(~is_ncu_family | is_last_repetition)
        .group_by(group_keys + ["profiler"])
        .agg((pl.col("executor_time_ns").median() / 1_000_000_000).alias("time_s"))
        .collect()
        .pivot(on="profiler", index=group_keys, values="time_s")
        .rename(
            {profiler: f"e2e_{key}_time_s" for key, profiler, _ in PROFILING_SETTINGS}
        )
        .lazy()
    )

    return (
        # nulls_equal: a dataset without a scale factor carries sf = null, and
        # a plain join drops it instead of matching null to null.
        e2e_wide.join(kernels, on=group_keys, how="inner", nulls_equal=True)
        .select(
            group_keys
            + [f"e2e_{key}_time_s" for key, _, _ in PROFILING_SETTINGS]
            + [f"{prefix}_{c}" for c in kernel_time_cols for prefix in ("kernel", "base")]
        )
    )


