from dataclasses import dataclass
import polars as pl
import os
from pathlib import Path

from enum import Enum

def file_exists(path: str | Path) -> bool:
    return Path(path).is_file()

def get_mapping_for_enum(enum) -> dict:
    return {member.value: member.name for member in enum}


class MemoryCopyOperation(Enum):
    UNKNOWN = 0
    HOST_TO_DEVICE = 1
    DEVICE_TO_HOST = 2
    HOST_TO_ARRAY = 3
    ARRAY_TO_HOST = 4
    ARRAY_TO_ARRAY = 5
    ARRAY_TO_DEVICE = 6
    DEVICE_TO_ARRAY = 7
    DEVICE_TO_DEVICE = 8
    HOST_TO_HOST = 9
    PEER_TO_PEER = 10
    UNIFIED_HOST_TO_DEVICE = 11
    UNIFIED_DEVICE_TO_HOST = 12
    UNIFIED_DEVICE_TO_DEVICE = 13


class MemoryType(Enum):
    PAGEABLE = 0
    PINNED = 1
    DEVICE = 2
    ARRAY = 3
    MANAGED = 4
    DEVICE_STATIC = 5
    MANAGED_STATIC = 6
    UNKNOWN = 7


class OverheadType(Enum):
    UNDEFINED = "OVERHEAD_UNDEFINED"
    UNKNOWN = "OVERHEAD_UNKNOWN"
    DRIVER_COMPILER = "OVERHEAD_DRIVER_COMPILER"
    BUFFER_FLUSH = "OVERHEAD_CUPTI_BUFFER_FLUSH"
    INSTRUMENTATION = "OVERHEAD_CUPTI_INSTRUMENTATION"
    RESOURCE = "OVERHEAD_CUPTI_RESOURCE"
    RUNTIME_TRIGGERED_MODULE_LOADING = "OVERHEAD_RUNTIME_TRIGGERED_MODULE_LOADING"
    LAZY_FUNCTION_LOADING = "OVERHEAD_LAZY_FUNCTION_LOADING"
    COMMAND_BUFFER_FULL = "OVERHEAD_COMMAND_BUFFER_FULL"


class SyncType(Enum):
    UNKNOWN = 0
    EVENT_SYNC = 1
    STREAM_WAIT_SYNC = 2
    STREAM_SYNC = 3
    CONTEXT_SYNC = 4


class Metric(Enum):
    SM_ACTIVE = "SMs Active [Throughput %]"
    SM_ISSUE_THROUGHPUT = "SM Issue [Throughput %]"
    WARPS_IN_FLIGHT_THROUGHPUT = "Compute Warps in Flight [Throughput %]"
    WARPS_IN_FLIGHT_AVG = "Compute Warps in Flight [Avg]"
    WARPS_IN_FLIGHT_AVG_CYCLE = "Compute Warps in Flight [Avg Warps per Cycle]"
    DRAM_READ = "DRAM Read Bandwidth [Throughput %]"
    DRAM_WRITE = "DRAM Write Bandwidth [Throughput %]"


@dataclass
class TimeSpan:
    start: int
    end: int

    def __post_init__(self):
        assert self.start <= self.end

    @property
    def duration(self) -> int:
        return self.end - self.start


class ParquetDir:
    dir_path: str

    def __init__(self, dir_path):
        self.dir_path = dir_path

    def _table_exists(self, name) -> bool:
        return file_exists(os.path.join(self.dir_path, f"{name}.parquet"))

    def _read_table(self, name) -> pl.LazyFrame | None:
        path = os.path.join(self.dir_path, f"{name}.parquet")

        if not os.path.isfile(path):
            return None

        return pl.scan_parquet(path)


    def query_nvtx_regions(self, time_span: TimeSpan | None) -> pl.DataFrame:
        df = (
            self._read_table("NVTX_EVENTS")
            .select(["start", "end", "text"])
            .rename({"text": "region"})
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        return df.collect()

    def query_memory_set(self, time_span: TimeSpan | None) -> pl.DataFrame:
        table_name = "CUPTI_ACTIVITY_KIND_MEMSET"
        if not self._table_exists(table_name):
            return pl.DataFrame(schema={"start": pl.Int64, "end": pl.Int64, "type": pl.UInt32})

        df = (
            self._read_table(table_name)
            .select(["start", "end", "memKind"])
            .rename({"memKind": "type"})
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        return df.collect()

    def query_overheads(self, time_span: TimeSpan | None) -> pl.DataFrame:
        enum_df = self._read_table("ENUM_CUPTI_OVERHEAD_TYPE")

        if enum_df is None:
            return pl.DataFrame(schema={
                "start": pl.Int64, 
                "end": pl.Int64, 
                "type": pl.UInt32, 
                "label": pl.String,
            })


        df = (
            self._read_table("CUPTI_ACTIVITY_KIND_OVERHEAD")
            .select(["start", "end", "overheadType"])
            .rename({"overheadType": "type"})
        )

        df = df.join(enum_df, left_on="type", right_on="id", how="inner").select(
            ["start", "end", "type", "label"]
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        return df.collect()

    def query_syncs(self, time_span: TimeSpan | None) -> pl.DataFrame:
        df = (
            self._read_table("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")
            .select(["start", "end", "syncType"])
            .rename({"syncType": "type"})
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        return df.collect()


    def query_gpu_metrics(
        self, metrics: list[Metric], time_span: TimeSpan | None
    ) -> pl.DataFrame:
        samples_df = self._read_table("GPU_METRICS")

        enum_df = (
            self._read_table("TARGET_INFO_GPU_METRICS")
            .filter(pl.col("metricName").is_in([m.value for m in metrics]))
            .collect()
        )
        new_columns = [
            (r["metricName"], r["metricId"]) for r in enum_df.iter_rows(named=True)
        ]

        if time_span:
            samples_df = samples_df.filter(
                (time_span.start < pl.col("timestamp"))
                & (pl.col("timestamp") < time_span.end)
                & pl.col("metricId").is_in([id for _, id in new_columns])
            )

        rename_keys = {
            Metric.DRAM_READ.value: "read_dram_bw_pct",
            Metric.DRAM_WRITE.value: "write_dram_bw_pct",
            Metric.SM_ACTIVE.value: "sm_active_pct",
            Metric.SM_ISSUE_THROUGHPUT.value: "sm_issue_pct",
        }

        rename_mapping = {}
        null_mapping = []

        for key, value in rename_keys.items():
            if len(enum_df.filter(pl.col("metricName") == key)) == 0:
                null_mapping.append(value)
            else:
                rename_mapping[key] = value

        samples_df = (
            (
                samples_df.with_columns(
                    [
                        pl.when(pl.col("metricId") == id)
                        .then(pl.col("value"))
                        .otherwise(None)
                        .alias(name)
                        for name, id in new_columns
                    ]
                )
                .group_by(["timestamp"])
                .agg([pl.col(name).drop_nulls().first() for name, _ in new_columns])
            )
            .rename(rename_mapping)
            .with_columns([pl.lit(None).cast(pl.Int64).alias(x) for x in null_mapping])
        )

        return samples_df.sort("timestamp").collect()

    def query_system_env(self) -> pl.DataFrame:
        return self._read_table("TARGET_INFO_SYSTEM_ENV").collect()

    def query_gpu(self) -> pl.DataFrame:
        return self._read_table("TARGET_INFO_GPU").collect()

    def query_memory_copies(
        self,
        time_span: TimeSpan | None,
    ) -> pl.DataFrame:
        df = (
            self._read_table("CUPTI_ACTIVITY_KIND_MEMCPY")
            .select(["start", "end", "copyKind", "bytes"])
            .rename({"copyKind": "copy_type"})
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        GB = 1000 * 1000 * 1000
        # Assuming query_gpu returns a DataFrame that's already collected
        clock_rate = self.query_gpu()[0, "clockRate"]

        # Apply calculations lazily before collecting
        df = df.with_columns(
            pl.col("copy_type")
            .replace_strict(
                get_mapping_for_enum(MemoryCopyOperation), return_dtype=pl.Utf8
            )
            .alias("type"),
            (
                (pl.col("bytes") / GB)
                / ((pl.col("end") - pl.col("start")) / clock_rate)
            ).alias("bandwidth_gb_s"),
        )

        return df.collect()

    def query_kernels(self, time_span: TimeSpan | None) -> pl.DataFrame:
        kernels = self._read_table("CUPTI_ACTIVITY_KIND_KERNEL")
        strings = self._read_table("StringIds")

        df = (
            kernels.join(strings, left_on="shortName", right_on="id", how="inner")
            .rename({"value": "kernel_name"})
            .join(strings, left_on="demangledName", right_on="id", how="inner")
            .rename({"value": "demangled_kernel_name"})
            .select(["start", "end", "kernel_name", "demangled_kernel_name"])
            .with_columns((pl.col("end") - pl.col("start")).alias("duration"))
        )

        if time_span:
            df = df.filter(
                (time_span.start < pl.col("start")) & (pl.col("end") < time_span.end)
            )

        return df.sort("start").collect()


def join_range_dfs(
    inner_df: pl.DataFrame,
    outer_df: pl.DataFrame,
    keep_cols: list[str],
    none_allowed: bool = False,
) -> pl.DataFrame:
    """
    Assumes that all ranges of inner df fit within outer df
    Return: df with all rows of inner df, and the value of keep cols of outer_df, for
    the outer row which has the closest 'start' as the inner row.
    """
    assert "start" in inner_df.columns and "end" in inner_df.columns
    assert "start" in outer_df.columns and "end" in outer_df.columns

    inner_df = inner_df.sort("start")
    outer_df = outer_df.sort("start").rename(
        {"start": "outer_start", "end": "outer_end"}
    )
    drop_cols = [c for c in outer_df.columns if c not in keep_cols]

    df = inner_df.join_asof(
        outer_df, left_on="start", right_on="outer_start", strategy="backward"
    )

    if none_allowed:
        df = df.with_columns(
            pl.when(pl.col("start") > pl.col("outer_end"))
            .then(None)
            .otherwise(pl.col(keep_cols))
            .name.keep()
        )
    else:
        assert (
            df.filter((pl.col("start") > pl.col("outer_end"))).height == 0
        ), "Rows detected with no outer regions, but none_allowed set to False"

    assert (
        df.filter(
            (pl.col("start") <= pl.col("outer_end"))
            & (pl.col("end") > pl.col("outer_end"))
        ).height
        == 0
    ), "Inner and outer df have overlapping rows"

    df = df.drop(drop_cols)

    return df

def filter_df_on_timespan(
    df: pl.DataFrame, time_span: TimeSpan
) -> pl.DataFrame:
    if "timestamp" in df.columns:
        return df.filter(
            (time_span.start <= pl.col("timestamp"))
            & (pl.col("timestamp") <= time_span.end)
        )
    elif "start" in df.columns:
        return df.filter(
            (time_span.start <= pl.col("start"))
            & (pl.col("end") <= time_span.end)
        )
    else:
        raise Exception("This is not a time dated df")

