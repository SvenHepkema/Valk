#!/usr/bin/env python3

import argparse
from dataclasses import dataclass, field
import itertools
import json
import logging
import os
import sys
from typing import Any

import misc
import nsys
from datalake import TableEntry, MemoryDataLake, DiskDataLake
import operators as ops
import ncu

import re
import polars as pl
from tqdm import tqdm
from enum import Enum

import time
from collections import defaultdict


@dataclass
class NSYSProfile:
    executor_time_span: nsys.TimeSpan
    gpu_operators_time_span: nsys.TimeSpan
    sampling_metrics: pl.DataFrame
    kernels: pl.DataFrame
    memcpys: pl.DataFrame
    memsets: pl.DataFrame
    overheads: pl.DataFrame
    syncs: pl.DataFrame
    operators: pl.DataFrame
    system_env: pl.DataFrame
    gpu: pl.DataFrame

    @staticmethod
    def from_file(
        path: str,
        repetition: int,
    ):
        nsys_file = nsys.ParquetDir(path)
        regions = nsys_file.query_nvtx_regions(time_span=None)

        # Find target repetition
        target_repetition = regions.filter(
            (pl.col("region").str.starts_with(f"Repetition_{repetition}"))
        )
        assert target_repetition.height == 1
        repetition_time_span = nsys.TimeSpan(
            target_repetition["start"][0], target_repetition["end"][0]
        )

        kernels = nsys_file.query_kernels(
            time_span=repetition_time_span
        ).with_row_index("kernel_index")

        # Find the execution part
        repetition_regions = nsys_file.query_nvtx_regions(
            time_span=repetition_time_span
        )
        target_region = repetition_regions.filter(
            (pl.col("region").str.starts_with(f"Executor::execute"))
        )
        assert target_region.height == 1
        executor_time_span = nsys.TimeSpan(
            target_region["start"][0], target_region["end"][0]
        )

        # Query relevant metrics
        sampling_metrics = nsys_file.query_gpu_metrics(
            [
                nsys.Metric.DRAM_READ,
                nsys.Metric.DRAM_WRITE,
                nsys.Metric.SM_ACTIVE,
                nsys.Metric.SM_ISSUE_THROUGHPUT,
            ],
            time_span=executor_time_span,
        ).with_columns(
            (pl.col("read_dram_bw_pct") + pl.col("write_dram_bw_pct")).alias(
                "total_dram_bw_pct"
            )
        )

        memcpys = nsys_file.query_memory_copies(time_span=executor_time_span)
        memsets = nsys_file.query_memory_set(time_span=executor_time_span)
        overheads = nsys_file.query_overheads(time_span=executor_time_span)
        syncs = nsys_file.query_syncs(time_span=executor_time_span)

        operators = regions.filter(
            (pl.col("region").str.starts_with("OPERATOR"))
            & (pl.col("region").str.contains("GPU"))
            & (executor_time_span.start < pl.col("start"))
            & (pl.col("end") < executor_time_span.end)
        ).with_columns(
            pl.col("region")
            .str.extract(r"^OPERATOR_(\d+)_", 1)
            .cast(pl.Int64)
            .alias("node_id"),
            pl.col("region")
            .str.extract(r"^OPERATOR_\d+_(\d+)_", 1)
            .cast(pl.Int64)
            .alias("operator_id"),
            pl.col("region")
            .str.extract(r"^OPERATOR_\d+_\d+_GPU_([A-Z0-9]+)_", 1)
            .alias("engine"),
            pl.col("region")
            .str.extract(r"^OPERATOR_\d+_\d+_GPU_[A-Z0-9]+_(.+)$", 1)
            .alias("operator_type"),
            pl.col("start").alias("region_id"),
        )

        # Drop regions with no operators or memcpys in them
        keep_col = "region_id"
        gpu_active_region_ids = pl.concat(
            [
                nsys.join_range_dfs(
                    memcpys, operators, [keep_col], none_allowed=True
                ).filter(pl.col(keep_col).is_not_null())[keep_col],
                nsys.join_range_dfs(
                    memsets, operators, [keep_col], none_allowed=True
                ).filter(pl.col(keep_col).is_not_null())[keep_col],
                nsys.join_range_dfs(kernels, operators, [keep_col]).filter(
                    pl.col(keep_col).is_not_null()
                )[keep_col],
                nsys.join_range_dfs(
                    overheads, operators, [keep_col], none_allowed=True
                ).filter(pl.col(keep_col).is_not_null())[keep_col],
            ]
        ).unique()

        operators = operators.filter(
            (pl.col("region_id").is_in(gpu_active_region_ids))
        ).sort(["start"])

        gpu_operators_time_span = nsys.TimeSpan(
            start=operators["start"].first(), end=operators["end"].last()
        )

        def apply_operator_type_and_id(
            df: pl.DataFrame, none_allowed: bool
        ) -> pl.DataFrame:
            return nsys.join_range_dfs(
                df,
                operators,
                ["operator_type", "operator_id"],
                none_allowed=none_allowed,
            )

        return NSYSProfile(
            executor_time_span=executor_time_span,
            gpu_operators_time_span=gpu_operators_time_span,
            sampling_metrics=nsys.filter_df_on_timespan(
                sampling_metrics, gpu_operators_time_span
            ),
            kernels=nsys.filter_df_on_timespan(
                apply_operator_type_and_id(kernels, none_allowed=False),
                gpu_operators_time_span,
            ),
            memcpys=nsys.filter_df_on_timespan(
                apply_operator_type_and_id(memcpys, none_allowed=True),
                gpu_operators_time_span,
            ),
            memsets=nsys.filter_df_on_timespan(
                apply_operator_type_and_id(memsets, none_allowed=True),
                gpu_operators_time_span,
            ),
            overheads=nsys.filter_df_on_timespan(
                apply_operator_type_and_id(overheads, none_allowed=True),
                gpu_operators_time_span,
            ),
            syncs=nsys.filter_df_on_timespan(
                apply_operator_type_and_id(syncs, none_allowed=True),
                gpu_operators_time_span,
            ),
            operators=nsys.filter_df_on_timespan(operators, gpu_operators_time_span),
            gpu=nsys_file.query_gpu(),
            system_env=nsys_file.query_system_env(),
        )


RAMDISK_PATH = "/mnt/ramdisk/"
RAMDISK_HELP = """
# Create a mount point
sudo mkdir -p /mnt/ramdisk

# Mount a tmpfs (e.g., 2GB — adjust to your available RAM)
sudo mount -t tmpfs -o size=3G tmpfs /mnt/ramdisk
"""


@dataclass
class Benchmark:
    path: str
    tag: str
    status: str

    gpu: str
    sf: int
    query: int
    repetitions: int
    profiler: str

    @staticmethod
    def from_dir(path: str, status: str) -> "Benchmark":
        with open(os.path.join(path, "benchmark-metadata.json"), "r") as f:
            metadata = json.load(f)

        profiler = metadata["profiler"]
        if profiler == "ncu" and metadata["metrics"] == "roofline":
            profiler = "ncu_roofline"

        return Benchmark(
            path=path,
            tag=os.path.basename(path),
            status=status,
            gpu=metadata.get("gpu", "l4"),
            sf=metadata["sf"],
            query=metadata["query"],
            repetitions=metadata["repetitions"],
            profiler=profiler,
        )

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "tag": self.path,
            "status": self.status,
            "gpu": self.gpu,
            "sf": self.sf,
            "query": self.query,
            "repetitions": self.repetitions,
            "profiler": self.profiler,
        }

    def add_to_df(self, df: pl.DataFrame) -> pl.DataFrame:
        fields = {
            "tag": self.path,
            "gpu": self.gpu,
            "sf": self.sf,
            "query": self.query,
        }

        for f, value in fields.items():
            if f not in df.columns:
                df = df.with_columns(pl.lit(value).alias(f))

        return df


@dataclass
class BenchmarksIndex:
    dir_path: str
    json: dict

    @staticmethod
    def from_file(dir_path: str):
        with open(os.path.join(dir_path, "index.json"), "r") as file:
            return BenchmarksIndex(dir_path=dir_path, json=json.load(file))

    def collect_benchmarks(self) -> list[Benchmark]:
        benchmarks = []
        for tag, content in self.json.items():
            path = os.path.join(self.dir_path, tag)
            status = content["status"]
            benchmarks.append(Benchmark.from_dir(path=path, status=status))

        return benchmarks


@dataclass
class MeasurementSet:
    all_defaults: list[Benchmark]
    nsys: Benchmark
    ncu: Benchmark
    ncu_roofline: Benchmark

    def __repr__(self) -> str:
        return self.all_defaults[0].tag

    @property
    def gpu(self) -> str:
        return self.nsys.gpu

    @property
    def sf(self) -> int:
        return self.nsys.sf

    @property
    def query(self) -> int:
        return self.nsys.query

    def add_to_df(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.all_defaults[0].add_to_df(df)

    @staticmethod
    def from_benchmarks(benchmarks: list[Benchmark]) -> "MeasurementSet | None":
        defaults = [b for b in benchmarks if b.profiler == "none"]
        nsys = [b for b in benchmarks if b.profiler == "nsys"]
        ncu = [b for b in benchmarks if b.profiler == "ncu"]
        ncu_roofline = [b for b in benchmarks if b.profiler == "ncu_roofline"]

        default_repetitions = 5
        if (
            len(defaults) != default_repetitions
            or len(nsys) != 1
            or len(ncu) != 1
            or len(ncu_roofline) != 1
        ):
            return None

        return MeasurementSet(
            all_defaults=defaults,
            nsys=nsys[0],
            ncu=ncu[0],
            ncu_roofline=ncu_roofline[0],
        )


def collect_measurement_sets(benchmarks: list[Benchmark]) -> list[MeasurementSet]:
    successful_benchmarks = [b for b in benchmarks if b.status == "SUCCESS"]

    n_unsuccessful_benchmarks = len(benchmarks) - len(successful_benchmarks)
    if n_unsuccessful_benchmarks > 0:
        logging.info(
            f"Found {n_unsuccessful_benchmarks} benchmarks without status == SUCCESS"
        )

    benchmark_sets = defaultdict(list)

    for bs in successful_benchmarks:
        benchmark_sets[f"{bs.gpu}-{bs.sf}-{bs.query}"].append(bs)

    invalid_measurement_sets = 0
    valid_measurement_sets = []
    for bs in benchmark_sets.values():
        ms = MeasurementSet.from_benchmarks(bs)

        if ms is not None:
            valid_measurement_sets.append(ms)
        else:
            invalid_measurement_sets += 1

    logging.info(
        f"Found {len(benchmark_sets)} benchmark sets, Discarded {invalid_measurement_sets} measurement sets."
    )

    return valid_measurement_sets


def join_profiler_kernels(
    nsys_kernels: pl.DataFrame,
    ncu_kernels: pl.DataFrame,
    ncu_roofline_kernels: pl.DataFrame,
) -> pl.DataFrame | None:
    # TODO FIX and reinstate
    # assert nsys_kernels.height == ncu_kernels.height
    result = nsys_kernels.join(
        ncu_kernels, on=["kernel_index", "kernel_name"], how="inner"
    ).join(
        ncu_roofline_kernels,
        on=["kernel_index", "kernel_name"],
        how="inner",
        suffix="_roofline",
    )

    if result.height != nsys_kernels.height:
        logging.warning(
            f"Could not reconcile nsys with ncu kernels. Input kernels count: nsys: {nsys_kernels.height} ncu_kernels: {ncu_kernels.height}"
        )
        return None

    return result


KB = 1024
MB = 1024 * KB
GB = 1024 * MB
KHZ = 1000
MHZ = 1000 * KHZ
GHZ = 1000 * MHZ


@dataclass
class HardcodedGPUInformation:
    id: str
    name: str
    architecture: str

    # Source for these L1 caches: the NVIDIA architecture whitepapers,
    # https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications
    l1_size: int

    base_clock_rate: int # nvidia-smi base-clocks
    boost_clock_rate: int # nvidia-smi -q -d CLOCK


hardcoded_mapping: list[HardcodedGPUInformation] = [
    HardcodedGPUInformation(
        id="l4",
        name="NVIDIA L4",
        architecture="Ada Lovelace",
        l1_size=128 * KB,
        base_clock_rate=795 * MHZ,
        boost_clock_rate=2040 * MHZ,
    ),
    HardcodedGPUInformation(
        id="h100",
        name="NVIDIA H100 NVL",
        architecture="Hopper",
        l1_size=256 * KB,
        base_clock_rate=1080 * MHZ,
        boost_clock_rate=1785 * MHZ,
    ),
    HardcodedGPUInformation(
        id="gh200",
        name="NVIDIA GH200 120GB",
        architecture="Hopper",
        l1_size=256 * KB,
        base_clock_rate=1530 * MHZ,
        boost_clock_rate=1980 * MHZ,
    ),
    HardcodedGPUInformation(
        id="spark",
        name="NVIDIA GB10",
        architecture="Blackwell",
        l1_size=128 * KB,
        base_clock_rate=2151 * MHZ, # This does not line up with techpowerup
        boost_clock_rate=3003 * MHZ, # This does not line up with techpowerup
    ),
]


def process_gpu_and_system_env(
    gpu: pl.DataFrame, system_env: pl.DataFrame
) -> pl.DataFrame:
    gpu = gpu.head(1)
    gpu_name = gpu["name"].item()

    gpu_info = None
    for x in hardcoded_mapping:
        if x.name == gpu_name:
            gpu_info = x
    assert (
        gpu_info is not None
    ), f"Did not find hardcoded information for the '{gpu_name}' GPU"

    compute_capability = f"{gpu['computeMajor'].item()}.{gpu['computeMinor'].item()}"

    sm_thread_count = gpu["maxWarpsPerSm"].item() * gpu["threadsPerWarp"].item()
    gpu_thread_count = sm_thread_count * gpu["smCount"].item()

    system_df = pl.DataFrame().with_columns(
        [
            pl.lit(gpu_info.id).alias("id"),
            gpu.get_column("name").alias("gpu"),
            pl.lit(gpu_info.architecture).alias("gpu_architecture"),
            pl.lit(compute_capability).alias("compute_capability"),
            gpu.get_column("clockRate").alias("nsys_clock_rate_hz"),
            pl.lit(gpu_info.base_clock_rate).alias("nvidia_smi_base_clock_rate_hz"),
            pl.lit(gpu_info.boost_clock_rate).alias("nvidia_smi_boost_clock_rate_hz"),
            gpu.get_column("smCount").alias("sm_count"),
            gpu.get_column("maxWarpsPerSm").alias("max_warps_per_sm"),
            gpu.get_column("threadsPerWarp").alias("threads_per_warp"),
            pl.lit(sm_thread_count).alias("sm_thread_count"),
            pl.lit(gpu_thread_count).alias("gpu_thread_count"),
            gpu.get_column("maxRegistersPerSm").alias("sm_register_count"),
            gpu.get_column("constantMemory").alias("constant_memory_size"),
            gpu.get_column("maxShmemPerSm").alias("shared_memory_max_size_b"),
            pl.lit(gpu_info.l1_size).alias("l1_size_b"),
            gpu.get_column("l2CacheSize").alias("l2_size_b"),
            gpu.get_column("totalMemory").alias("dram_size_b"),
            gpu.get_column("memoryBandwidth").alias("dram_bw_b_s"),
            (gpu.get_column("maxRegistersPerSm") // sm_thread_count).alias(
                "registers_per_thread"
            ),
            (gpu.get_column("maxShmemPerSm") / sm_thread_count).alias(
                "shared_memory_b_size_per_thread"
            ),
            pl.lit(gpu_info.l1_size / sm_thread_count).alias("l1_size_b_per_thread"),
            (gpu.get_column("l2CacheSize") / gpu_thread_count).alias(
                "l2_size_b_per_thread"
            ),
            (gpu.get_column("totalMemory") / gpu_thread_count).alias(
                "dram_size_b_per_thread"
            ),
            (gpu.get_column("memoryBandwidth") / gpu_thread_count).alias(
                "dram_bw_b_s_per_thread"
            ),
            gpu.get_column("maxShmemPerBlock").alias("static_shared_memory_max_size"),
            gpu.get_column("maxShmemPerBlockOptin").alias(
                "total_shared_memory_max_size"
            ),
            gpu.get_column("maxBlocksPerSm").alias("max_blocks_per_sm"),
            gpu.get_column("maxThreadsPerBlock").alias("max_threads_per_block"),
            gpu.get_column("computeMajor").alias("compute_major"),
            gpu.get_column("computeMinor").alias("compute_minor"),
            gpu.get_column("smMajor").alias("sm_major"),
            gpu.get_column("smMinor").alias("sm_minor"),
            gpu.get_column("maxRegistersPerBlock").alias("block_max_register_count"),
            pl.lit(
                system_env.filter(pl.col("name") == "OsDescription")
                .select("value")
                .item()
            ).alias("os_name"),
            pl.lit(
                system_env.filter(pl.col("name") == "SoftwareReleaseVersion")
                .select("value")
                .item()
            ).alias("kernel_version"),
            pl.lit(
                system_env.filter(pl.col("name") == "NvDriverVersion")
                .select("value")
                .item()
            ).alias("nvidia_driver_version"),
            pl.lit(
                system_env.filter(pl.col("name") == "CudaDriverVersion")
                .select("value")
                .item()
            ).alias("cuda_driver_version"),
        ]
    )

    return system_df


def list_paths(path: str) -> list[str]:
    from pathlib import Path

    return sorted(str(p) for p in Path(path).glob("*"))


def parse_instrumentation(
    measurement_set: MeasurementSet,
) -> tuple[ops.Query, ops.Query, ops.Query, ops.Query, list[dict]] | None:
    try:
        default_queries_tuple = None
        all_defaults_queries_stats = []
        for i, d in enumerate(measurement_set.all_defaults):
            queries = ops.get_queries_from_file(os.path.join(d.path, f"instrumentation.log"))
            for q in queries:
                all_defaults_queries_stats.append(
                    {
                        "run": i + 1,
                        "repetition": q.repetition,
                        "execution_time_ms": q.executor_time_ns / 1_000_000,
                    })

                if default_queries_tuple is None or q.executor_time_ns < default_queries_tuple[0]:
                    default_queries_tuple = (q.executor_time_ns, queries)

        assert default_queries_tuple is not None
        default_queries = default_queries_tuple[1]

        nsys_queries = ops.get_queries_from_file(
            os.path.join(measurement_set.nsys.path, f"instrumentation.log")
        )
        ncu_queries = ops.get_queries_from_file(
            os.path.join(measurement_set.ncu.path, f"instrumentation.log")
        )
        ncu_roofline_queries = ops.get_queries_from_file(
            os.path.join(measurement_set.ncu_roofline.path, f"instrumentation.log")
        )

        assert default_queries == nsys_queries
        assert nsys_queries == ncu_queries
        assert ncu_queries == ncu_roofline_queries

        def select_query(queries: list[ops.Query]) -> ops.Query:
            # Sometimes the CPU time is longer for unknown reasons, or one of the kernels encounters
            # an overhead call before it can be executed. Therefore we always select the kernel with
            # the minimum amount of time.
            return min(queries, key=lambda query: query.executor_time_ns)

        return (
            select_query(default_queries),
            select_query(nsys_queries),
            ncu_queries[-1],  # Only the last repetition is instrumented
            ncu_roofline_queries[-1],  # Only the last repetition is instrumented
            all_defaults_queries_stats,
        )
    except:
        return None


def get_operator(_: int, name: str) -> str | None:
    operator_re = re.compile(r"^OPERATOR_\d+_\d+_GPU_[A-Z0-9]+_(.+)$")
    if name.startswith("OPERATOR"):
        m = operator_re.match(name)
        return m.group(1) if m else None
    return None


operator_extractor = ncu.NVTXRegionExtractor(
    name="ncu_operator_type", extractor=get_operator
)


def process_directories(input_dir_paths: list[str], output_dir_path: str):
    data_lake = DiskDataLake(path=RAMDISK_PATH)

    benchmarks = []
    for input_dir_path in input_dir_paths:
        benchmarks += BenchmarksIndex.from_file(input_dir_path).collect_benchmarks()

    measurement_sets = collect_measurement_sets(benchmarks)
    successfully_parsed_measurement_sets = 0
    for ms in tqdm(measurement_sets):
        parsed_instrumentation = parse_instrumentation(ms)

        if parsed_instrumentation is None:
            logging.warning(
                f"Encountered exception during parsing of instrumentation, skipping {ms}."
            )
            continue

        (
            default_query,
            nsys_query,
            ncu_query,
            ncu_roofline_query,
            all_defaults_queries_stats,
        ) = parsed_instrumentation

        if default_query.executor_time_ns > nsys_query.executor_time_ns:
            logging.warning(
                f"{ms.gpu} SF{ms.sf} Q{ms.query} Timing mismatch between default: {default_query.executor_time_ns / 1_000_000:.02f}  and nsys: {nsys_query.executor_time_ns / 1_000_000:.02f}"
            )

        fallback_commit: dict[str, TableEntry] = {
            "default_queries_stats": TableEntry(
                ms.add_to_df(pl.DataFrame(all_defaults_queries_stats))
            ),
            "queries": TableEntry(
                ms.add_to_df(
                    pl.DataFrame(
                        {
                            "default_executor_time_ns": [
                                default_query.executor_time_ns
                            ],
                            "default_barrier_time_ns": [default_query.barrier_time_ns],
                            "nsys_executor_time_ns": [nsys_query.executor_time_ns],
                            "nsys_barrier_time_ns": [nsys_query.barrier_time_ns],
                            "ncu_executor_time_ns": [ncu_query.executor_time_ns],
                            "ncu_barrier_time_ns": [ncu_query.barrier_time_ns],
                            "ncu_roofline_executor_time_ns": [
                                ncu_roofline_query.executor_time_ns
                            ],
                            "ncu_roofline_barrier_time_ns": [
                                ncu_roofline_query.barrier_time_ns
                            ],
                            "processing_successful": False,
                        }
                    )
                )
            ),
        }

        try:
            nsys_profile = NSYSProfile.from_file(
                path=os.path.join(ms.nsys.path, "profile_pqtdir"),
                repetition=nsys_query.repetition,
            )
        except Exception as e:
            logging.warning(
                f"Encountered exception during parsing of nsys report, skipping {ms}."
            )
            data_lake.add(fallback_commit)
            continue

        ncu_kernels = ncu.Profile(os.path.join(ms.ncu.path, "profile.ncu-rep")).parse(
            nvtx_extractors=[operator_extractor],
        )
        ncu_roofline_kernels = ncu.Profile(
            os.path.join(ms.ncu_roofline.path, "roofline-profile.ncu-rep")
        ).parse(
            nvtx_extractors=[operator_extractor],
        )

        kernels = join_profiler_kernels(
            nsys_profile.kernels, ncu_kernels, ncu_roofline_kernels
        )

        if kernels is None:
            logging.warning(
                f"Encountered exception during parsing of kernels, skipping {ms}."
            )
            data_lake.add(fallback_commit)
            continue

        commit: dict[str, TableEntry] = {
            "default_queries_stats": TableEntry(
                ms.add_to_df(pl.DataFrame(all_defaults_queries_stats))
            ),
            "queries": TableEntry(
                pl.DataFrame(
                    {
                        "nsys_executor_start": [nsys_profile.executor_time_span.start],
                        "nsys_executor_end": [nsys_profile.executor_time_span.end],
                        "nsys_executor_duration": [
                            nsys_profile.executor_time_span.duration
                        ],
                        "nsys_gpu_operators_time_span_start_ns": [
                            nsys_profile.gpu_operators_time_span.start
                        ],
                        "nsys_gpu_operators_time_span_end_ns": [
                            nsys_profile.gpu_operators_time_span.end
                        ],
                        "nsys_gpu_operators_time_span_duration_ns": [
                            nsys_profile.gpu_operators_time_span.duration
                        ],
                        "default_executor_time_ns": [default_query.executor_time_ns],
                        "default_barrier_time_ns": [default_query.barrier_time_ns],
                        "nsys_executor_time_ns": [nsys_query.executor_time_ns],
                        "nsys_barrier_time_ns": [nsys_query.barrier_time_ns],
                        "ncu_executor_time_ns": [ncu_query.executor_time_ns],
                        "ncu_barrier_time_ns": [ncu_query.barrier_time_ns],
                        "ncu-roofline_executor_time_ns": [
                            ncu_roofline_query.executor_time_ns
                        ],
                        "ncu-roofline_barrier_time_ns": [
                            ncu_roofline_query.barrier_time_ns
                        ],
                        "plan": json.dumps(default_query.plan.original_json),
                        "processing_successful": True,
                    }
                )
            ),
            "operators": TableEntry(default_query.operators_to_df()),
            "kernels": TableEntry(kernels),
            "sampling_metrics": TableEntry(nsys_profile.sampling_metrics),
            "memcpys": TableEntry(nsys_profile.memcpys),
            "memsets": TableEntry(nsys_profile.memsets),
            "overheads": TableEntry(nsys_profile.overheads),
            "syncs": TableEntry(nsys_profile.syncs),
            "nsys_operators": TableEntry(nsys_profile.operators),
            "system": TableEntry(
                process_gpu_and_system_env(nsys_profile.gpu, nsys_profile.system_env),
                sort_columns=False,
                only_keep_unique=True,
            ),
        }

        # Add metadata fields to every table
        adjusted_commit: dict[str, TableEntry] = {}
        no_metadata_tables = ["system"]
        for key, entry in commit.items():
            if key not in no_metadata_tables:
                entry.df = ms.add_to_df(entry.df)

            adjusted_commit[key] = entry

        data_lake.add(adjusted_commit)
        successfully_parsed_measurement_sets += 1

    logging.info(
        f"Successfully parsed measurement sets: {successfully_parsed_measurement_sets}"
    )

    data_lake.save(output_dir_path)


def main(args: argparse.Namespace) -> None:
    input_dir_paths = args.input_dir.split(",")
    for p in input_dir_paths:
        assert misc.directory_exists(p)
    assert misc.directory_exists(args.output_dir)

    assert misc.directory_exists(RAMDISK_PATH), RAMDISK_HELP

    process_directories(input_dir_paths, args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="program")

    parser.add_argument(
        "input_dir",
        type=str,
        help="directory_to_read_results_from",
    )
    parser.add_argument(
        "output_dir",
        default=None,
        type=str,
        help="directory_to_write_results_to",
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
    logging.basicConfig(level=args.logging_level)  # filename='program.log',
    logging.info(
        f"Started {os.path.basename(sys.argv[0])} with the following args: {args}"
    )

    main(args)
