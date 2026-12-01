import logging
from dataclasses import dataclass

import polars as pl

KB = 1024
MB = 1024 * KB
GB = 1024 * MB
KHZ = 1000
MHZ = 1000 * KHZ
GHZ = 1000 * MHZ


@dataclass(frozen=True)
class HardcodedGPUInformation:
    id: str
    name: str
    architecture: str

    # Source for these L1 caches: the NVIDIA architecture whitepapers,
    # https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications
    l1_size: int

    base_clock_rate: int  # nvidia-smi base-clocks
    boost_clock_rate: int  # nvidia-smi -q -d CLOCK


HARDCODED_GPUS: list[HardcodedGPUInformation] = [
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
        base_clock_rate=2151 * MHZ,  # This does not line up with techpowerup
        boost_clock_rate=3003 * MHZ,  # This does not line up with techpowerup
    ),
]


def find_hardcoded_gpu(gpu_name: str) -> HardcodedGPUInformation | None:
    for gpu in HARDCODED_GPUS:
        if gpu.name == gpu_name:
            return gpu

    return None


def process_gpu_and_system_env(gpu: pl.DataFrame, system_env: pl.DataFrame) -> pl.DataFrame | None:
    gpu = gpu.head(1)
    gpu_name = gpu["name"].item()

    gpu_info = find_hardcoded_gpu(gpu_name)
    if gpu_info is None:
        logging.warning(f"Did not find hardcoded information for the '{gpu_name}' GPU")
        return None

    compute_capability = f"{gpu['computeMajor'].item()}.{gpu['computeMinor'].item()}"

    sm_thread_count = gpu["maxWarpsPerSm"].item() * gpu["threadsPerWarp"].item()
    gpu_thread_count = sm_thread_count * gpu["smCount"].item()

    return pl.DataFrame(height=gpu.height).with_columns(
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
            (gpu.get_column("maxRegistersPerSm") // sm_thread_count).alias("registers_per_thread"),
            (gpu.get_column("maxShmemPerSm") / sm_thread_count).alias("shared_memory_b_size_per_thread"),
            pl.lit(gpu_info.l1_size / sm_thread_count).alias("l1_size_b_per_thread"),
            (gpu.get_column("l2CacheSize") / gpu_thread_count).alias("l2_size_b_per_thread"),
            (gpu.get_column("totalMemory") / gpu_thread_count).alias("dram_size_b_per_thread"),
            (gpu.get_column("memoryBandwidth") / gpu_thread_count).alias("dram_bw_b_s_per_thread"),
            gpu.get_column("maxShmemPerBlock").alias("static_shared_memory_max_size"),
            gpu.get_column("maxShmemPerBlockOptin").alias("total_shared_memory_max_size"),
            gpu.get_column("maxBlocksPerSm").alias("max_blocks_per_sm"),
            gpu.get_column("maxThreadsPerBlock").alias("max_threads_per_block"),
            gpu.get_column("computeMajor").alias("compute_major"),
            gpu.get_column("computeMinor").alias("compute_minor"),
            gpu.get_column("smMajor").alias("sm_major"),
            gpu.get_column("smMinor").alias("sm_minor"),
            gpu.get_column("maxRegistersPerBlock").alias("block_max_register_count"),
            pl.lit(system_env.filter(pl.col("name") == "OsDescription").select("value").item()).alias("os_name"),
            pl.lit(
                system_env.filter(pl.col("name") == "SoftwareReleaseVersion").select("value").item()
            ).alias("kernel_version"),
            pl.lit(
                system_env.filter(pl.col("name") == "NvDriverVersion").select("value").item()
            ).alias("nvidia_driver_version"),
            pl.lit(
                system_env.filter(pl.col("name") == "CudaDriverVersion").select("value").item()
            ).alias("cuda_driver_version"),
        ]
    )
