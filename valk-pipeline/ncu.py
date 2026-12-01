import pathlib
import re
from typing import Any, Callable

import polars as pl
from dataclasses import dataclass

try:
    import ncu_report
except ImportError:
    print("ncu_report PACKAGE NOT FOUND, CAN NOT EXTRACT NCU REPORTS. USE A MACHINE WITH Nsight Compute TO RESOLVE")
    ncu_report = None

# Descriptions from https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference
GENERAL_METRICS = [
    "launch__barrier_count",  # Number of barriers in the kernel launch.
    "launch__block_dim_x",  # Maximum number of threads for the kernel launch in X dimension.
    "launch__block_dim_y",  # Maximum number of threads for the kernel launch in Y dimension.
    "launch__block_dim_z",  # Maximum number of threads for the kernel launch in Z dimension.
    "launch__block_size",  # Maximum total number of threads per block for the kernel launch.
    "launch__grid_dim_x",  # Maximum number of blocks for the kernel launch in X dimension.
    "launch__grid_dim_y",  # Maximum number of blocks for the kernel launch in Y dimension.
    "launch__grid_dim_z",  # Maximum number of blocks for the kernel launch in Z dimension.
    "launch__grid_size",  # Maximum total number of blocks for the kernel launch.
    "launch__registers_per_thread",  # Number of registers allocated per thread.
    "launch__registers_per_thread_allocated",  # Number of registers allocated per thread.
    "launch__shared_mem_config_size",  # Shared memory size configured for the kernel launch. The size depends on the static, dynamic, and driver shared memory requirements as well as the specified or platform-determined configuration size.
    "launch__shared_mem_per_block",  # Shared memory size per block.
    "launch__shared_mem_per_block_allocated",  # Allocated shared memory size per block.
    "launch__shared_mem_per_block_driver",  # Shared memory size per block, allocated for the CUDA driver.
    "launch__shared_mem_per_block_dynamic",  # Dynamic shared memory size per block, allocated for the kernel.
    "launch__shared_mem_per_block_static",  # Static shared memory size per block, allocated for the kernel.
    "launch__sm_count",  # Number of SMs utilized in the launch.
    "launch__thread_count",  # Total number of threads across all blocks for the kernel launch.
    "launch__waves_per_multiprocessor",  # Number of waves per SM. Partial waves can lead to tail effects where some SMs become idle while others still have pending work to complete. When using green contexts, this metric is scaled with the number of SMs used by the green context.
    "sm__maximum_warps_avg_per_active_cycle",  # Theoretical Active Warps Per SM
    "sm__maximum_warps_per_active_cycle_pct",  # Theoretical Occupancy
    "smsp__maximum_warps_avg_per_active_cycle",  # Theoretical Warps Per Scheduler
    "device__attribute_fb_bus_width",  # Frame buffer bus width.
    "device__attribute_fbp_count",  # Total number of frame buffer partitions.
    "device__attribute_l2s_count",  # Total number of Level 2 cache slices.
    "device__attribute_limits_max_cta_per_sm",  # Maximum number of CTA per SM.
    "device__attribute_max_gpu_frequency_khz",  # Maximum GPU frequency in kilohertz.
    "device__attribute_max_ipc_per_multiprocessor",  # Maximum number of instructions per clock per multiprocessor.
    "device__attribute_max_ipc_per_scheduler",  # Maximum number of instructions per clock per scheduler.
    "device__attribute_max_mem_frequency_khz",  # Peak memory frequency in kilohertz.
    "device__attribute_max_registers_per_thread",  # Maximum number of registers available per thread.
    "device__attribute_max_warps_per_multiprocessor",  # Maximum number of warps per multiprocessor.
    "device__attribute_max_warps_per_scheduler",  # Maximum number of warps per scheduler.
    "device__attribute_num_l2s_per_fbp",  # Number of Level 2 cache slices per frame buffer partition.
    "device__attribute_num_schedulers_per_multiprocessor",  # Number of schedulers per multiprocessor.
    "device__attribute_clock_rate",  # clock rate in kHz
    "device__attribute_memory_clock_rate",  # clock rate in kHz
]


@dataclass
class NCUMetric:
    key: str
    value: Any


@dataclass
class NVTXRegionExtractor:
    """
    name: The name of the column in the resulting dataframe
    extractor: The function that extracts the nvtx region.
        Takes in index and region name, returns a string or None (null)
    """

    name: str
    extractor: Callable[[int, str], str | None]


@dataclass
class NCUAction:
    _ncu_action: Any

    def get_name(self) -> str:
        return self._ncu_action.name(self._ncu_action.NameBase_FUNCTION)

    def get_demangled_name(self) -> str:
        return self._ncu_action.name(self._ncu_action.NameBase_DEMANGLED)

    def get_mangled_name(self) -> str:
        return self._ncu_action.name(self._ncu_action.NameBase_MANGLED)

    def get_nvtx_regions(self):
        nvtx_state = self._ncu_action.nvtx_state()

        if nvtx_state is None:
            return

        for domain_id in nvtx_state.domains():
            domain_info = nvtx_state.domain_by_id(domain_id)
            push_pop = domain_info.push_pop_ranges()
            start_end = domain_info.start_end_ranges()
            if push_pop:
                for x in push_pop:
                    yield x
            if start_end:
                for x in start_end:
                    yield x

    def apply_extractors(
        self, extractors: list[NVTXRegionExtractor]
    ) -> dict[str, str | None]:
        remaining = list(extractors)
        result_dict = {}

        for i, x in enumerate(self.get_nvtx_regions()):
            if not remaining:
                break

            matched = []

            for c in remaining:
                result = c.extractor(i, x)
                if result is not None:
                    result_dict[c.name] = result
                    matched.append(c)

            for c in matched:
                remaining.remove(c)

        for c in remaining:
            result_dict[c.name] = "NA"

        return result_dict

    def __repr__(self) -> str:
        return f"NCUAction({self.get_name()})"

    def get_metrics(self) -> list[NCUMetric]:
        all_metric_names = list(self._ncu_action.metric_names())
        relevant_metric_names = list(
            filter(lambda x: "." in x or x in GENERAL_METRICS, all_metric_names)
        )
        metrics = []

        for name in relevant_metric_names:
            metric_object = self._ncu_action.metric_by_name(name)

            if "regex" in metric_object.name():
                continue
            elif metric_object.name() == "sass__inst_executed_per_opcode":
                num_opcodes = metric_object.num_instances()
                opcodes = metric_object.correlation_ids()
                for i in range(0, num_opcodes):
                    opcode = opcodes.as_string(i)
                    name = f"sass_instruction_opcode_{opcode}.sum"
                    value = metric_object.as_uint64(i)
                    metrics.append(NCUMetric(name, value))
            else:
                name = metric_object.name()
                value = metric_object.value()
                metrics.append(NCUMetric(name, value))

        return metrics


@dataclass
class NCURange:
    _ncu_range: Any

    def get_actions(self) -> list[NCUAction]:
        n_actions = self._ncu_range.num_actions()
        actions = [
            NCUAction(self._ncu_range.action_by_idx(i)) for i in range(n_actions)
        ]
        return actions


class NCUReport:
    _ncu_profile: Any
    name: str

    def __init__(self, profile_file_path: str) -> None:
        self._ncu_profile = ncu_report.load_report(profile_file_path)
        self.name = pathlib.Path(profile_file_path).stem

    def get_ranges(self) -> list[NCURange]:
        n_ranges = self._ncu_profile.num_ranges()
        ranges = [NCURange(self._ncu_profile.range_by_idx(i)) for i in range(n_ranges)]
        return ranges


class Profile:
    profile_file_path: str

    def __init__(self, profile_file_path: str) -> None:
        self.profile_file_path = profile_file_path

    def parse(
        self, nvtx_extractors: list[NVTXRegionExtractor] | None = None
    ) -> pl.DataFrame:
        profile = NCUReport(self.profile_file_path)
        metrics_rows = []

        ranges = profile.get_ranges()
        assert len(ranges) == 1, "I have no clue what multiple ranges are"

        nvtx_fields = None
        for ncu_range in ranges:
            for i, ncu_action in enumerate(ncu_range.get_actions()):
                nvtx_fields = ncu_action.apply_extractors(nvtx_extractors)
                action_name = ncu_action.get_name()
                demangled_name = ncu_action.get_demangled_name()
                for ncu_metric in ncu_action.get_metrics():
                    metrics_rows.append(
                        {
                            "profile_name": profile.name,
                            "kernel_index": i,
                            "kernel_name": action_name,
                            "demangled_name": demangled_name,
                            "metric_name": ncu_metric.key,
                            "metric_value": ncu_metric.value,
                        }
                        | nvtx_fields
                    )

        metrics_df = pl.DataFrame(metrics_rows)

        assert nvtx_fields is not None

        df = metrics_df.pivot(
            on="metric_name",
            index=[
                "profile_name",
                "kernel_index",
                "kernel_name",
                "demangled_name",
            ]
            + list(nvtx_fields.keys()),
            values="metric_value",
            aggregate_function=None,  # Metric names must be unique for the same kernel
        ).fill_null(0)

        return df


def get_operator(_: int, name: str) -> str | None:
    operator_re = re.compile(r"^OPERATOR_\d+_\d+_GPU_[A-Z0-9]+_(.+)$")
    if name.startswith("OPERATOR"):
        m = operator_re.match(name)
        return m.group(1) if m else None
    return None


operator_extractor = NVTXRegionExtractor(name="ncu_operator_type", extractor=get_operator)


def parse_report(path: str) -> pl.DataFrame:
    return Profile(path).parse(nvtx_extractors=[operator_extractor])
