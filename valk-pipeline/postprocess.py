#!/usr/bin/env python3
"""
postprocess.py — datalake -> postprocessed parquet (single source of truth).

This is the metric layer. It reads the raw "one big parquet per table, with
(gpu, sf, query) columns" datalake and emits a postprocessed tree with the SAME
shape (one big parquet per table, coords retained, absolute times) but with all
derived columns computed exactly once. Both the website partitioner and any
future analysis read from here, so there is one definition of every metric and
nothing can drift.

    postprocessed/
      schema.json              (per output table: {col: {description, formula, unit}})
      roofline_peaks.parquet   (one row per gpu; weighted-geomean peaks)
      kernels.parquet          (transformed)
      operators.parquet        (from nsys_operators: rename + select)
      memcpys.parquet          (carried through unchanged)
      memsets.parquet          (")
      overheads.parquet        (")
      sampling_metrics.parquet (")
      queries.parquet          (carried through; plan + timing for the partitioner)
      nsys_operators.parquet   (carried through; node regions for query-plan timing)
      operator_stats.parquet   (carried through; source `operators` table, renamed
                                to avoid clashing with the website `operators` output)

Metrics are declared, not hand-wired: each `Metric` bundles its polars
expression with its documentation, so `schema.json` falls out of the very same
objects the data is built from. Dependency staging is inferred from the
expressions; `validate()` fails loudly on schema drift.

Run:
    python postprocess.py --source /path/to/datalake/processed --out ./postprocessed
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import polars as pl

# --------------------------------------------------------------------------
# Roofline constants (shared with the peak computation below)
# --------------------------------------------------------------------------

SMSP_PER_SM = 4
SECTORS_PER_DRAM_CYCLE = 1
SECTORS_PER_LTS_XBAR_CYCLE = 1
SECTORS_PER_LSU_WRITEBACK = 4  # 128 bytes / 32

# Coordinate columns. Retained on every postprocessed table (even transformed
# ones) so the partitioner can filter by (gpu, sf, query). They are NOT part of
# any table's documented schema; the partitioner drops them per partition.
COORD_COLS = ("gpu", "sf", "query")

NCU_SOURCE = "ncu"
NCU_RF_SOURCE = "ncu-no-clock-control"
NSYS_SOURCE = "nsys"
MAXIMUS_SOURCE = "maximus"

# --------------------------------------------------------------------------
# The DSL
# --------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Metric:
    """One derived output column: its expression plus its documentation.

    The expression may reference raw source columns or the names of other
    `Metric`s; staging is resolved from the expression's root names. `formula`
    is auto-rendered from `expr` when left blank, so the documented formula and
    the executed expression cannot silently disagree.
    """

    name: str
    expr: pl.Expr
    description: str = ""
    formula: str = ""
    unit: str = ""
    source: str = ""
    round_to: int | None = None

    def build(self) -> pl.Expr:
        e = self.expr.round(self.round_to) if self.round_to is not None else self.expr
        return e.alias(self.name)

    def root_names(self) -> list[str]:
        return self.expr.meta.root_names()

    def documented_formula(self) -> str:
        return self.formula or prettify_formula(self.expr)


@dataclass(frozen=True, kw_only=True)
class MetricFamily:
    """Generates a family of `Metric`s from the source schema (for the
    regex-discovered column groups: instruction pipes, stall reasons, warp
    issue-stall latencies)."""

    generate: Callable[[list[str]], list[Metric]]


@dataclass(frozen=True, kw_only=True)
class TableTransform:
    """How one output table is built from one source table.

    `carry_all` copies the source verbatim (used for tables we do not transform
    but still want a schema for). Otherwise the output is exactly
    `passthrough + metrics`, reordered by `order` (names not listed in `order`
    are appended in generation order, which is where the dynamic families land).
    """

    name: str
    source: str
    metrics: tuple[Metric | MetricFamily, ...] = ()
    passthrough: tuple[str, ...] = ()
    order: tuple[str, ...] = ()
    carry_all: bool = False


# --------------------------------------------------------------------------
# DSL engine
# --------------------------------------------------------------------------


def _expand(metrics: tuple[Metric | MetricFamily, ...], source_cols: list[str]) -> list[Metric]:
    out: list[Metric] = []
    for m in metrics:
        out.extend(m.generate(source_cols) if isinstance(m, MetricFamily) else [m])
    return out


def _ordered_outputs(t: TableTransform, metrics: list[Metric]) -> list[str]:
    available = list(t.passthrough) + [m.name for m in metrics]
    head = [c for c in t.order if c in available]
    tail = [c for c in available if c not in t.order]
    return head + tail


def _topo_stages(metrics: list[Metric]) -> list[list[Metric]]:
    """Group metrics into `.with_columns` stages so a metric that references
    another metric is computed in a later stage. Pure-raw metrics (the common
    case) collapse into a single stage."""
    by_name = {m.name: m for m in metrics}
    derived = set(by_name)
    pending: dict[str, set[str]] = {
        m.name: {r for r in m.root_names() if r in derived and r != m.name}
        for m in metrics
    }
    stages: list[list[Metric]] = []
    placed: set[str] = set()
    while pending:
        ready = [n for n, deps in pending.items() if deps <= placed]
        if not ready:
            raise ValueError(f"cyclic metric dependency among {sorted(pending)}")
        stages.append([by_name[n] for n in ready])
        placed |= set(ready)
        for n in ready:
            del pending[n]
    return stages


def apply(lf: pl.LazyFrame, t: TableTransform) -> pl.LazyFrame:
    if t.carry_all:
        return lf
    source_cols = lf.collect_schema().names()
    metrics = _expand(t.metrics, source_cols)
    for stage in _topo_stages(metrics):
        lf = lf.with_columns([m.build() for m in stage])
    outputs = _ordered_outputs(t, metrics)
    # Keep coords for downstream filtering; they are excluded from the schema.
    coords = [c for c in COORD_COLS if c in source_cols and c not in outputs]
    return lf.select(outputs + coords)


def validate(t: TableTransform, source_cols: list[str]) -> None:
    """Fail loudly on schema drift: unknown root columns, duplicate output
    names, or passthrough columns missing from the source."""
    if t.carry_all:
        for p in t.passthrough:
            if p not in source_cols:
                raise ValueError(f"{t.name}: passthrough '{p}' not in source")
        return
    metrics = _expand(t.metrics, source_cols)
    names = [m.name for m in metrics]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"{t.name}: duplicate output columns {dupes}")
    known = set(source_cols) | set(names) | set(t.passthrough)
    for m in metrics:
        missing = [r for r in m.root_names() if r not in known]
        if missing:
            raise ValueError(f"{t.name}.{m.name}: unknown source columns {missing}")
    for p in t.passthrough:
        if p not in source_cols:
            raise ValueError(f"{t.name}: passthrough '{p}' not in source")


def schema_of(t: TableTransform, source_cols: list[str]) -> dict[str, dict]:
    if t.carry_all:
        return {c: {"description": "", "formula": "", "unit": "", "source": ""} for c in source_cols}
    metrics = _expand(t.metrics, source_cols)
    docs: dict[str, dict] = {
        p: {"description": "", "formula": "", "unit": "", "source": ""} for p in t.passthrough
    }
    for m in metrics:
        docs[m.name] = {
            "description": m.description,
            "formula": m.documented_formula(),
            "unit": m.unit,
            "source": m.source,
        }
    return {c: docs[c] for c in _ordered_outputs(t, metrics)}


# --------------------------------------------------------------------------
# Formula prettifier
# --------------------------------------------------------------------------

_COL = re.compile(r'col\("([^"]*)"\)')
_DYN = re.compile(r"dyn (?:int|float): ")
_ROUND = re.compile(r"\.round\(\d+\)")
_ALIAS = re.compile(r'\.alias\("[^"]*"\)')
_SINGLE_PAREN = re.compile(r"\(([\w.]+)\)")


def prettify_formula(expr: pl.Expr) -> str:
    """Render a polars expression as a readable formula string. Light touch:
    drops the polars-specific noise (col(...), dyn int:, .round(), .alias()),
    flattens the wrapping brackets, and collapses single-token parens so
    `[(col("a")) / (col("b"))]` reads as `a / b`. Compound parens are kept."""
    s = str(expr)
    s = _COL.sub(r"\1", s)
    s = _DYN.sub("", s)
    s = _ROUND.sub("", s)
    s = _ALIAS.sub("", s)
    s = s.replace("[", "").replace("]", "")
    prev = None
    while prev != s:
        prev = s
        s = _SINGLE_PAREN.sub(r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------
# Roofline helpers
# --------------------------------------------------------------------------


def _l1_unified(suffix: str = "") -> pl.Expr:
    """Coalesced L1 LSU writeback counter (lg falls back to lgds), for the
    given counter suffix ("", ".per_second", ".peak_sustained")."""
    return pl.coalesce(
        f"l1tex__lsu_writeback_active_mem_lg.sum{suffix}",
        f"l1tex__lsu_writeback_active_mem_lgds.sum{suffix}",
    )


def weighted_geometric_mean(value: str, weight: str) -> pl.Expr:
    """exp( sum(w * ln(value)) / sum(w) ) — for use inside a group_by().agg()."""
    return ((pl.col(weight) * pl.col(value).log()).sum() / pl.col(weight).sum()).exp()


def compute_roofline_peaks(kernels: pl.LazyFrame) -> pl.DataFrame:
    """Per-GPU roofline ceilings, ported from KernelsQuery.roofline: per-kernel
    peak components, collapsed by a weighted geometric mean over the GPU
    (weighted by SM cycles). One row per gpu."""
    WEIGHT = "sm__cycles_elapsed.sum" # TODO Change this to roofline cycles
    return (
        kernels.with_columns(
            (pl.col("sm__cycles_elapsed.sum.per_second_roofline") * SMSP_PER_SM).alias("_peak_ops"),
            (
                pl.col("dram__sectors.sum.peak_sustained_roofline")
                * pl.col("dram__cycles_elapsed.avg.per_second_roofline")
                * SECTORS_PER_DRAM_CYCLE
            ).alias("_peak_dram"),
            (
                pl.col("lts__lts2xbar_cycles_active.sum.peak_sustained_roofline")
                * pl.col("lts__cycles_elapsed.avg.per_second_roofline")
                * SECTORS_PER_LTS_XBAR_CYCLE
            ).alias("_peak_l2"),
            (
                _l1_unified(".peak_sustained_roofline")
                * pl.col("l1tex__cycles_elapsed.avg.per_second_roofline")
                * SECTORS_PER_LSU_WRITEBACK
            ).alias("_peak_l1"),
        )
        .group_by("gpu")
        .agg(
            weighted_geometric_mean("_peak_ops", WEIGHT).alias("peak_ops_per_second"),
            weighted_geometric_mean("_peak_dram", WEIGHT).alias("peak_dram_bw"),
            weighted_geometric_mean("_peak_l2", WEIGHT).alias("peak_l2_bw"),
            weighted_geometric_mean("_peak_l1", WEIGHT).alias("peak_l1_bw"),
        )
        .sort("gpu")
        .collect()
    )


# --------------------------------------------------------------------------
# Dynamic metric families (instruction pipes, stalls, stall latencies)
# --------------------------------------------------------------------------


def _pipe_family() -> MetricFamily:
    pat = re.compile(r"^smsp__inst_executed_pipe.*\.sum$")
    prefix = "smsp__inst_executed_pipe_"

    def gen(cols: list[str]) -> list[Metric]:
        out: list[Metric] = []
        for c in cols:
            if not pat.match(c):
                continue
            x = c.removeprefix(prefix).removesuffix(".sum")
            out.append(
                Metric(
                    name=f"{x}_inst_count",
                    expr=pl.col(c),
                    description=f"Instructions executed on the {x} pipe.",
                    unit="instructions",
                    source=NCU_SOURCE,
                )
            )
            out.append(
                Metric(
                    name=f"{x}_inst_pct",
                    expr=pl.col(c) / pl.col("smsp__inst_executed.sum") * 100,
                    description=f"Share of SM instructions executed on the {x} pipe.",
                    formula=f"{c} / smsp__inst_executed.sum * 100",
                    unit="%",
                    source=NCU_SOURCE,
                )
            )
        return out

    return MetricFamily(generate=gen)


def _latency_family() -> MetricFamily:
    pat = re.compile(r"^smsp__average_warp_latency_issue_stalled_.*\.ratio$")
    prefix = "smsp__average_warp_latency_issue_stalled_"

    def gen(cols: list[str]) -> list[Metric]:
        out: list[Metric] = []
        for c in cols:
            if not pat.match(c):
                continue
            x = c.removeprefix(prefix).removesuffix(".ratio")
            out.append(
                Metric(
                    name=f"{x}_latency_cycles",
                    expr=pl.col(c),
                    description=f"Average warp issue-stall latency attributed to '{x}'.",
                    unit="cycles",
                    source=NCU_SOURCE,
                )
            )
        return out

    return MetricFamily(generate=gen)


def _inst_op_family() -> MetricFamily:
    pat = re.compile(r"^sm__sass_thread_inst_executed_op_(?P<op>.+)_pred_on\.sum$")

    def gen(cols: list[str]) -> list[Metric]:
        out: list[Metric] = []
        for c in cols:
            m = pat.match(c)
            if not m:
                continue
            op = m.group("op")
            out.append(
                Metric(
                    name=f"op_{op}_inst_count",
                    expr=pl.col(c),
                    description=f"Thread-level '{op}' instructions executed (predicate-on).",
                    unit="instructions",
                    source=NCU_SOURCE,
                )
            )
        return out

    return MetricFamily(generate=gen)


def _stall_pct_family() -> MetricFamily:
    pat = re.compile(r"^smsp__warps_issue_stalled_(?P<reason>.*)\.sum$")

    def gen(cols: list[str]) -> list[Metric]:
        out: list[Metric] = []
        for c in cols:
            m = pat.match(c)
            if not m:
                continue
            reason = m.group("reason")
            out.append(
                Metric(
                    name=f"{reason}_stall_pct",
                    expr=pl.col(c) / pl.col("smsp__warps_active.sum") * 100,
                    description=f"Share of active warps stalled on '{reason}'.",
                    formula=f"{c} / smsp__warps_active.sum * 100",
                    unit="%",
                    round_to=2,
                    source=NCU_SOURCE,
                )
            )
        return out

    return MetricFamily(generate=gen)


# --------------------------------------------------------------------------
# Table definitions
# --------------------------------------------------------------------------

KERNELS = TableTransform(
    name="kernels",
    source="kernels",
    order=(
        "operator_id",
        "operator_type",
        "short_name",
        "nsys_time_ms",
        "inst_count",
        "ipc",
        "dram_bytes",
        "dram_bw_pct",
        "l2_bytes",
        "l2_bw_pct",
        "l2_sector_hit_pct",
        "l1_bytes",
        "l1_bw_pct",
        "l1_sector_hit_pct",
        "total_memory_amplification",
        "read_memory_amplification",
        "write_memory_amplification",
        "rf_intensity_dram",
        "rf_intensity_l2",
        "rf_intensity_l1",
        "rf_performance",
        "rf_bandwidth_dram",
        "rf_bandwidth_l2",
        "rf_bandwidth_l1",
        "ncu_cycles",
        "ncu_time_ms",
        "ncu_rf_cycles",
        "ncu_rf_time_ms",
        "start",
        "end",
        "launch_sm_count",
        "launch_thread_count",
        "launch_waves_per_multiprocessor",
        "launch_block_dim_x",
        "launch_block_dim_y",
        "launch_block_dim_z",
        "launch_block_size",
        "launch_grid_dim_x",
        "launch_grid_dim_y",
        "launch_grid_dim_z",
        "launch_grid_size",
        "launch_registers_per_thread",
        "launch_registers_per_thread_allocated",
        "launch_shared_mem_config_size",
        "launch_shared_mem_per_block",
        "launch_shared_mem_per_block_allocated",
        "launch_shared_mem_per_block_driver",
        "launch_shared_mem_per_block_dynamic",
        "launch_shared_mem_per_block_static",
        "long_name",
        "nsys_time_ns",
        "ncu_time_ns",
        "ncu_rf_time_ns",
    ),
    metrics=(
        # --- identity / carried-through (documented) -------------------------
        Metric(
            name="operator_id",
            expr=pl.col("operator_id"),
            description="Identifier of the relational operator this kernel belongs to.",
            source=MAXIMUS_SOURCE,
        ),
        Metric(
            name="operator_type",
            expr=pl.col("operator_type"),
            description="Type of the relational operator (FILTER, HASH_JOIN, GROUP_BY, ...).",
            source=MAXIMUS_SOURCE,
        ),
        Metric(
            name="start",
            expr=pl.col("start"),
            description="Kernel start (made zero-relative to the trace start by the partitioner).",
            unit="ns",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="end",
            expr=pl.col("end"),
            description="Kernel end (made zero-relative to the trace start by the partitioner).",
            unit="ns",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="short_name",
            expr=pl.col("kernel_name"),
            description="Name of the source code function, without template metaprogramming compiler mangling artifacts.",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="long_name",
            expr=pl.col("demangled_kernel_name"),
            description="Demangled kernel name.",
            source=NSYS_SOURCE,
        ),
        # --- scalar metrics --------------------------------------------------
        Metric(
            name="nsys_time_ns",
            expr=pl.col("duration"),
            description="Kernel duration as measured by NSYS.",
            unit="ns",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="nsys_time_ms",
            expr=(pl.col("duration") / 1_000_000),
            description="Kernel duration as measured by NSYS.",
            unit="ms",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="nsys_time_s",
            expr=(pl.col("duration") / 1_000_000_000),
            description="Kernel duration as measured by NSYS.",
            unit="s",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="ncu_cycles",
            expr=pl.col("gpu__cycles_elapsed.sum"),
            description="Kernel duration as measured by NCU.",
            unit="cycles",
            source=NCU_SOURCE,
        ),
        Metric(
            name="ncu_rf_cycles",
            expr=pl.col("gpu__cycles_elapsed.sum_roofline"),
            description="Kernel duration as measured by NCU without clock control.",
            unit="cycles",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="ncu_time_ns",
            expr=(pl.col("gpu__time_duration.sum")),
            description="Kernel duration as measured by NCU.",
            unit="ns",
            source=NCU_SOURCE,
        ),
        Metric(
            name="ncu_time_ms",
            expr=(pl.col("gpu__time_duration.sum") / 1_000_000),
            description="Kernel duration as measured by NCU.",
            unit="ms",
            source=NCU_SOURCE,
        ),
        Metric(
            name="ncu_time_s",
            expr=(pl.col("gpu__time_duration.sum") / 1_000_000_000),
            description="Kernel duration as measured by NCU.",
            unit="s",
            source=NCU_SOURCE,
        ),
        Metric(
            name="ncu_rf_time_ns",
            expr=(pl.col("gpu__time_duration.sum_roofline")),
            description="Kernel duration as measured by NCU.",
            unit="ns",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="ncu_rf_time_ms",
            expr=(pl.col("gpu__time_duration.sum_roofline") / 1_000_000),
            description="Kernel duration as measured by NCU.",
            unit="ms",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="ncu_rf_time_s",
            expr=(pl.col("gpu__time_duration.sum_roofline") / 1_000_000_000),
            description="Kernel duration as measured by NCU.",
            unit="s",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="inst_count",
            expr=pl.col("sm__inst_executed.sum"),
            description="Total instructions executed across the SM.",
            unit="instructions",
            source=NCU_SOURCE,
        ),
        Metric(
            name="ipc",
            expr=pl.col("sm__inst_executed.sum_roofline") / (pl.col("sm__cycles_elapsed.sum.per_second_roofline") * ((pl.col("gpu__time_duration.sum_roofline") / 1_000_000_000))), #TODO fix and directly use sm__cycles_elapsed.sum_roofline
            description="Instructions per cycle.",
            unit="inst/cycle",
            round_to=2,
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="l1_bytes",
            expr=pl.col("l1tex__t_bytes.sum"),
            description="Bytes transferred through L1.",
            unit="bytes",
            source=NCU_SOURCE,
        ),
        Metric(
            name="l1_bw_pct",
            expr=pl.col("l1tex__throughput.sum.pct_of_peak_sustained_elapsed"),
            description="L1 throughput as a percentage of peak sustained.",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="l1_sector_hit_pct",
            expr=pl.col("l1tex__t_sector_hit_rate.ratio") * 100,
            description="L1 sector hit rate.",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="l2_bytes",
            expr=pl.col("lts__t_bytes.sum"),
            description="Bytes transferred through L2.",
            unit="bytes",
            source=NCU_SOURCE,
        ),
        Metric(
            name="l2_bw_pct",
            expr=pl.col("lts__throughput.sum.pct_of_peak_sustained_elapsed"),
            description="L2 throughput as a percentage of peak sustained.",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="l2_sector_hit_pct",
            expr=pl.col("lts__t_sector_hit_rate.ratio") * 100,
            description="L2 sector hit rate.",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="dram_bytes",
            expr=pl.col("dram__bytes.sum"),
            description="Bytes transferred to and from DRAM.",
            unit="bytes",
            source=NCU_SOURCE,
        ),
        Metric(
            name="dram_bw_pct",
            expr=pl.col("dram__throughput.sum.pct_of_peak_sustained_elapsed"),
            description="DRAM throughput as a percentage of peak sustained.",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="total_memory_amplification",
            expr=(
                pl.col("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum")
                + pl.col("l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum")
            )
            / (
                pl.col("smsp__sass_data_bytes_mem_global_op_ld.sum")
                + pl.col("smsp__sass_data_bytes_mem_global_op_st.sum")
            ),
            description="Global-memory bytes moved through L1 vs bytes requested by SASS (load + store).",
            unit="x",
            round_to=3,
            source=NCU_SOURCE,
        ),
        Metric(
            name="read_memory_amplification",
            expr=pl.col("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum")
            / pl.col("smsp__sass_data_bytes_mem_global_op_ld.sum"),
            description="Global load bytes through L1 vs SASS load bytes.",
            unit="x",
            round_to=3,
            source=NCU_SOURCE,
        ),
        Metric(
            name="write_memory_amplification",
            expr=pl.col("l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum")
            / pl.col("smsp__sass_data_bytes_mem_global_op_st.sum"),
            description="Global store bytes through L1 vs SASS store bytes.",
            unit="x",
            round_to=3,
            source=NCU_SOURCE,
        ),
        # --- occupancy
        Metric(
            name="launch_sm_count",
            expr=pl.col("launch__sm_count"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_thread_count",
            expr=pl.col("launch__thread_count"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_waves_per_multiprocessor",
            expr=pl.col("launch__waves_per_multiprocessor"),
            description="",
            round_to=3,
            source=NCU_SOURCE,
        ),
        Metric(
            name="achieved_occupancy_pct",
            expr=pl.col("smsp__warps_active.sum")
            / pl.col("smsp__cycles_active.sum")
            / pl.col("device__attribute_max_warps_per_scheduler")
            * 100,
            description="Achieved occupancy: average resident warps per scheduler "
            "over active cycles, as a share of the hardware maximum "
            "(equivalent to smsp__warps_active.avg.pct_of_peak_sustained_active).",
            formula="smsp__warps_active.sum / smsp__cycles_active.sum / device__attribute_max_warps_per_scheduler * 100",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="theoretical_occupancy_pct",
            expr=pl.col("sm__maximum_warps_per_active_cycle_pct"),
            description="Theoretical occupancy: the occupancy ceiling the launch "
            "configuration allows, as a share of the hardware maximum warps per "
            "SM. Set by the per-thread register count, the per-block shared "
            "memory and the block size / CTA slots — not by how well the warps "
            "are kept resident at run time, which is achieved_occupancy_pct.",
            formula="sm__maximum_warps_per_active_cycle_pct",
            unit="%",
            round_to=2,
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_block_dim_x",
            expr=pl.col("launch__block_dim_x"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_block_dim_y",
            expr=pl.col("launch__block_dim_y"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_block_dim_z",
            expr=pl.col("launch__block_dim_z"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_block_size",
            expr=pl.col("launch__block_size"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_grid_dim_x",
            expr=pl.col("launch__grid_dim_x"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_grid_dim_y",
            expr=pl.col("launch__grid_dim_y"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_grid_dim_z",
            expr=pl.col("launch__grid_dim_z"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_grid_size",
            expr=pl.col("launch__grid_size"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_registers_per_thread",
            expr=pl.col("launch__registers_per_thread"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_registers_per_thread_allocated",
            expr=pl.col("launch__registers_per_thread_allocated"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_config_size",
            expr=pl.col("launch__shared_mem_config_size"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_per_block",
            expr=pl.col("launch__shared_mem_per_block"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_per_block_allocated",
            expr=pl.col("launch__shared_mem_per_block_allocated"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_per_block_driver",
            expr=pl.col("launch__shared_mem_per_block_driver"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_per_block_dynamic",
            expr=pl.col("launch__shared_mem_per_block_dynamic"),
            description="",
            source=NCU_SOURCE,
        ),
        Metric(
            name="launch_shared_mem_per_block_static",
            expr=pl.col("launch__shared_mem_per_block_static"),
            description="",
            source=NCU_SOURCE,
        ),
        # --- roofline: per-kernel intensities, performance, achieved BW ------
        Metric(
            name="rf_intensity_dram",
            expr=pl.col("sm__inst_executed.sum_roofline") / pl.col("dram__sectors.sum_roofline"),
            description="Operational intensity at DRAM (instructions per DRAM sector).",
            formula="sm__inst_executed.sum_roofline / dram__sectors.sum_roofline",
            unit="inst/sector",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_intensity_l2",
            expr=pl.col("sm__inst_executed.sum_roofline")
            / (pl.col("lts__lts2xbar_cycles_active.sum_roofline") * SECTORS_PER_LTS_XBAR_CYCLE),
            description="Operational intensity at L2 (instructions per L2 sector), as NCU sections calculate it.",
            formula="sm__inst_executed.sum_roofline / lts__lts2xbar_cycles_active.sum_roofline",
            unit="inst/sector",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_intensity_l1",
            expr=pl.col("sm__inst_executed.sum_roofline")
            / (_l1_unified() * SECTORS_PER_LSU_WRITEBACK),
            description="Operational intensity at L1 (instructions per L1 sector), as NCU sections calculate it.",
            formula=(
                "sm__inst_executed.sum_roofline / "
                "(coalesce(l1tex__lsu_writeback_active_mem_lg.sum_roofline, "
                "l1tex__lsu_writeback_active_mem_lgds.sum_roofline) * 4)"
            ),
            unit="inst/sector",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_performance",
            expr=pl.col("sm__inst_executed.sum.per_second_roofline"),
            description="Achieved performance (instructions per second).",
            formula="sm__inst_executed.sum.per_second_roofline",
            unit="inst/s",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_bandwidth_dram",
            expr=pl.col("dram__sectors.sum.per_second_roofline"),
            description="Achieved DRAM bandwidth.",
            formula="dram__sectors.sum.per_second_roofline",
            unit="sectors/s",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_bandwidth_l2",
            expr=pl.col("lts__lts2xbar_cycles_active.sum_roofline") / pl.col("gpu__time_duration.sum_roofline")
            * SECTORS_PER_LTS_XBAR_CYCLE,
            description="Achieved L2 bandwidth, as NCU sections calculate it.",
            formula="lts__lts2xbar_cycles_active.sum.per_second_roofline",
            unit="sectors/s",
            source=NCU_RF_SOURCE,
        ),
        Metric(
            name="rf_bandwidth_l1",
            expr=_l1_unified("_roofline") / pl.col("gpu__time_duration.sum_roofline") * SECTORS_PER_LSU_WRITEBACK,
            description="Achieved L1 bandwidth, as NCU sections calculate it.",
            formula=(
                "coalesce(l1tex__lsu_writeback_active_mem_lg.sum.per_second_roofline, "
                "l1tex__lsu_writeback_active_mem_lgds.sum.per_second_roofline) * 4"
            ),
            unit="sectors/s",
            source=NCU_RF_SOURCE,
        ),
        # --- dynamic families ------------------------------------------------
        _stall_pct_family(),
        _pipe_family(),
        _latency_family(),
        _inst_op_family(),
    ),
)

OPERATORS = TableTransform(
    name="operators",
    source="nsys_operators",
    order=("type", "start", "end", "operator_id", "node_id"),
    metrics=(
        Metric(
            name="type",
            expr=pl.col("operator_type"),
            description="Relational operator type (FILTER, HASH_JOIN, GROUP_BY, ...).",
            source=MAXIMUS_SOURCE,
        ),
        Metric(
            name="start",
            expr=pl.col("start"),
            description="Operator start time (made zero-relative by the partitioner).",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="end",
            expr=pl.col("end"),
            description="Operator end time (made zero-relative by the partitioner).",
            source=NSYS_SOURCE,
        ),
        Metric(
            name="operator_id",
            expr=pl.col("operator_id"),
            description="Operator identifier (links kernels to operators).",
            source=MAXIMUS_SOURCE,
        ),
        Metric(
            name="node_id",
            expr=pl.col("node_id"),
            description="Query-plan node identifier (links operators to plan nodes).",
            source=MAXIMUS_SOURCE,
        ),
    ),
)

# Tables we transform and document (the website's base output tables).
BASE_TRANSFORMS: tuple[TableTransform, ...] = (
    KERNELS,
    OPERATORS,
    TableTransform(name="memcpys", source="memcpys", carry_all=True),
    TableTransform(name="memsets", source="memsets", carry_all=True),
    TableTransform(name="overheads", source="overheads", carry_all=True),
    TableTransform(name="sampling_metrics", source="sampling_metrics", carry_all=True),
)

# Tables copied verbatim for the partitioner's query-plan / timing needs.
# Maps source table name -> output file name. The source `operators` (per-port
# stats) is renamed to `operator_stats` so it does not collide with the website
# `operators` output assembled from nsys_operators above.
COPY_TABLES: dict[str, str] = {
    "queries": "queries",
    "nsys_operators": "nsys_operators",
    "operators": "operator_stats",
    "system": "system",
}


# --------------------------------------------------------------------------
# IO helpers
# --------------------------------------------------------------------------


def _source_path(root: str, table: str) -> str:
    return os.path.join(root, f"{table}.parquet")


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Valk postprocessing: datalake -> postprocessed parquet."
    )
    ap.add_argument(
        "--source", required=True, help="Source datalake root (<table>.parquet files)."
    )
    ap.add_argument(
        "--out", default="./postprocessed", help="Output root (default ./postprocessed)."
    )
    args = ap.parse_args(argv)

    source_root = args.source
    out_root = args.out

    if not os.path.isdir(source_root):
        print(f"ERROR: --source is not a directory: {source_root}", file=sys.stderr)
        return 2
    os.makedirs(out_root, exist_ok=True)

    schema: dict[str, dict] = {}

    # Base output tables (transformed or carried through, all documented).
    for t in BASE_TRANSFORMS:
        src = _source_path(source_root, t.source)
        if not os.path.exists(src):
            print(f"ERROR: source table not found: {src}", file=sys.stderr)
            return 1
        dst = _source_path(out_root, t.name)

        if t.carry_all:
            shutil.copyfile(src, dst)
            cols = list(pl.read_parquet_schema(src).keys())
        else:
            lf = pl.scan_parquet(src)
            cols = lf.collect_schema().names()
            validate(t, cols)
            # Whole-table collect: this is a monthly batch, not a hot path.
            apply(lf, t).collect().write_parquet(dst)

        schema[t.name] = schema_of(t, cols)
        print(f"  [ok] {t.name:<16} <- {t.source}.parquet ({len(schema[t.name])} cols)")

    # Plan/timing support tables, copied verbatim (no schema).
    for src_table, out_name in COPY_TABLES.items():
        src = _source_path(source_root, src_table)
        if not os.path.exists(src):
            print(f"ERROR: source table not found: {src}", file=sys.stderr)
            return 1
        shutil.copyfile(src, _source_path(out_root, out_name))
        print(f"  [copy] {out_name:<16} <- {src_table}.parquet")

    # Per-GPU roofline peaks.
    peaks = compute_roofline_peaks(pl.scan_parquet(_source_path(source_root, "kernels")))
    peaks.write_parquet(os.path.join(out_root, "roofline_peaks.parquet"))
    print(f"  [ok] roofline_peaks   ({peaks.height} gpus)")

    # Schema (becomes the website columns.json downstream).
    _write_json(os.path.join(out_root, "schema.json"), schema)
    total_cols = sum(len(v) for v in schema.values())
    print(f"\nDone. Postprocessed tree at {out_root} ({total_cols} documented columns).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
