#!/usr/bin/env python3

import os
import sys
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import polars as pl
import grapher
import paper_data

import numpy as np

DEFAULT_GRAPH_TYPE = grapher.GraphType.PDF
DEFAULT_GPUS = ["l4", "gh200"]


# --- Breakdown-table knobs (edit these) -------------------------------------
# Raw short_name -> display name for the kernel breakdown. Names not present here
# are shown unchanged, so only fill in the ones you want abbreviated / renamed.
KERNEL_SHORT_NAME_MAP: dict[str, str] = {
    # "very_long_raw_kernel_short_name": "ShortLabel",
}

_WIDE_STYLE_AND_FIT = grapher.LatexStyle(full_width=True, fit_width=True)
_WIDE_STYLE = grapher.LatexStyle(full_width=True, fit_width=False)


def output_table(
    table: grapher.Table,
    file: str,
    args: argparse.Namespace,
    style: grapher.LatexStyle | None = None,
) -> None:
    latex = "% This table is generated with a script, any manual edits might be overwritten.\n" + table.to_latex(style) + "\n"

    if args.stdout:
        print(latex)
    else:
        path = os.path.join(args.output_dir, "tables", file)
        with open(path, "w") as f:
            f.write(latex)

        print(f"Wrote table to {path}")


def directory_exists(path: str) -> bool:
    return Path(path).is_dir()


def _fmt_thousands(v: float, decimals: int) -> str:
    return f"{v:,.{decimals}f}".replace(",", "{,}")


def _fmt_ratio(v: float) -> str:
    return rf"\textbf{{{v:.1f}$\times$}}"


_ALL_DATASETS: list[tuple[str, str, Callable[[int], str]]] = [
    ("tpch", "TPC-H", lambda sf: f"SF{sf}"),
    ("ssb", "SSB", lambda sf: f"SF{sf}"),
    ("clickbench", "ClickBench", lambda sf: ""),
    ("h2o", "H2O", lambda sf: f"{sf // 1_000_000}M"),
]


def headline_dataset_scales(args: argparse.Namespace) -> list[tuple[str, int | None]]:
    return [
        (dataset, paper_data.get_highest_common_sf(args.input_dir, dataset, DEFAULT_GPUS))
        for dataset, _, _ in _ALL_DATASETS
    ]


def dataset_scale_selection(dataset_scales: list[tuple[str, int | None]]) -> pl.Expr:
    return pl.any_horizontal(
        [
            (pl.col("dataset") == dataset) & pl.col("sf").eq_missing(sf)
            for dataset, sf in dataset_scales
        ]
    )


def all_common_dataset_scales(args: argparse.Namespace) -> list[tuple[str, int | None]]:
    return [
        (dataset, sf)
        for dataset, _, _ in _ALL_DATASETS
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS)
    ]


def speedup_table(args: argparse.Namespace) -> None:
    base_gpu = DEFAULT_GPUS[0]
    target_gpu = DEFAULT_GPUS[-1]

    rooflines = paper_data.load_rooflines(args.input_dir)
    base_rf = rooflines[base_gpu]
    target_rf = rooflines[target_gpu]

    # Both peaks come from paper_data.get_gpu_rooflines, in the
    # same units as the hardware table: this table's first two rows are that
    # table's last two, so they must not disagree.

    kernel_ms = paper_data.get_kernel_time_by_dataset(args.input_dir).collect()
    ms = {
        (row["gpu"], row["dataset"], row["sf"]): row["ms"]
        for row in kernel_ms.iter_rows(named=True)
    }

    na = "-"

    rows: list[tuple[str, float | None, float | None, int, bool, str]] = [
        (
            r"Instr.\ throughput (G inst./s)",
            base_rf.ops_gips,
            target_rf.ops_gips,
            0,
            True,
            "peaks",
        ),
        (
            r"Mem. bandwidth (GB/s)",
            base_rf.bw_gb_s,
            target_rf.bw_gb_s,
            0,
            True,
            "peaks",
        ),
    ]
    # Every scale either GPU completed, so a scale only one of them reached
    # still gets a row, with a dash in the other column.
    scales_by_dataset = {
        dataset: sorted(
            kernel_ms.filter(
                (pl.col("dataset") == dataset)
                & pl.col("gpu").is_in([base_gpu, target_gpu])
            )["sf"]
            .unique()
            .to_list(),
            key=lambda sf: (sf is None, sf),
        )
        for dataset, _, _ in _ALL_DATASETS
    }
    for dataset, display, label_fn in _ALL_DATASETS:
        for scale in scales_by_dataset[dataset]:
            label = label_fn(scale) if scale is not None else ""
            row_label = rf"{display} {label} $\sum$ kernel (ms)" if label else rf"{display} $\sum$ kernel (ms)"
            rows.append(
                (
                    row_label,
                    ms.get((base_gpu, dataset, scale)),
                    ms.get((target_gpu, dataset, scale)),
                    0,
                    False,
                    dataset,
                )
            )

    def fmt_ms(value: float | None, decimals: int) -> str:
        return na if value is None else _fmt_thousands(value, decimals)

    def fmt_ratio_cell(
        base: float | None, target: float | None, higher_better: bool
    ) -> str:
        if base is None or target is None:
            return na
        return _fmt_ratio(target / base if higher_better else base / target)

    df = pl.DataFrame(
        {
            "metric": [label for label, *_ in rows],
            base_gpu: [
                fmt_ms(base, decimals) for _, base, _, decimals, _, _ in rows
            ],
            target_gpu: [
                fmt_ms(target, decimals) for _, _, target, decimals, _, _ in rows
            ],
            "ratio": [
                fmt_ratio_cell(base, target, higher_better)
                for _, base, target, _, higher_better, _ in rows
            ],
        }
    )

    t = (
        grapher.Table.from_polars(df)
        .header(
            {
                "metric": "",
                base_gpu: base_gpu.upper(),
                target_gpu: target_gpu.upper(),
                "ratio": "Ratio",
            }
        )
        .raw(["metric", base_gpu, target_gpu, "ratio"])
        .align({base_gpu: "r", target_gpu: "r", "ratio": "r"})
    )
    sections = [section for *_, section in rows]
    for i in range(len(sections) - 1):
        if sections[i] != sections[i + 1]:
            t = t.midrule_after(i)

    output_table(t, "speedup.tex", args)


# Warp schedulers per SM (both Ada L4 and Hopper GH200 issue up to one
# instruction per scheduler per cycle), used for the peak issue-rate row and
# the front-page trend figure. Defined in paper_data, which also builds the
# roofline compute ceiling from it.
_WARP_SCHEDULERS_PER_SM = paper_data.WARP_SCHEDULERS_PER_SM


@dataclass(frozen=True)
class GPUGeneration:
    name: str
    sm_count: int
    max_clock_mhz: int
    dram_bw_gb_s: int
    # NVIDIA has not published a clock for this part; the H200 clock is assumed
    # (clocks have been near-flat since the A100, so the trend is insensitive
    # to this). Not drawn in the figure — mention it in the caption instead.
    clock_assumed: bool = False

    @property
    def instr_throughput_gips(self) -> float:
        return _WARP_SCHEDULERS_PER_SM * self.sm_count * self.max_clock_mhz / 1e3


# The clock the unreleased parts borrow (see GPUGeneration.clock_assumed).
_H200_CLOCK_MHZ = 1785

_GPU_TREND = [
    GPUGeneration("P100", sm_count=56, max_clock_mhz=1329, dram_bw_gb_s=732),
    GPUGeneration("V100", sm_count=80, max_clock_mhz=1380, dram_bw_gb_s=897),
    GPUGeneration("A100", sm_count=108, max_clock_mhz=1410, dram_bw_gb_s=1940),
    GPUGeneration("H100", sm_count=132, max_clock_mhz=1785, dram_bw_gb_s=3940),
    GPUGeneration("H200", sm_count=132, max_clock_mhz=_H200_CLOCK_MHZ, dram_bw_gb_s=4890),
    GPUGeneration(
        "B200",
        sm_count=148,
        max_clock_mhz=_H200_CLOCK_MHZ,
        dram_bw_gb_s=8000,
        clock_assumed=True,
    ),
    GPUGeneration(
        "Rubin",
        sm_count=224,
        max_clock_mhz=_H200_CLOCK_MHZ,
        dram_bw_gb_s=22000,
        clock_assumed=True,
    ),
]


def gpu_trend_plot(args: argparse.Namespace) -> None:
    base = _GPU_TREND[0]
    names = [g.name for g in _GPU_TREND]
    instr = [g.instr_throughput_gips / base.instr_throughput_gips for g in _GPU_TREND]
    dram = [g.dram_bw_gb_s / base.dram_bw_gb_s for g in _GPU_TREND]
    # One equally-spaced slot per generation; the tick labels carry the names.
    pos = list(range(len(_GPU_TREND)))

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename="gpu_trend",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=1,
        figsize=(3.0, 1.3),
    )
    ax = next(gd.iter_axes())

    def series(label: str, values: list[float]) -> grapher.XYData:
        return grapher.XYData(
            source=pl.DataFrame({"pos": pos, "v": values}),
            x_col="pos",
            y_col="v",
            label=label,
        )

    y_top = max(dram) * 1.9
    ax_def = grapher.GraphAxDefinition(
        ax=ax,
        y_axis_title="Relative to P100",
        y_axis_title_fontsize=8,
        y_scale="log2",
        y_limits=(0.8, y_top),
        y_ticks=[t for t in [1, 2, 4, 8, 16, 32] if t < y_top],
        x_limits=(-0.5, len(pos) - 1 + 0.5),
        x_ticks=names,
        show_y_ticker_lines=True,
        show_legend=grapher.LegendDefinition(loc="upper left", fontsize=7),
    ).draw_as_line(
        # Green = DRAM bandwidth, red = instruction throughput (pair is
        # CVD-safe: worst-case protan dE 15.5 on the light surface).
        [series("Mem. bandwidth", dram), series("Instr. throughput", instr)],
        marker="o",
        colors=[_C_AQUA, _C_RED],
        linewidths=1.5,
    )
    # Seven name ticks don't fit at the default tick-label size.
    ax.tick_params(axis="x", labelsize=7)

    # Growth factor above the last point of each line, in the series color.
    for values, color in [(dram, _C_AQUA), (instr, _C_RED)]:
        ax_def.draw_text(
            f"$\\mathbf{{{values[-1]:.1f}\\times}}$",
            len(pos) - 1,
            values[-1] * 1.18,
            color=color,
            fontsize=8,
            ha="center",
            va="bottom",
        )

    gd.process()


def hardware_table(args: argparse.Namespace) -> None:
    base_gpu = DEFAULT_GPUS[0]
    target_gpu = DEFAULT_GPUS[-1]

    sysdf = paper_data.get_system(args.input_dir).collect()
    # system.parquet keys GPUs by full name in `gpu`; `id` holds the short code
    # (l4 / gh200) used everywhere else.
    sysrow = {row["id"]: row for row in sysdf.iter_rows(named=True)}
    clocks = {
        row["gpu"]: row
        for row in paper_data.get_sm_clock(args.input_dir, DEFAULT_GPUS)
        .collect()
        .iter_rows(named=True)
    }

    f_int = lambda v: _fmt_thousands(v, 0)
    f1 = lambda v: _fmt_thousands(v, 1)
    f2 = lambda v: _fmt_thousands(v, 2)

    def sys_metric(fn):
        return lambda g: fn(sysrow[g])

    def sm_clock_ghz(g) -> float:
        return clocks[g]["clock_mean_hz"] / 1e9

    # Compute ceiling, DRAM bandwidth and ridge: the one roofline definition of
    # paper_data, so these rows agree with the comparison figure and with every
    # kernel's memory/compute classification. The SM clock row above is read
    # back out of this same ceiling, so the two cannot drift apart.
    peaks = paper_data.load_rooflines(args.input_dir)

    def sm_clock_cell(g) -> str:
        return rf"${sm_clock_ghz(g):.2f}$"

    specs: list[tuple[str, str, object, object, object]] = [
        # -- compute structure & clocks -------------------------------------
        (
            "memory",
            "Memory capacity (GiB)",
            sys_metric(lambda s: s["dram_size_b"] / (1024 * 1024 * 1024)),
            f_int,
            None,
        ),
        (
            "memory",
            "L2 cache (MiB)",
            sys_metric(lambda s: s["l2_size_b"] / 1024**2),
            f_int,
            None,
        ),
        (
            "memory",
            "L1 cache / SM (KiB)",
            sys_metric(lambda s: s["l1_size_b"] / 1024),
            f_int,
            None,
        ),
        ("compute", "SM count", sys_metric(lambda s: s["sm_count"]), f_int, None),
        ("compute", "SMSP per SM", sys_metric(lambda s: _WARP_SCHEDULERS_PER_SM), f_int, None),
        ("compute", "Threads per SM", sys_metric(lambda s: s["max_warps_per_sm"] * 32), f_int, None),
        (
            "compute",
            "Base clock (GHz)",
            sys_metric(lambda s: s["nvidia_smi_base_clock_rate_hz"] / 1e9),
            f2,
            None,
        ),
        (
            "compute",
            "Boost clock (GHz)",
            sys_metric(lambda s: s["nvidia_smi_boost_clock_rate_hz"] / 1e9),
            f2,
            None,
        ),
        (
            "compute",
            "Measured SM clock (GHz)",
            sm_clock_ghz,
            f2,
            sm_clock_cell,
        ),
        (
            "bandwidth",
            r"\makecell[l]{Instr.\ throughput (G inst./s)}",
            lambda g: peaks[g].ops_gips,
            f_int,
            None,
        ),
        # -- bandwidth & balance -------------------------------------------
        (
            "bandwidth",
            "Memory bandwidth (GB/s)",
            lambda g: peaks[g].bw_gb_s,
            f_int,
            None,
        ),
        (
            "bandwidth",
            r"Roofline ridge (inst./sector)",
            lambda g: peaks[g].ridge,
            f1,
            None,
        ),
        # -- memory capacity ------------------------------------------------
    ]

    def fmt_ratio(v: float) -> str:
        # Two decimals here only; the speedup table's shared _fmt_ratio stays at one.
        return rf"{v:.2f}$\times$"

    labels, base_cells, target_cells, ratio_cells = [], [], [], []
    sections = []
    for section, label, value_fn, formatter, cell_override in specs:
        base_v = float(value_fn(base_gpu))
        target_v = float(value_fn(target_gpu))
        labels.append(label)
        if cell_override is not None:
            base_cells.append(cell_override(base_gpu))
            target_cells.append(cell_override(target_gpu))
        else:
            base_cells.append(formatter(base_v))
            target_cells.append(formatter(target_v))
        ratio_cells.append(fmt_ratio(target_v / base_v) if base_v else "-")
        sections.append(section)

    df = pl.DataFrame(
        {
            "metric": labels,
            base_gpu: base_cells,
            target_gpu: target_cells,
            "ratio": ratio_cells,
        }
    )

    t = (
        grapher.Table.from_polars(df)
        .header(
            {
                "metric": "",
                base_gpu: base_gpu.upper(),
                target_gpu: target_gpu.upper(),
                "ratio": "Ratio",
            }
        )
        .raw(["metric", base_gpu, target_gpu, "ratio"])
        .align({base_gpu: "r", target_gpu: "r", "ratio": "r"})
    )
    # midrule after the last row of each section but the last
    for i in range(len(sections) - 1):
        if sections[i] != sections[i + 1]:
            t = t.midrule_after(i)

    output_table(t, "hardware.tex", args)#, style=_WIDE_STYLE_AND_FIT)


def saturation_breakdown_plot(args: argparse.Namespace) -> None:
    for dataset, display, _ in _ALL_DATASETS:
        sfs = [
            sf
            for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS)
            if sf is not None
        ]
        if len(sfs) < 2:
            continue  # nothing to sweep (e.g. ClickBench has no sf)

        df = (
            paper_data.get_kernels(args.input_dir)
            .filter(pl.col("dataset") == dataset)
            .filter(pl.col("gpu").is_in(DEFAULT_GPUS) & pl.col("sf").is_in(sfs))
            .group_by("gpu", "sf")
            .agg(
                (
                    pl.col(paper_data.KERNEL_TIME_COL)
                    .filter(pl.col("launch_waves_per_multiprocessor") < 1)
                    .sum()
                    / pl.col(paper_data.KERNEL_TIME_COL).sum()
                ).alias("frac_time_low_saturation"),
            )
            .sort("gpu", "sf")
            .collect()
        )

        gd = grapher.GraphDefinition(
            sink=grapher.GraphSink(
                filename=f"kernel_saturation-{dataset}",
                graph_type=DEFAULT_GRAPH_TYPE,
                out_dir=os.path.join(args.output_dir, "figures"),
                dpi=300,
            ),
            n=1,
            figsize=(3.0, 1.6),
        )
        ax = next(gd.iter_axes())

        def series(gpu: str) -> grapher.XYData:
            return grapher.XYData(
                source=df.filter(pl.col("gpu") == gpu),
                x_col="sf",
                y_col="frac_time_low_saturation",
                label=gpu.upper(),
            )

        grapher.GraphAxDefinition(
            ax=ax,
            x_axis_title=f"{display} scale factor",
            y_axis_title="% of Time",
            x_axis_title_fontsize=8,
            y_axis_title_fontsize=8,
            x_scale="log",
            x_ticks=sfs,
            y_limits=(0, 0.6),
            show_y_ticker_lines=True,
            show_y_axis_as_percentages=True,
            show_legend=grapher.LegendDefinition(loc="upper right", fontsize=7),
        ).draw_as_line(
            [series(gpu) for gpu in DEFAULT_GPUS],
            marker="o",
            colors=[_ROOFLINE_GPU_COLORS[gpu] for gpu in DEFAULT_GPUS],
            linewidths=1.5,
        )

        ax.tick_params(axis="both", labelsize=7)

        gd.process()


# Line colour per GPU in the roofline comparison figure. Violet/red rather than
# the palette's blue and green, which carry the "memory" and "L2" meanings in
# the latency figures; the pair separates by both hue and lightness, so it
# survives every CVD type and a greyscale print.
_ROOFLINE_GPU_COLORS = {"l4": "#4a3aa7", "gh200": "#e34948"}


def roofline_comparison_plot(args: argparse.Namespace) -> None:
    peaks = paper_data.load_rooflines(args.input_dir)

    ridges = [p.ridge for p in peaks.values()]
    # A decade of room either side of the ridge points, so both diagonals and
    # both ceilings are long enough to carry a label.
    x_limits = (min(ridges) / 10, max(ridges) * 10)
    y_limits = (
        min(p.bw * x_limits[0] for p in peaks.values()) / 1.6,
        max(p.ops for p in peaks.values()) * 2.0,
    )

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename="roofline_comparison",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=1,
        figsize=(2.1, 1.8),
    )
    ax = next(gd.iter_axes())

    def roofline_series(gpu: str) -> grapher.XYData:
        peak = peaks[gpu]
        xs = [x_limits[0], peak.ridge, x_limits[1]]
        ys = [peak.bw * x_limits[0], peak.ops, peak.ops]
        return grapher.XYData(
            source=pl.DataFrame({"x": xs, "y": ys}),
            x_col="x",
            y_col="y",
            label=gpu.upper(),
        )

    ax_def = grapher.GraphAxDefinition(
        ax=ax,
        x_axis_title="Instruction intensity (inst. / DRAM sector)",
        y_axis_title="Performance (inst. / s)",
        x_axis_title_fontsize=7,
        y_axis_title_fontsize=7,
        x_scale="log",
        y_scale="log",
        x_limits=x_limits,
        y_limits=y_limits,
    ).draw_as_line(
        [roofline_series(gpu) for gpu in DEFAULT_GPUS],
        colors=[_ROOFLINE_GPU_COLORS[gpu] for gpu in DEFAULT_GPUS],
        linewidths=1.5,
    )
    ax.tick_params(labelsize=7)

    # Label angles are read off the drawn axes, so they follow the diagonals
    # whatever the final aspect ratio is.
    gd.fig.canvas.draw()

    def data_angle(x0: float, y0: float, x1: float, y1: float) -> float:
        d0 = ax.transData.transform((x0, y0))
        d1 = ax.transData.transform((x1, y1))
        return float(np.degrees(np.arctan2(d1[1] - d0[1], d1[0] - d0[0])))

    for gpu in DEFAULT_GPUS:
        peak = peaks[gpu]
        color = _ROOFLINE_GPU_COLORS[gpu]

        # Bandwidth: on the diagonal, rotated with it. Placed on the stretch
        # between this GPU's ridge and the next ridge below it, which is the
        # part of the diagonal no other GPU's ridge line crosses.
        lower_ridges = [r for r in ridges if r < peak.ridge] + [x_limits[0]]
        mid_x = (max(lower_ridges) * peak.ridge) ** 0.5
        ax_def.draw_text(
            f"{peak.bw_gb_s:,.0f} GB/s",
            mid_x,
            peak.bw * mid_x * 1.12,
            color=color,
            fontsize=6,
            ha="center",
            va="bottom",
        )
        ax.texts[-1].set_rotation(
            data_angle(
                peak.ridge * 0.1,
                peak.bw * peak.ridge * 0.1,
                peak.ridge * 0.5,
                peak.bw * peak.ridge * 0.5,
            )
        )
        ax.texts[-1].set_rotation_mode("anchor")

        # Instruction throughput: above the flat ceiling, at its right end, with
        # the GPU name so the figure needs no legend.
        ax_def.draw_text(
            f"$\\mathbf{{{gpu.upper()}}}$: {peak.ops_gips:,.0f} G inst./s",
            x_limits[1] / 1.3,
            peak.ops * 1.15,
            color=color,
            fontsize=6,
            ha="right",
            va="bottom",
        )

        # Ridge: dashed vertical from the axis up to the ceiling, labelled along
        # the line so the number sits next to what it marks.
        ax.plot(
            [peak.ridge, peak.ridge],
            [y_limits[0], peak.ops],
            color=color,
            linestyle="--",
            linewidth=0.7,
            alpha=0.7,
        )
        ax_def.draw_text(
            f"ridge {peak.ridge:.1f}\ninst./sector",
            peak.ridge / 1.55,
            y_limits[0] * 1.15,
            color=color,
            fontsize=6,
            ha="left",
            va="center",
            box=False,  # the label crosses the other GPU's diagonal
            box_alpha=0.85,
            box_style="round,pad=0.05",
        )
        ax.texts[-1].set_rotation(90)
        ax.texts[-1].set_rotation_mode("anchor")

    gd.process()


def roofline_heatmap(args: argparse.Namespace) -> None:
    rooflines = paper_data.load_rooflines(args.input_dir)

    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            suffix = dataset if sf is None else f"{dataset}-{sf}"
            df = (
                paper_data.get_kernels(args.input_dir)
                .filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("gpu").is_in(DEFAULT_GPUS))
                    & pl.col("sf").eq_missing(sf)
                    # A kernel with zero DRAM traffic has rf_intensity_dram =
                    # ops/0 = inf, which breaks the hexbin colorbar's norm.
                    & pl.col("rf_intensity_dram").is_finite()
                    & pl.col("rf_performance").is_finite()
                )
                .select(
                    "gpu",
                    paper_data.KERNEL_TIME_COL,
                    "rf_performance",
                    "rf_intensity_dram",
                    "rf_bound_type",
                )
                .collect()
            )

            gd = grapher.GraphDefinition(
                sink=grapher.GraphSink(
                    filename=f"roofline_heatmap-{suffix}",
                    graph_type=grapher.GraphType.PDF,
                    out_dir=os.path.join(args.output_dir, "figures"),
                    dpi=300,
                ),
                n=len(DEFAULT_GPUS),
                cols=len(DEFAULT_GPUS),
                figsize=(2.0, 2.0),
                x_axis_title="Instruction Intensity (Inst. / DRAM Sector)",
            )
            axes = list(gd.iter_axes())

            hexbins = []
            for i, gpu in enumerate(DEFAULT_GPUS):
                gpu_df = df.filter(pl.col("gpu") == gpu)
                roofline = rooflines[gpu]

                # Share of kernel time (nsys_time_s) that is memory- vs compute-bound.
                mem_pct = (
                    gpu_df.filter(pl.col("rf_bound_type") == "memory")[
                        paper_data.KERNEL_TIME_COL
                    ].sum()
                    / gpu_df[paper_data.KERNEL_TIME_COL].sum()
                    * 100
                )
                com_pct = 100 - mem_pct

                ax_def = grapher.GraphAxDefinition(
                    ax=axes[i],
                    title=gpu.upper(),
                    y_axis_title="Performance (Inst. / s)" if i == 0 else None,
                    x_scale="log",
                    y_scale="log",
                    x_limits=(0.8, 10**4),
                    y_limits=(10**7, 10**12 * 1.4),
                    show_y_labels=i == 0,
                ).draw_heatmap_roofline(
                    grapher.XYData(gpu_df, "rf_intensity_dram", "rf_performance", gpu),
                    peak_operations_per_second=roofline.ops,
                    peak_dram_bandwidth=roofline.bw,
                    weight_col=paper_data.KERNEL_TIME_COL,
                    cmap="Blues",
                    gridsize=40,
                    colorbar=False,
                ).draw_text(
                    f"Mem. bound: $\\mathbf{{{mem_pct:.0f}\\%}}$",
                    0.03, 0.12, coords="axes", ha="left", va="bottom", fontsize=6, box=True,
                ).draw_text(
                    f"Com. bound: $\\mathbf{{{com_pct:.0f}\\%}}$",
                    0.03, 0.02, coords="axes", ha="left", va="bottom", fontsize=6, box=True,
                )
                hexbins.append(ax_def.last_hexbin)

            # One colour scale over both panels, so a bin's shade means the
            # same time on either GPU, and one colorbar spanning them.
            vmin = min(float(hb.get_array().min()) for hb in hexbins)
            vmax = max(float(hb.get_array().max()) for hb in hexbins)
            for hb in hexbins:
                hb.set_clim(vmin, vmax)
            cb = gd.fig.colorbar(hexbins[-1], ax=axes, pad=0.02, fraction=0.046)
            cb.set_label("time per bin", fontsize=6)
            cb.ax.tick_params(labelsize=6)

            gd.process()


# ========================================
# Latency-boundedness figures
# ========================================

# Shared categorical palette of the latency figures (Okabe–Ito-derived,
# validated CVD-safe; blue is "memory" across figures so they cross-reference).
_C_BLUE = "#0072B2"
_C_AQUA = "#009E73"
_C_YELLOW = "#E69F00"
_C_PURPLE = "#CC79A7"
_C_VIOLET = "#4a3aa7"
_C_RED = "#e34948"
_C_GRAY = "#9a9891"

# (column, display label, color) per throughput resource of the exceedance
# figure. issue_pct is derived: IPC / warp schedulers, in percent. max_util is
# the per-kernel maximum over the four resources — its curve rules out kernels
# each saturating a *different* resource ("every kernel maxes something").
_EXCEEDANCE_RESOURCES = [
    ("dram_bw_pct", "Memory BW", _C_BLUE),
    ("l2_bw_pct", "L2 BW", _C_AQUA),
    ("l1_bw_pct", "L1 BW", _C_YELLOW),
    ("issue_pct", "Instruction throughput", _C_PURPLE),
    ("max_util", "Max of all", "#0b0b0b"),
]

# Threshold marked in the figure and quoted in the caption/text; also the
# congestion cut of the stall-breakdown memory-latency split.
_EXCEEDANCE_GUIDE_PCT = 75.0

# Guides of the hit-ratio and occupancy panels. Neither metric has a
# "saturated" level the way a bandwidth does, so they get a pair of read-off
# marks instead: a middling and a healthy value, the latter shared with the
# saturation figure's guide so the three figures are read on the same x cuts.
_EXCEEDANCE_GUIDE_PCTS = (50.0, _EXCEEDANCE_GUIDE_PCT)

# Shared tick positions of both exceedance axes; the quartile marks let a
# reader place the guides and read a curve off without counting.
_EXCEEDANCE_TICKS = [0, 25, 50, 75, 100]


def _draw_exceedance_guides(
    ax_def: "grapher.GraphAxDefinition",
    share_at: "Callable[[float], float]",
    guides: tuple[float, ...] = _EXCEEDANCE_GUIDE_PCTS,
    below_left: bool = False,
) -> "grapher.GraphAxDefinition":
    placed: list[float] = []
    for guide in sorted(guides, reverse=True):
        share = share_at(guide)
        ax_def.draw_vertical_line(
            guide, color="#888888", linestyle="--", linewidth=0.8
        )
        # Keep the label inside the panel when the curve reads near zero.
        y = max(share - 3, 8) if below_left else share + 3
        while any(abs(y - p) < 9 for p in placed):
            y += -9 if below_left else 9
        placed.append(y)
        ax_def.draw_text(
            f"{share:.0f}%",
            guide - 2 if below_left else guide + 2,
            y,
            fontsize=7,
            fontweight="bold",
            ha="right" if below_left else "left",
            va="top" if below_left else "bottom",
        )
    return ax_def


def saturation_exceedance_plot(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            suffix = dataset if sf is None else f"{dataset}-{sf}"
            _saturation_exceedance_plot_one(args, dataset, sf, suffix)


def _saturation_exceedance_plot_one(
    args: argparse.Namespace, dataset: str, sf: int | None, suffix: str
) -> None:
    df = (
        paper_data.get_kernel_saturation(args.input_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("sf").eq_missing(sf)
        )
        .with_columns(
            (pl.col("ipc") / _WARP_SCHEDULERS_PER_SM * 100).alias("issue_pct")
        )
        .with_columns(
            pl.max_horizontal(
                [col for col, _, _ in _EXCEEDANCE_RESOURCES if col != "max_util"]
            ).alias("max_util")
        )
        .collect()
    )

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename=f"saturation_exceedance-{suffix}",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=2 * len(DEFAULT_GPUS),
        cols=2 * len(DEFAULT_GPUS),
        figsize=(1.85, 2.0),
    )
    axes = list(gd.iter_axes())

    thresholds = np.linspace(0.0, 100.0, 201)
    for i, gpu in enumerate(DEFAULT_GPUS):
        g = df.filter(pl.col("gpu") == gpu)
        weights = g[paper_data.KERNEL_TIME_COL].to_numpy()
        total_time = weights.sum()
        # Cap at [1, 100]: utilizations are percent of *sustained* peak, so
        # slight overshoots occur; the floor keeps the speedup finite.
        max_util = np.clip(np.nan_to_num(g["max_util"].to_numpy()), 1.0, 100.0)
        weights_limit = weights * max_util / 100
        speedup = total_time / weights_limit.sum()

        def share_at_or_above(col: str, threshold: float) -> float:
            util = g[col].to_numpy()
            mask = np.isfinite(util)
            covered = weights[mask][util[mask] >= threshold].sum()
            return float(covered) / total_time * 100

        def limit_share_at_or_above(col: str, threshold: float) -> float:
            # Round so a kernel's binding resource lands exactly on 100 and
            # the curve endpoint at x=100 equals its binding-time share.
            util = np.round(np.nan_to_num(g[col].to_numpy()) * 100 / max_util, 6)
            covered = weights_limit[util >= threshold].sum()
            return float(covered) / weights_limit.sum() * 100

        def exceedance_series(
            share_fn,
        ) -> list[grapher.XYData]:
            return [
                grapher.XYData(
                    source=pl.DataFrame(
                        {
                            "x": thresholds,
                            "share": [share_fn(col, t) for t in thresholds],
                        }
                    ),
                    x_col="x",
                    y_col="share",
                    label=label,
                )
                for col, label, _ in _EXCEEDANCE_RESOURCES
            ]

        line_style = dict(
            colors=[color for _, _, color in _EXCEEDANCE_RESOURCES],
            linewidths=[
                1.6 if col == "max_util" else 1.4
                for col, _, _ in _EXCEEDANCE_RESOURCES
            ],
        )

        # Left pair: measured utilization, with the saturation guides.
        measured_ax = grapher.GraphAxDefinition(
            ax=axes[i],
            title=gpu.upper(),
            x_axis_title="Saturation $x$ (%)",
            y_axis_title="Kernel time where\nsaturation $\\geq x$ (%)"
            if i == 0
            else None,
            x_limits=(0, 100),
            # Headroom above 100 keeps the limit pair's flat max-resource
            # curve visible; shared here so all four y axes align.
            y_limits=(0, 103),
            x_ticks=_EXCEEDANCE_TICKS,
            y_ticks=_EXCEEDANCE_TICKS,
            show_y_labels=i == 0,
            show_legend=False,
        ).draw_as_line(
            exceedance_series(share_at_or_above), **line_style
        ).draw_text(
            "measured",
            0.05, 0.05, coords="axes", ha="left", va="bottom", fontsize=7, box=True,
        )

        # Guides annotated with the max-resource curve: the share of time a
        # kernel saturates at least one resource that far. Only on the
        # measured pair — in the limit pair that curve is 100% by
        # construction, so a read-off there carries no information.
        _draw_exceedance_guides(
            measured_ax, lambda t: share_at_or_above("max_util", t)
        )

        # Right pair: the perfect-latency-hiding limit.
        ax_def = grapher.GraphAxDefinition(
            ax=axes[len(DEFAULT_GPUS) + i],
            title=gpu.upper(),
            x_axis_title="Saturation $x$ (%)",
            x_limits=(0, 100),
            y_limits=(0, 103),
            x_ticks=_EXCEEDANCE_TICKS,
            y_ticks=_EXCEEDANCE_TICKS,
            show_y_labels=False,
            show_legend=False,
        ).draw_as_line(
            exceedance_series(limit_share_at_or_above), **line_style
        ).draw_text(
            f"latency hidden:\n$\\leq\\mathbf{{{speedup:.2f}x}}$ speedup",
            0.05, 0.05, coords="axes", ha="left", va="bottom", fontsize=7, box=True,
        )

        # Per-resource time share at x=100 — the share of time that resource
        # is the binding bottleneck once latency is no issue. Dodged upward
        # to avoid label collisions.
        placed: list[float] = []
        shares: list[float] = []
        labelled = [
            col for col, _, _ in _EXCEEDANCE_RESOURCES if col != "max_util"
        ]
        labelled.sort(key=lambda col: limit_share_at_or_above(col, 100.0))
        for col in labelled:
            share = limit_share_at_or_above(col, 100.0)
            y = share + 2
            while any(abs(y - p) < 9 for p in placed):
                y += 9
            placed.append(y)
            shares.append(share)

        # The lowest label lands where the curves converge into the corner.
        # Lift it clear of them, but no further than the gap to the label
        # above allows — when that label was itself dodged upward there is
        # room, otherwise this leaves the position untouched.
        if len(placed) > 1:
            placed[0] = max(placed[0], min(placed[0] + 4, placed[1] - 9))

        for col, share, y in zip(labelled, shares, placed):
            ax_def.draw_text(
                f"{share:.0f}%",
                98.0,
                y,
                fontsize=7,
                fontweight="bold",
                ha="right",
                va="bottom",
            )

    # One shared legend above the row (an in-panel box occludes the curves).
    gd.draw_figure_legend(
        grapher.LegendDefinition(
            loc="upper center",
            fontsize=7,
            ncols=len(_EXCEEDANCE_RESOURCES),
            frameon=False,
            bbox_to_anchor=(0.5, 1.08),
            handlelength=1.2,
            columnspacing=0.7,
        )
    )

    gd.process()


# (column, display label, color) per cache tier of the hit-ratio panels.
# Colors match the L1/L2 entities of the saturation exceedance figure;
# max_hit is the per-kernel maximum of the two tiers — its curve shows whether
# each kernel hits well in at least *one* cache level.
_HIT_RATIO_RESOURCES = [
    ("l2_sector_hit_pct", "L2 hit ratio", _C_AQUA),
    ("l1_sector_hit_pct", "L1 hit ratio", _C_YELLOW),
    ("max_hit", "Max of both", "#0b0b0b"),
]

def cache_exceedance_plot(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            suffix = dataset if sf is None else f"{dataset}-{sf}"
            _cache_exceedance_plot_one(args, dataset, sf, suffix)


def _cache_exceedance_plot_one(
    args: argparse.Namespace, dataset: str, sf: int | None, suffix: str
) -> None:
    df = (
        paper_data.get_kernel_saturation(args.input_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("sf").eq_missing(sf)
        )
        .with_columns(
            pl.max_horizontal(
                [col for col, _, _ in _HIT_RATIO_RESOURCES if col != "max_hit"]
            ).alias("max_hit")
        )
        .collect()
    )

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename=f"cache_exceedance-{suffix}",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=len(DEFAULT_GPUS),
        cols=len(DEFAULT_GPUS),
        figsize=(1.85, 2.0),
    )
    axes = list(gd.iter_axes())

    thresholds = np.linspace(0.0, 100.0, 201)
    for i, gpu in enumerate(DEFAULT_GPUS):
        g = df.filter(pl.col("gpu") == gpu)
        weights = g[paper_data.KERNEL_TIME_COL].to_numpy()
        total_time = weights.sum()

        def time_share_at_or_above(values: np.ndarray, threshold: float) -> float:
            mask = np.isfinite(values)
            covered = weights[mask][values[mask] >= threshold].sum()
            return float(covered) / total_time * 100

        ax_def = grapher.GraphAxDefinition(
            ax=axes[i],
            title=gpu.upper(),
            x_axis_title="Hit ratio $x$ (%)",
            y_axis_title="Kernel time where\nhit ratio $\\geq x$ (%)"
            if i == 0
            else None,
            x_limits=(0, 100),
            y_limits=(0, 103),
            x_ticks=_EXCEEDANCE_TICKS,
            y_ticks=_EXCEEDANCE_TICKS,
            show_y_labels=i == 0,
            show_legend=False,
        ).draw_as_line(
            [
                grapher.XYData(
                    source=pl.DataFrame(
                        {
                            "x": thresholds,
                            "share": [
                                time_share_at_or_above(g[col].to_numpy(), t)
                                for t in thresholds
                            ],
                        }
                    ),
                    x_col="x",
                    y_col="share",
                    label=label,
                )
                for col, label, _ in _HIT_RATIO_RESOURCES
            ],
            colors=[color for _, _, color in _HIT_RATIO_RESOURCES],
            linewidths=[
                1.6 if col == "max_hit" else 1.4
                for col, _, _ in _HIT_RATIO_RESOURCES
            ],
        )

        # Read-off marks, annotated with the max-of-both-tiers curve: the
        # share of time a kernel hits well in at least one cache level.
        max_hit = g["max_hit"].to_numpy()
        _draw_exceedance_guides(
            ax_def, lambda t: time_share_at_or_above(max_hit, t)
        )

    # One shared legend above both panels (an in-panel box occludes the
    # curves).
    gd.draw_figure_legend(
        grapher.LegendDefinition(
            loc="upper center",
            fontsize=7,
            ncols=len(_HIT_RATIO_RESOURCES),
            frameon=False,
            bbox_to_anchor=(0.5, 1.10),
            handlelength=1.4,
            columnspacing=0.9,
        )
    )

    gd.process()


# (column, display label, color) per occupancy notion. Achieved is the
# headline curve; theoretical is the ceiling the launch configuration allows,
# so the gap between them is the part a *scheduler* could recover and
# everything below theoretical is locked in by the register/shared-memory/CTA
# budget at compile time.
_OCCUPANCY_RESOURCES = [
    ("achieved_occupancy_pct", "Achieved occupancy", _C_VIOLET),
    ("theoretical_occupancy_pct", "Theoretical occupancy", _C_GRAY),
]


def occupancy_exceedance_plot(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            suffix = dataset if sf is None else f"{dataset}-{sf}"
            _occupancy_exceedance_plot_one(args, dataset, sf, suffix)


def _occupancy_exceedance_plot_one(
    args: argparse.Namespace, dataset: str, sf: int | None, suffix: str
) -> None:
    df = (
        paper_data.get_kernel_saturation(args.input_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("sf").eq_missing(sf)
        )
        .collect()
    )

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename=f"occupancy_exceedance-{suffix}",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=len(DEFAULT_GPUS),
        cols=len(DEFAULT_GPUS),
        figsize=(1.85, 2.0),
    )
    axes = list(gd.iter_axes())

    thresholds = np.linspace(0.0, 100.0, 201)
    for i, gpu in enumerate(DEFAULT_GPUS):
        g = df.filter(pl.col("gpu") == gpu)
        weights = g[paper_data.KERNEL_TIME_COL].to_numpy()
        total_time = weights.sum()
        occupancy = g["achieved_occupancy_pct"].to_numpy()

        def time_share_at_or_above(values: np.ndarray, threshold: float) -> float:
            mask = np.isfinite(values)
            covered = weights[mask][values[mask] >= threshold].sum()
            return float(covered) / total_time * 100

        def share_of_col(col: str, threshold: float) -> float:
            return time_share_at_or_above(g[col].to_numpy(), threshold)

        ax_def = grapher.GraphAxDefinition(
            ax=axes[i],
            title=gpu.upper(),
            x_axis_title="Occupancy $x$ (%)",
            y_axis_title="Kernel time where\noccupancy $\\geq x$ (%)"
            if i == 0
            else None,
            x_limits=(0, 100),
            y_limits=(0, 103),
            x_ticks=_EXCEEDANCE_TICKS,
            y_ticks=_EXCEEDANCE_TICKS,
            show_y_labels=i == 0,
            show_legend=False,
        ).draw_as_line(
            [
                grapher.XYData(
                    source=pl.DataFrame(
                        {
                            "x": thresholds,
                            "share": [share_of_col(col, t) for t in thresholds],
                        }
                    ),
                    x_col="x",
                    y_col="share",
                    label=label,
                )
                for col, label, _ in _OCCUPANCY_RESOURCES
            ],
            colors=[color for _, _, color in _OCCUPANCY_RESOURCES],
            linewidths=[1.4, 1.2],
        )

        # Below left of the crossing point: the theoretical curve runs above
        # the achieved one, so the usual above-right label would sit on it.
        _draw_exceedance_guides(
            ax_def,
            lambda t: time_share_at_or_above(occupancy, t),
            below_left=True,
        )

    # One shared legend above both panels, matching the cache figure.
    gd.draw_figure_legend(
        grapher.LegendDefinition(
            loc="upper center",
            fontsize=7,
            ncols=len(_OCCUPANCY_RESOURCES),
            frameon=False,
            bbox_to_anchor=(0.5, 1.10),
            handlelength=1.4,
            columnspacing=0.9,
        )
    )

    gd.process()


# IPC levels of the issue-rate table. 4.0 is peak issue on both GPUs (one
# instruction per scheduler per cycle, four schedulers); the lower rows show
# that the conclusion does not hinge on demanding the very last slot.
_IPC_TARGETS = [2.0, 3.0, 4.0]


def ipc_reached_table(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            file_suffix = dataset if sf is None else f"{dataset}-{sf}"
            _ipc_reached_table_one(args, dataset, sf, file_suffix)


def _ipc_reached_table_one(
    args: argparse.Namespace, dataset: str, sf: int | None, file_suffix: str
) -> None:
    df = (
        paper_data.get_kernel_saturation(args.input_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("sf").eq_missing(sf)
            & (
                pl.max_horizontal("dram_bw_pct", "l2_bw_pct", "l1_bw_pct")
                .fill_null(0.0)
                < _EXCEEDANCE_GUIDE_PCT
            )
        )
        .collect()
    )

    peak_ipc = float(_WARP_SCHEDULERS_PER_SM)
    cells: dict[str, list[float]] = {}
    for gpu in DEFAULT_GPUS:
        g = df.filter(pl.col("gpu") == gpu)
        weights = g[paper_data.KERNEL_TIME_COL].to_numpy()
        total_time = weights.sum()
        ipc = np.nan_to_num(g["ipc"].to_numpy())
        achieved = np.clip(
            np.nan_to_num(g["achieved_occupancy_pct"].to_numpy()), 1e-6, 100.0
        )
        scaled = np.minimum(ipc * 100.0 / achieved, peak_ipc)
        for suffix, values in (("now", ipc), ("full", scaled)):
            cells[f"{gpu}_{suffix}"] = [
                float(weights[values >= target].sum()) / total_time * 100
                for target in _IPC_TARGETS
            ]

    t = grapher.Table.from_polars(
        pl.DataFrame(
            {
                # Each target doubles as its share of peak issue, so a reader
                # need not divide by four to place the row.
                "row_labels": [
                    f"{target:.1f} ({target / peak_ipc * 100:.0f}\\%)"
                    for target in _IPC_TARGETS
                ],
                **cells,
            }
        )
    ).header(
        {
            "row_labels": "IPC (\\% of peak)",
            **{
                c: "Measured" if c.endswith("_now") else "Scaled"
                for c in cells
            },
        }
    ).raw("row_labels").group_headers(
        {gpu.upper(): [f"{gpu}_now", f"{gpu}_full"] for gpu in DEFAULT_GPUS}
    )
    for c in cells:
        t = t.format(c, grapher.fmt.pct(1))

    output_table(t, f"ipc-reached-{file_suffix}.tex", args, style=_WIDE_STYLE_AND_FIT)


# NCU warp-state buckets of the stall-breakdown figure, as (label, columns,
# color, congested). "Issued + ready" are productive scheduler slots (warp
# issued / was eligible but lost arbitration); the throttle states are the only
# ones indicating a *saturated* pipe; every other state is exposed latency.
# ``None`` columns mark the remainder bucket, filled with whatever *_stall_pct
# columns the others don't claim.
#
# Memory-scoreboard stalls arise both from queueing behind a saturated memory
# pipe and from unhidden latency at an idle one, so they are split by whether
# the *same kernel* saturates any memory tier (max of DRAM/L2/L1 bandwidth
# utilization >= the guide threshold): ``congested`` True keeps only kernels
# that do, False only kernels that don't, ``None`` applies no condition.
_MEM_STALL_COLS = ["long_scoreboard_stall_pct", "short_scoreboard_stall_pct"]
_STALL_BUCKETS: list[tuple[str, list[str] | None, str, bool | None]] = [
    (
        f"Memory (any tier BW$\\geq${_EXCEEDANCE_GUIDE_PCT:.0f}%)",
        _MEM_STALL_COLS,
        "#0d366b",
        True,
    ),
    (
        f"Memory (all tiers BW$<${_EXCEEDANCE_GUIDE_PCT:.0f}%)",
        _MEM_STALL_COLS,
        _C_BLUE,
        False,
    ),
    (
        "Dependency",
        ["wait_stall_pct", "branch_resolving_stall_pct"],
        _C_AQUA,
        None,
    ),
    ("Synchronization", ["barrier_stall_pct", "membar_stall_pct"], _C_YELLOW, None),
    (
        "Throttle",
        [
            "lg_throttle_stall_pct",
            "mio_throttle_stall_pct",
            "math_pipe_throttle_stall_pct",
            "tex_throttle_stall_pct",
            "drain_stall_pct",
            "dispatch_stall_stall_pct",
        ],
        _C_RED,
        None,
    ),
    ("Other", None, _C_VIOLET, None),
    (
        "Issued + ready",
        ["selected_stall_pct", "not_selected_stall_pct"],
        _C_GRAY,
        None,
    ),
]

# Segments at least this wide (percentage points) get an in-bar value label.
_STALL_LABEL_MIN_PCT = 8.0
# Buckets whose fill is light enough to need dark in-bar text.
_STALL_DARK_TEXT_BUCKETS = {"Synchronization", "Issued + ready"}


def stall_breakdown_plot(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            suffix = dataset if sf is None else f"{dataset}-{sf}"
            _stall_breakdown_plot_one(args, dataset, sf, suffix)


def _stall_breakdown_plot_one(
    args: argparse.Namespace, dataset: str, sf: int | None, suffix: str
) -> None:
    lf = paper_data.get_kernel_saturation(args.input_dir).filter(
        (pl.col("dataset") == dataset)
        & pl.col("gpu").is_in(DEFAULT_GPUS)
        & pl.col("sf").eq_missing(sf)
    )
    stall_cols = [
        c
        for c in lf.collect_schema().names()
        if c.endswith(paper_data.STALL_PCT_SUFFIX)
    ]
    claimed = {c for _, cols, _, _ in _STALL_BUCKETS if cols for c in cols}
    buckets = [
        (
            label,
            cols if cols else [c for c in stall_cols if c not in claimed],
            color,
            congested,
        )
        for label, cols, color, congested in _STALL_BUCKETS
    ]

    # Normalize each kernel's warp-state vector to 100% (raw NCU shares can sum
    # slightly off), then take the time-weighted mean per (gpu, boundness). The
    # congestion-conditioned buckets additionally gate each kernel's share on
    # its own memory-tier bandwidth saturation.
    state_total = pl.sum_horizontal([pl.col(c) for c in stall_cols])
    is_congested = (
        pl.max_horizontal("dram_bw_pct", "l2_bw_pct", "l1_bw_pct")
        >= _EXCEEDANCE_GUIDE_PCT
    ).fill_null(False)
    w = pl.col(paper_data.KERNEL_TIME_COL)

    def bucket_share(cols: list[str], congested: bool | None) -> pl.Expr:
        share = pl.sum_horizontal([pl.col(c) for c in cols])
        if congested is not None:
            gate = is_congested if congested else ~is_congested
            share = pl.when(gate).then(share).otherwise(0.0)
        return (share * w).sum() / w.sum()

    grouped = (
        lf.with_columns([(pl.col(c) / state_total * 100).alias(c) for c in stall_cols])
        .group_by("gpu", "rf_bound_type")
        .agg(
            [
                bucket_share(cols, congested).alias(label)
                for label, cols, _, congested in buckets
            ]
            + [w.sum().alias("class_time_s")]
        )
        .collect()
    )
    rows = {
        (r["gpu"], r["rf_bound_type"]): r for r in grouped.iter_rows(named=True)
    }
    gpu_time = {
        gpu: sum(r["class_time_s"] for k, r in rows.items() if k[0] == gpu)
        for gpu in DEFAULT_GPUS
    }

    row_keys = [
        (gpu, bound) for gpu in DEFAULT_GPUS for bound in ["memory", "compute"]
    ]
    bound_label = {"memory": "mem.-bound", "compute": "comp.-bound"}
    row_labels = [
        f"{gpu.upper()} {bound_label[bound]}\n"
        f"({rows[(gpu, bound)]['class_time_s'] / gpu_time[gpu] * 100:.0f}% of time)"
        for gpu, bound in row_keys
    ]

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename=f"stall_breakdown-{suffix}",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=1,
        figsize=(4.4, 2.5),
    )
    bucket_df = pl.DataFrame(
        {
            "row": row_labels,
            **{
                label: [rows[k][label] for k in row_keys]
                for label, _, _, _ in buckets
            },
        }
    )

    grapher.GraphAxDefinition(
        ax=next(gd.iter_axes()),
        x_axis_title="Share of warp cycles (%)",
        x_limits=(0, 100),
        show_legend=grapher.LegendDefinition(
            loc="upper center",
            fontsize=7,
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.5, 1.32),
            handlelength=1.0,
            columnspacing=0.9,
        ),
    ).draw_as_stacked_barh(
        [
            grapher.CategoricalData(bucket_df, "row", label, label)
            for label, _, _, _ in buckets
        ],
        colors=[color for _, _, color, _ in buckets],
        segment_label_min=_STALL_LABEL_MIN_PCT,
        segment_label_colors=[
            "#0b0b0b" if label in _STALL_DARK_TEXT_BUCKETS else "white"
            for label, _, _, _ in buckets
        ],
        category_label_fontsize=8,
    )

    gd.process()


def kernel_boundness_table(args: argparse.Namespace) -> None:
    gpus = DEFAULT_GPUS

    dataset_scales = headline_dataset_scales(args)
    selection = dataset_scale_selection(dataset_scales)

    mem_util = pl.max_horizontal("dram_bw_pct", "l2_bw_pct", "l1_bw_pct")
    issue_util = pl.col("ipc") / _WARP_SCHEDULERS_PER_SM * 100
    class_util = (
        pl.when(pl.col("rf_bound_type") == "memory")
        .then(mem_util)
        .otherwise(issue_util)
    )
    shares = (
        paper_data.get_kernels(args.input_dir)
        .filter(pl.col("gpu").is_in(gpus) & selection)
        .with_columns(
            pl.when(class_util.fill_null(0.0) >= _EXCEEDANCE_GUIDE_PCT)
            .then(pl.lit("throughput"))
            .otherwise(pl.lit("latency"))
            .alias("limit_type")
        )
        .group_by("gpu", "dataset", "rf_bound_type", "limit_type")
        .agg(pl.sum(paper_data.KERNEL_TIME_COL))
        .with_columns(
            (
                pl.col(paper_data.KERNEL_TIME_COL)
                / pl.col(paper_data.KERNEL_TIME_COL).sum().over("gpu", "dataset")
                * 100
            ).alias("pct_time_per_bound"),
        )
        .collect()
    )

    guide = f"{_EXCEEDANCE_GUIDE_PCT:.0f}\\%"
    blocks = [
        ("memory", "Memory Bound", "Memory Bandwidth"),
        ("compute", "Compute Bound", "Instruction Throughput"),
    ]
    limits = [("throughput", "\\geq"), ("latency", "<")]
    pct = grapher.fmt.pct(1)

    def share(bound_type: str, limit_type: str, dataset: str, gpu: str) -> float:
        cell = shares.filter(
            (pl.col("rf_bound_type") == bound_type)
            & (pl.col("limit_type") == limit_type)
            & (pl.col("dataset") == dataset)
            & (pl.col("gpu") == gpu)
        )
        return next(iter(cell["pct_time_per_bound"]), 0.0)

    value_cols = [
        f"{dataset}_{gpu}"
        for dataset, _, _ in _ALL_DATASETS
        for gpu in gpus
    ]

    # Memory/compute-bound time always sums to 100% per column, so whichever
    # of the two is >=50% is also the single largest value in that column
    # (a class's own sub-splits can never exceed their own parent). Bolding
    # that class's cell is therefore equivalent to bolding the column max.
    category_total = {
        (bound_type, dataset, gpu): sum(
            share(bound_type, lt, dataset, gpu) for lt, _ in limits
        )
        for bound_type, _, _ in blocks
        for dataset, _, _ in _ALL_DATASETS
        for gpu in gpus
    }
    dominant_bound_type = {
        (dataset, gpu): max(
            (bt for bt, _, _ in blocks),
            key=lambda bt: category_total[(bt, dataset, gpu)],
        )
        for dataset, _, _ in _ALL_DATASETS
        for gpu in gpus
    }

    rows: list[dict[str, Any]] = []
    for bound_type, class_label, metric in blocks:
        rows.append(
            {
                "row_labels": f"\\emph{{{class_label}}}",
                **{
                    f"{dataset}_{gpu}": grapher.Raw(
                        f"\\emph{{{pct(category_total[(bound_type, dataset, gpu)])}}}"
                        if dominant_bound_type[(dataset, gpu)] != bound_type
                        else f"\\textbf{{\\emph{{{pct(category_total[(bound_type, dataset, gpu)])}}}}}"
                    )
                    for dataset, _, _ in _ALL_DATASETS
                    for gpu in gpus
                },
            }
        )
        for limit_type, cmp in limits:
            rows.append(
                {
                    "row_labels": f"\\quad {metric} ${cmp}${guide}",
                    **{
                        f"{dataset}_{gpu}": share(bound_type, limit_type, dataset, gpu)
                        for dataset, _, _ in _ALL_DATASETS
                        for gpu in gpus
                    },
                }
            )

    df = pl.DataFrame(
        [pl.Series("row_labels", [r["row_labels"] for r in rows], dtype=pl.Utf8)]
        + [
            pl.Series(col, [r[col] for r in rows], dtype=pl.Object)
            for col in value_cols
        ]
    )

    header: dict[str, str] = {"row_labels": "Kernel Time"}
    groups: dict[str, list[str]] = {}
    for (dataset, display, label_fn), (_, sf) in zip(
        _ALL_DATASETS, dataset_scales
    ):
        scale_label = label_fn(sf) if sf is not None else ""
        group_header = f"{display} ({scale_label})" if scale_label else display
        group_cols = []
        for gpu in gpus:
            col = f"{dataset}_{gpu}"
            header[col] = gpu.upper()
            group_cols.append(col)
        groups[group_header] = group_cols

    t = (
        grapher.Table.from_polars(df)
        .header(header)
        .group_headers(groups)
        .raw("row_labels")
        .align({col: "r" for col in value_cols})
        .midrule_after(len(limits))
    )
    for col in value_cols:
        t = t.format(col, pct)

    output_table(t, "kernel-boundness.tex", args, style=_WIDE_STYLE)

def ipc_boundness_table(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            file_suffix = dataset if sf is None else f"{dataset}-{sf}"
            _ipc_boundness_table_one(args, dataset, sf, file_suffix)


def _ipc_boundness_table_one(
    args: argparse.Namespace, dataset: str, sf: int | None, file_suffix: str
) -> None:
    weight = paper_data.KERNEL_TIME_COL
    time_weighted_ipc = (
        (pl.col("ipc") * pl.col(weight)).sum() / pl.col(weight).sum()
    )

    kernels = (
        paper_data.get_kernels(args.input_dir)
        .filter(
            (pl.col("dataset") == dataset)
            & pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("sf").eq_missing(sf)
        )
        .filter(pl.col("ipc").is_not_null() & pl.col("ipc").is_finite())
    )

    overall = (
        kernels.group_by("gpu")
        .agg(time_weighted_ipc.alias("ipc"))
        .with_columns(pl.lit("All Kernels").alias("row_labels"))
    )
    per_bound = (
        kernels.group_by("gpu", "rf_bound_type")
        .agg(time_weighted_ipc.alias("ipc"))
        .with_columns(
            pl.col("rf_bound_type")
            .replace({"compute": "Compute Bound", "memory": "Memory Bound"})
            .alias("row_labels")
        )
        .drop("rf_bound_type")
    )

    order = {"All Kernels": 0, "Memory Bound": 1, "Compute Bound": 2}
    df = (
        pl.concat([overall, per_bound])
        .collect()
        .pivot(on="gpu", index="row_labels", values="ipc")
        .with_columns(pl.col("row_labels").replace_strict(order).alias("_order"))
        .sort("_order")
        .drop("_order")
    )

    t = (
        grapher.Table.from_polars(df, default_round=2)
        .header(
            {
                "row_labels": "Kernels",
                "l4": "L4",
                "gh200": "GH200",
            }
        )
        .midrule_after(0)
    )

    output_table(t, f"ipc-boundness-{file_suffix}.tex", args)


# Gap (in bar-slots) between one dataset's block of bars and the next.
_QUERY_TIME_BLOCK_GAP = 1.5
_QUERY_TIME_BAR_WIDTH = 0.8
_QUERY_TIME_LOG_SCALE = False
_QUERY_TIME_LABEL_FONTSIZE = 9
# Linear mode only: bars above this are clipped, marked with a chevron, and
# labelled with their real value, so the long tail of outliers doesn't
# flatten the rest of the chart to the axis.
_QUERY_TIME_LINEAR_CAP = 0.3
_QUERY_TIME_TICK_FONTSIZE = 5


def _query_tick_label(dataset: str, query: int) -> str:
    # SSB numbers its queries by flight: 12 is flight 1, query 2.
    if dataset == "ssb":
        return f"{query // 10}.{query % 10}"
    return str(query)


def query_execution_time_plot(args: argparse.Namespace) -> None:
    gpus = DEFAULT_GPUS
    breakdown = paper_data.get_query_time_breakdown(args.input_dir).collect()

    blocks: list[tuple[str, str, list[int], pl.DataFrame]] = []
    for dataset, display, label_fn in _ALL_DATASETS:
        sf = paper_data.get_highest_common_query_sf(args.input_dir, dataset, gpus)
        sel = breakdown.filter(
            (pl.col("dataset") == dataset)
            & pl.col("sf").eq_missing(sf)
        )
        queries = sorted(sel["query"].unique().to_list())
        scale_label = label_fn(sf) if sf is not None else ""
        label = f"{display} ({scale_label})" if scale_label else display
        blocks.append((dataset, label, queries, sel))

    all_sel = pl.concat([sel for _, _, _, sel in blocks])
    max_e2e = all_sel["e2e_time_s"].max()
    if _QUERY_TIME_LOG_SCALE:
        y_lo, y_hi = all_sel["e2e_time_s"].min() / 2, max_e2e * 1.5
        oom_marker_y = y_lo
        linear_cap = None
    else:
        # The axis itself stops exactly at the cap; overflow labels float
        # above the frame (axes-fraction space) instead of reserving data
        # range for them, so the cap keeps using the panel's full height.
        y_lo, y_hi = 0.0, 0.4
        oom_marker_y = _QUERY_TIME_LINEAR_CAP * 0.015
        linear_cap = _QUERY_TIME_LINEAR_CAP

    gd = grapher.GraphDefinition(
        sink=grapher.GraphSink(
            filename="query_execution_time",
            graph_type=DEFAULT_GRAPH_TYPE,
            out_dir=os.path.join(args.output_dir, "figures"),
            dpi=300,
        ),
        n=len(gpus),
        cols=1,
        # The top panel skips the dataset bracket (drawn once, under the
        # bottom panel only -- both panels share the same x categories), so
        # it needs less height.
        figsize=[(7.0, 1.8)] * (len(gpus) - 1) + [(7.0, 2.1)],
    )
    axes = list(gd.iter_axes())

    for row, gpu in enumerate(gpus):
        ax = axes[row]
        x = 0.0
        xticks: list[float] = []
        xticklabels: list[str] = []
        for dataset, label, queries, sel in blocks:
            gpu_rows = {
                r["query"]: r
                for r in sel.filter(pl.col("gpu") == gpu).iter_rows(named=True)
            }
            start_x = x
            for q in queries:
                xticks.append(x)
                xticklabels.append(_query_tick_label(dataset, q))
                r = gpu_rows.get(q)
                if r is None or r["kernel_time_s"] is None:
                    # OOM (or any other nsys profiling failure): no bar, just
                    # a marker sitting on the axis where it would have been.
                    ax.text(
                        x, oom_marker_y, "x",
                        ha="center", va="bottom",
                        color=_C_RED, fontsize=_QUERY_TIME_LABEL_FONTSIZE, fontweight="bold",
                    )
                else:
                    # The kernel sum is measured under nsys while the total is
                    # the unprofiled run, so for a query whose overhead is
                    # near zero the sum can come out slightly above the total.
                    # The kernel segment is capped at the total rather than
                    # drawn past the value the bar is labelled with.
                    total_s = r["e2e_time_s"]
                    kernel_s = min(r["kernel_time_s"], total_s)
                    overhead_s = total_s - kernel_s
                    top = total_s
                    if linear_cap is not None and total_s > linear_cap:
                        # Clip to the cap but keep the kernel/overhead split
                        # visible within it; the real value is still labelled.
                        kernel_s = min(kernel_s, linear_cap)
                        overhead_s = max(0.0, min(overhead_s, linear_cap - kernel_s))
                        top = kernel_s + overhead_s
                        ax.plot(
                            x, linear_cap, marker="^", color="black",
                            markersize=4, clip_on=False,
                        )
                    ax.bar(x, kernel_s, width=_QUERY_TIME_BAR_WIDTH, color=_C_BLUE)
                    ax.bar(
                        x, overhead_s,
                        width=_QUERY_TIME_BAR_WIDTH, bottom=kernel_s,
                        color=_C_GRAY,
                    )

                    # Every bar is labelled directly above its own (possibly
                    # clipped) top, so the label always lines up with the bar
                    # it belongs to.
                    cap_ref = linear_cap if linear_cap is not None else max_e2e
                    ax.text(
                        x, top + cap_ref * 0.04, f"{total_s:.3f}s",
                        ha="center", va="bottom", rotation=90,
                        fontsize=5, clip_on=False,
                    )
                x += 1.0
            end_x = x - 1.0

            # Dataset bracket, drawn in the x-axis transform (x in data
            # coordinates, y in axes-fraction) so it sits below the panel
            # regardless of the y-scale/limits above it. Both panels share
            # the same x categories, so it's only drawn once, under the
            # bottom one.
            if row == len(gpus) - 1:
                ax.plot(
                    [start_x - _QUERY_TIME_BAR_WIDTH / 2, end_x + _QUERY_TIME_BAR_WIDTH / 2],
                    [-0.12, -0.12],
                    transform=ax.get_xaxis_transform(),
                    color="black", linewidth=0.8, clip_on=False,
                )
                ax.text(
                    (start_x + end_x) / 2, -0.18, label,
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=_QUERY_TIME_LABEL_FONTSIZE, clip_on=False,
                )
            x += _QUERY_TIME_BLOCK_GAP

        if _QUERY_TIME_LOG_SCALE:
            ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-1, x - _QUERY_TIME_BLOCK_GAP)
        ax.set_xticks(xticks)
        # 91 bars across 7in: the labels only fit side by side on edge.
        ax.set_xticklabels(
            xticklabels, fontsize=_QUERY_TIME_TICK_FONTSIZE, rotation=90,
        )
        ax.tick_params(axis="x", length=1.5, pad=1)
        ax.tick_params(axis="y", labelsize=_QUERY_TIME_LABEL_FONTSIZE)
        ax.set_title(gpu.upper(), fontsize=_QUERY_TIME_LABEL_FONTSIZE + 1, loc="left")
        ax.set_ylabel("Query time (s)", fontsize=_QUERY_TIME_LABEL_FONTSIZE)

    gd.process()


def _side_by_side(
        df: pl.DataFrame, key_col: str, general_metric_cols: list[str], gpu_metric_cols: list[str], gpus: list[str]
) -> pl.DataFrame:
    wide: pl.DataFrame | None = None
    for gpu in gpus:
        block = (
            df.filter(pl.col("gpu") == gpu)
            .select([key_col, *general_metric_cols, *gpu_metric_cols])
            .rename({c: f"{c}_{gpu}" for c in gpu_metric_cols})
        )
        wide = (
            block
            if wide is None
            else wide.join(block, on=key_col, how="full", coalesce=True)
        )
    assert wide is not None
    ordered = [key_col] + general_metric_cols + [f"{c}_{gpu}" for gpu in gpus for c in gpu_metric_cols]
    return wide.select(ordered)


def kernel_breakdown_table(args: argparse.Namespace) -> None:
    for dataset, _, _ in _ALL_DATASETS:
        for sf in paper_data.get_common_sfs(args.input_dir, dataset, DEFAULT_GPUS):
            file_suffix = dataset if sf is None else f"{dataset}-{sf}"
            _kernel_breakdown_table_one(args, dataset, sf, file_suffix)


def _kernel_breakdown_table_one(
    args: argparse.Namespace, dataset: str, sf: int | None, file_suffix: str
) -> None:
    gpus = DEFAULT_GPUS
    base_gpu = gpus[0]  # l4 drives the display order

    bd = paper_data.get_kernel_breakdown(args.input_dir, dataset, gpus, sf).collect()

    general_metric_cols = [
        "operators",
        "n_long_name",
    ]
    # ``{metric}_avg`` / ``{metric}_std`` for each ncu-weighted metric are merged
    # into a single centre+spread column per GPU below; ``cum_pct`` (kept last)
    # only drives the 90% cutoff and is never displayed. Each entry maps the
    # metric prefix to (decimals, spread separator, unit suffix): both are
    # arithmetic means ± std.
    ncu_metric_display = {
        "ipc": (2, r"\!\pm\!", ""),
        "dram_pct_rf": (0, r"\!\pm\!", r"\%"),
    }
    ncu_metric_cols = [
        f"{metric}_{stat}"
        for metric in ncu_metric_display
        for stat in ("avg", "std")
    ]
    gpu_metric_cols = [
        "count",
        *ncu_metric_cols,
        "sum_pct",
        "cum_pct",
        *paper_data.ncu_accumulator_cols(),
    ]
    wide = _side_by_side(bd, "short_name", general_metric_cols, gpu_metric_cols, gpus)

    # Speedup of the second GPU over the first, from matched launch pairs:
    # the target-time-weighted mean of per-pair ratios (equal to the ratio of
    # summed class times over matched launches) ± the weighted std.
    speedup_acc = paper_data.get_matched_speedup_by_class(
        args.input_dir, dataset, base_gpu, gpus[1], sf
    ).collect()
    wide = wide.join(speedup_acc, on="short_name", how="left")

    in_any_top_90 = pl.any_horizontal(
        ((pl.col(f"cum_pct_{gpu}") - pl.col(f"sum_pct_{gpu}")) < 90).fill_null(False)
        for gpu in gpus
    )
    base_cum = f"cum_pct_{base_gpu}"
    wide = (
        wide.filter(in_any_top_90)
        .sort(base_cum, nulls_last=True)  # biggest L4 contributors first, GPU-only last
    )
    if KERNEL_SHORT_NAME_MAP:
        wide = wide.with_columns(
            pl.col("short_name").replace(KERNEL_SHORT_NAME_MAP).alias("short_name")
        )

    def format_centre_spread(
        avg: float | None,
        spread: float | None,
        decimals: int,
        separator: str,
        suffix: str = "",
    ) -> str | None:
        if avg is None:
            return None
        if spread is None:
            return f"${avg:.{decimals}f}{suffix}$"
        return f"${avg:.{decimals}f}{separator}{spread:.{decimals}f}{suffix}$"

    for metric, (decimals, separator, suffix) in ncu_metric_display.items():
        for gpu in gpus:
            merged = [
                format_centre_spread(avg, spread, decimals, separator, suffix)
                for avg, spread in zip(
                    wide[f"{metric}_avg_{gpu}"], wide[f"{metric}_std_{gpu}"]
                )
            ]
            wide = wide.with_columns(pl.Series(f"{metric}_{gpu}", merged))

    wide = wide.with_columns(
        (pl.col("speedup_value_sum") / pl.col("speedup_weight_sum")).alias(
            "speedup"
        )
    )

    total_speedup_weight = float(wide["speedup_weight_sum"].sum())
    footer: dict[str, object] = {
        "short_name": grapher.Raw(r"Total"),
        "operators": "".join(letter for _, letter in paper_data.OPERATOR_LETTERS),
        "n_long_name": int(wide["n_long_name"].sum()),
        "speedup": (
            float(wide["speedup_value_sum"].sum()) / total_speedup_weight
            if total_speedup_weight > 0
            else None
        ),
    }
    for gpu in gpus:
        footer[f"count_{gpu}"] = int(wide[f"count_{gpu}"].sum())
        footer[f"sum_pct_{gpu}"] = float(wide[f"sum_pct_{gpu}"].sum())
        for metric, _, geometric in paper_data.NCU_WEIGHTED_METRICS:
            avg, std = paper_data.combine_ncu_weighted(
                wide[f"{metric}_weight_sum_{gpu}"].sum(),
                wide[f"{metric}_value_sum_{gpu}"].sum(),
                wide[f"{metric}_square_sum_{gpu}"].sum(),
                geometric,
            )
            decimals, separator, suffix = ncu_metric_display[metric]
            footer[f"{metric}_{gpu}"] = format_centre_spread(
                avg, std, decimals, separator, suffix
            )

    # Ordered (column-key, header) pairs displayed under each GPU group.
    gpu_display = [
        ("count", r"\#"),
        ("sum_pct", r"Sum"),
        ("dram_pct_rf", r"Mem.\%"),
        ("ipc", r"IPC"),
    ]

    header: dict[str, str] = {
        "short_name": "Kernel",
        "operators": r"Op",
        "n_long_name": r"\#Var",
        "speedup": r"Speedup",
    }
    groups: dict[str, list[str]] = {}
    for gpu in gpus:
        groups[gpu.upper()] = [f"{c}_{gpu}" for c, _ in gpu_display]
        for c, h in gpu_display:
            header[f"{c}_{gpu}"] = h

    escaped_underscore = r"\_"
    t = (
        grapher.Table.from_polars(wide, default_round=2)
        .header(header)
        .format("short_name", lambda x: f"\\texttt{{{x.replace('_', escaped_underscore)}}}")
        .raw([f"{metric}_{gpu}" for metric in ncu_metric_display for gpu in gpus])
        .group_headers(groups)
        .summary_row(footer, bold=True)
    )
    t = t.format("speedup", grapher.fmt.speedup(1))
    for gpu in gpus:
        t = t.format(f"sum_pct_{gpu}", grapher.fmt.pct(1))
    t = t.na("-")

    output_table(t, f"kernel-breakdown-{file_suffix}.tex", args, style=_WIDE_STYLE_AND_FIT)


def instruction_mix_table(args: argparse.Namespace) -> None:
    gpus = DEFAULT_GPUS
    base_dataset = _ALL_DATASETS[0][0]
    base_gpu = gpus[0]

    dataset_scales = headline_dataset_scales(args)
    mix = paper_data.get_instruction_mix(args.input_dir, gpus, dataset_scales).collect()
    share = {
        (row["dataset"], row["gpu"], label): row[f"{label}_pct"]
        for row in mix.iter_rows(named=True)
        for label, _ in paper_data.INSTRUCTION_MIX_BUCKETS
    }

    labels = [label for label, _ in paper_data.INSTRUCTION_MIX_BUCKETS]
    ordered = sorted(
        labels, key=lambda l: (l == "Other", -share[(base_dataset, base_gpu, l)])
    )

    columns: dict[str, list] = {"class": ordered}
    header: dict[str, str] = {
        "class": r"{\fontsize{8pt}{8pt}\selectfont Class}"
    }
    groups: dict[str, list[str]] = {}
    for (dataset, display, label_fn), (_, sf) in zip(
        _ALL_DATASETS, dataset_scales
    ):
        scale_label = label_fn(sf) if sf is not None else ""
        group_header = f"{display} ({scale_label})" if scale_label else display
        group_cols = []
        for gpu in gpus:
            col = f"{dataset}_{gpu}"
            columns[col] = [share.get((dataset, gpu, l)) for l in ordered]
            header[col] = rf"{{\fontsize{{8pt}}{{8pt}}\selectfont {gpu.upper()}}}"
            group_cols.append(col)
        groups[group_header] = group_cols

    df = pl.DataFrame(columns)

    t = (
        grapher.Table.from_polars(df, default_round=2)
        .header(header)
        .group_headers(groups)
        .midrule_after(len(ordered) - 2)  # separate the pinned "Other" row
    )
    for dataset, _, _ in _ALL_DATASETS:
        for gpu in gpus:
            t = t.format(f"{dataset}_{gpu}", grapher.fmt.pct(1))
    t = t.na("-")

    output_table(t, "instruction-mix.tex", args, style=_WIDE_STYLE_AND_FIT)


def profiling_overhead_table(args: argparse.Namespace) -> None:
    settings = paper_data.PROFILING_SETTINGS
    setting_labels = {
        "none": "None",
        "nsys": "NSYS",
        "ncu_no_clock": "NCU (NC)",
        "ncu": "NCU (D)",
    }
    df = paper_data.get_profiling_comparison(args.input_dir).collect()

    df = df.with_columns(
        [
            (pl.col(f"e2e_{key}_time_s") / pl.col("e2e_none_time_s")).alias(f"e2e_{key}_ratio")
            for key, _, _ in settings
        ]
        + [
            (pl.col(f"kernel_{kernel_col}") / pl.col(f"base_{kernel_col}")).alias(
                f"kernel_{kernel_col}_ratio"
            )
            for _, _, kernel_col in settings
            if kernel_col
        ]
    )

    def fmt_ratio(centre: float, std: float | None) -> str:
        digits = 0 if centre >= 100 else 1 if centre >= 10 else 2
        centre_s = _fmt_thousands(centre, digits)
        if std is None:
            return f"{centre_s}$\\times$"
        return f"{centre_s}$\\times$ ($\\genfrac{{}}{{}}{{0pt}}{{3}}{{\\times}}{{\\div}}${_fmt_thousands(std, digits)})"

    def gpu_headers(gpu: str) -> dict[str, str]:
        return {f"{gpu}_e2e_x": "Query", f"{gpu}_kern_x": "Kernel"}

    def make_aggs(weighted: bool) -> list[pl.Expr]:
        def geo_mean_std(ratio_col: str, weight_col: str) -> list[pl.Expr]:
            logv = pl.col(ratio_col).log()
            if weighted:
                w = pl.col(weight_col)
                mean = (w * logv).sum() / w.sum()
                variance = (w * logv**2).sum() / w.sum() - mean**2
            else:
                mean = logv.mean()
                variance = (logv**2).mean() - mean**2
            std = pl.when(variance > 0).then(variance.sqrt()).otherwise(0.0)
            return [mean.exp().alias(ratio_col), std.exp().alias(f"{ratio_col}_std")]

        aggs = [
            expr
            for key, _, _ in settings
            for expr in geo_mean_std(f"e2e_{key}_ratio", "e2e_none_time_s")
        ]
        aggs += [
            expr
            for _, _, kernel_col in settings
            if kernel_col
            for expr in geo_mean_std(f"kernel_{kernel_col}_ratio", "kernel_nsys_time_s")
        ]
        return aggs

    def build_summary(weighted: bool, filename: str) -> None:
        aggs = make_aggs(weighted)

        scoped = df.filter(dataset_scale_selection(all_common_dataset_scales(args)))
        stats = {
            row["gpu"]: row
            for row in scoped.group_by("gpu").agg(aggs).to_dicts()
        }

        rows = []
        for key, _, kernel_col in settings:
            row = {"setting": setting_labels[key]}
            for gpu in DEFAULT_GPUS:
                s = stats.get(gpu)
                row[f"{gpu}_e2e_x"] = (
                    fmt_ratio(s[f"e2e_{key}_ratio"], s[f"e2e_{key}_ratio_std"] if key != "none" else None)
                    if s is not None
                    else None
                )
                row[f"{gpu}_kern_x"] = (
                    fmt_ratio(
                        s[f"kernel_{kernel_col}_ratio"],
                        s[f"kernel_{kernel_col}_ratio_std"] if key != "nsys" else None,
                    )
                    if s is not None and kernel_col
                    else None
                )
            rows.append(row)
        table_df = pl.DataFrame(rows)

        headers = {"setting": "Profiler"}
        groups = {}
        gpu_x_cols = [f"{gpu}_{suffix}" for gpu in DEFAULT_GPUS for suffix in ("e2e_x", "kern_x")]
        for gpu in DEFAULT_GPUS:
            gh = gpu_headers(gpu)
            headers.update(gh)
            groups[gpu.upper()] = list(gh.keys())

        t = (
            grapher.Table.from_polars(table_df)
            .header(headers)
            .group_headers(groups)
            .raw(gpu_x_cols)
        )
        t.na("--")

        output_table(t, filename, args, style=grapher.LatexStyle(fit_width=True))

    build_summary(weighted=True, filename="profiling-overhead-weighted-summary.tex")
    build_summary(weighted=False, filename="profiling-overhead-unweighted-summary.tex")


if __name__ == "__main__":
    plotting_functions = {
        "speedup_table": speedup_table,
        "gpu_trend_plot": gpu_trend_plot,
        "hardware_table": hardware_table,
        "saturation_breakdown_plot": saturation_breakdown_plot,
        "roofline_comparison_plot": roofline_comparison_plot,
        "roofline_heatmap": roofline_heatmap,
        "saturation_exceedance_plot": saturation_exceedance_plot,
        "cache_exceedance_plot": cache_exceedance_plot,
        "occupancy_exceedance_plot": occupancy_exceedance_plot,
        "ipc_reached_table": ipc_reached_table,
        "stall_breakdown_plot": stall_breakdown_plot,
        "kernel_boundness_table": kernel_boundness_table,
        "ipc_boundness_table": ipc_boundness_table,
        "query_execution_time_plot": query_execution_time_plot,
        "kernel_breakdown_table": kernel_breakdown_table,
        "instruction_mix_table": instruction_mix_table,
        "profiling_overhead_table": profiling_overhead_table,
    }
    parser = argparse.ArgumentParser(prog="program", description=__doc__)

    parser.add_argument("input_dir", type=str, help="Input directory")
    parser.add_argument("output_dir", type=str, help="Output directory")
    parser.add_argument(
        "plotting_function",
        type=str,
        choices=list(plotting_functions.keys()) + ["all"],
        help="function to execute",
    )
    parser.add_argument("--stdout", action="store_true", help="Save to file.")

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
    logging.info(
        f"Started {os.path.basename(sys.argv[0])} with the following args: {args}"
    )

    plotting_function = None
    if args.plotting_function == "all":
        plotting_function = lambda args: list(
            func(args) for func in plotting_functions.values()
        )
    else:
        plotting_function = plotting_functions[args.plotting_function]

    assert directory_exists(args.input_dir)
    assert directory_exists(args.output_dir)

    plotting_function(args)
