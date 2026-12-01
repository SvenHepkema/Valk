#!/usr/bin/env python3

from __future__ import annotations

import os
import sys
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
import polars as pl
import grapher

import numpy as np
import matplotlib.lines

DEFAULT_GRAPH_TYPE = grapher.GraphType.PDF
WIDE_TABLE_STYLE = grapher.LatexStyle(full_width=True, fit_width=True)

GB = 1024 * 1024 * 1024


@dataclass
class GPU:
    max_memory_bandwidth_bs: int


GPUS = {
    "l4": GPU(max_memory_bandwidth_bs=279 * GB),
    # 4,023 GB/s per NVIDIA's GH200 96GB spec sheet.
    "gh200": GPU(max_memory_bandwidth_bs=3747 * GB),
}

DEFAULT_GPUS = [k for k in GPUS]

# A DRAM sector is NVIDIA's fixed 32-byte memory-transaction granule, so peak
# sectors/s = peak bytes/s / 32; this is the unit grapher.py's roofline
# helpers already assume for `peak_dram_bandwidth` (they convert back to
# GiB/s via the same factor for the bandwidth legend).
SECTOR_SIZE_B = 32


def directory_exists(path: str) -> bool:
    return Path(path).is_dir()


@dataclass
class Configuration:
    input_dir: Path
    output_dir: Path
    graph_type: grapher.GraphType
    stdout: bool = False

    @staticmethod
    def from_args(args: argparse.Namespace) -> Configuration:
        return Configuration(
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            graph_type=DEFAULT_GRAPH_TYPE,
            stdout=args.stdout,
        )


def discover_gpus(df: pl.LazyFrame) -> list[str]:
    present = set(df.select("gpu").unique().sort("gpu").collect().to_series().to_list())
    return [gpu for gpu in DEFAULT_GPUS if gpu in present]


def discover_datasets(df: pl.LazyFrame) -> list[str]:
    present = set(df.select("dataset").unique().collect().to_series().to_list())
    ordered = [d for d in DATASET_LABELS if d in present]
    return ordered + sorted(present - set(ordered))


def filter_largest_common_size(df: pl.LazyFrame) -> pl.LazyFrame:
    # Picks the largest sf that every gpu has data for, per dataset, so
    # cross-gpu comparisons aren't skewed by one gpu having been run at a
    # bigger sf than the others. Datasets that have no notion of sf (sf is
    # null throughout, e.g. clickbench) pass through unfiltered since
    # eq_missing treats null == null as true.
    is_common_sf = pl.col("gpu").n_unique().over("dataset", "sf") == pl.col(
        "gpu"
    ).n_unique().over("dataset")
    return (
        df.with_columns(
            pl.when(is_common_sf)
            .then(pl.col("sf"))
            .max()
            .over("dataset")
            .alias("_largest_common_sf")
        )
        .filter(pl.col("sf").eq_missing(pl.col("_largest_common_sf")))
        .drop("_largest_common_sf")
    )


def log2_ticks(max_value: float) -> list[int]:
    ticks = [1]
    while ticks[-1] < max_value:
        ticks.append(ticks[-1] * 2)
    return ticks


def _sink(filename: str, config: Configuration) -> grapher.GraphSink:
    return grapher.GraphSink(
        filename=filename,
        graph_type=config.graph_type,
        out_dir=os.path.join(config.output_dir, "figures"),
        dpi=300,
    )


RIDGE_MATCH_REFERENCE_GPU = "gh200"

# Matplotlib's default C0/C1, pinned so the crossing-point labels can be drawn
# in the same colour as their series.
GPU_COLORS = {"l4": "#1f77b4", "gh200": "#ff7f0e"}


# Also the presentation order of the panels.
DATASET_LABELS = {
    "tpch": "TPC-H",
    "ssb": "SSB",
    "clickbench": "ClickBench",
    "h2o": "H2O",
}


def _paper_dataset_label(dataset: str, sf: int | None) -> str:
    name = DATASET_LABELS.get(dataset, dataset)
    if sf is None:
        return name
    if sf >= 1_000_000:
        return f"{name} {sf // 1_000_000}M"
    return f"{name} SF{sf}"


def filter_common_queries(df: pl.LazyFrame) -> pl.LazyFrame:
    # Three ClickBench queries (23, 27, 29) only run on the GH200 -- they OOM
    # on the L4's 24 GB. Q29 alone is 30% of GH200 ClickBench kernel time and
    # is 97% memory bound, so leaving it in makes the two GPUs' bound splits
    # incomparable.
    return df.filter(
        pl.col("gpu").n_unique().over("dataset", "sf", "query")
        == pl.col("gpu").n_unique()
    )


def base_kernels(config: Configuration) -> pl.LazyFrame:
    # postprocess.py already picked one run per benchmark point -- including
    # per sweep point, since sm_clock_mhz is one of its benchmark coordinates
    # -- so there is no repetition to choose here. The ncu_roofline counters
    # are null for kernels that capture did not reach.
    return (
        pl.scan_parquet(os.path.join(config.input_dir, "kernels.parquet"))
        .join(_sm_counts(config), on="gpu")
        .filter(
            pl.col("gpu").is_in(DEFAULT_GPUS)
            & pl.col("rf_inst_count").is_not_null()
            & pl.col("rf_sm_clock_hz").is_not_null()
            & (pl.col("rf_dram_sectors") > 0)
            & (pl.col("nsys_time_ns") > 0)
        )
    )


def _sm_counts(config: Configuration) -> pl.LazyFrame:
    # A hardware constant, so it lives in the system table rather than being
    # repeated on every kernel row.
    return pl.scan_parquet(
        os.path.join(config.input_dir, "system.parquet")
    ).select(pl.col("id").alias("gpu"), pl.col("sm_count").cast(pl.Float64))


def _measured_clock_lf(klf: pl.LazyFrame) -> pl.LazyFrame:
    # Neither GPU actually reaches the clock it is locked to at the top of the
    # sweep: the L4 delivers 1675 of 2040 MHz and the GH200 1821 of 1980. Using
    # the requested clock would place the top sweep points at a ridge the
    # hardware never ran at, and would disagree with the roofline peaks the
    # rest of the paper uses (those are derived from measured clocks too).
    return klf.group_by("gpu", "sm_clock_mhz").agg(
        (
            (pl.col("rf_sm_clock_hz") * pl.col("nsys_time_ns")).sum()
            / pl.col("nsys_time_ns").sum()
        ).alias("measured_clock_hz")
    )


def _bound_classified_lf(config: Configuration) -> pl.LazyFrame:
    # Peak instruction throughput scales with the SM clock but DRAM bandwidth
    # does not, so sweeping the SM clock walks the roofline ridge across the
    # intensity axis: ridge = ipc_per_sm * sm_count * clock / peak_sectors_per_s.
    # Everything else -- architecture, SM count, cache capacity, thread
    # capacity, generated code -- is held fixed by construction.
    gpu_peak_bw = pl.DataFrame(
        {
            "gpu": list(GPUS.keys()),
            "peak_sectors_per_s": [
                GPUS[g].max_memory_bandwidth_bs / SECTOR_SIZE_B for g in GPUS
            ],
        }
    ).lazy()

    klf = filter_common_queries(filter_largest_common_size(base_kernels(config)))

    return (
        klf.join(gpu_peak_bw, on="gpu")
        .join(_measured_clock_lf(klf), on=["gpu", "sm_clock_mhz"])
        .with_columns(
            (
                pl.col("rf_max_ipc_per_sm")
                * pl.col("sm_count")
                * pl.col("measured_clock_hz")
                / pl.col("peak_sectors_per_s")
            ).alias("ridge"),
        )
        .with_columns(
            (pl.col("rf_intensity_dram") < pl.col("ridge")).alias("memory_bound"),
            # The runtime the roofline predicts for this kernel: whichever of
            # its two roofs it would hit first if it executed at peak. Note
            # that `memory_bound` holds exactly when the DRAM term is the
            # larger of the two, so weighting by this does not change the
            # classification, only what each kernel is worth. It carries no
            # execution speed at all, so every latency, occupancy and
            # memory-level-parallelism effect drops out.
            pl.max_horizontal(
                pl.col("rf_inst_count")
                / (
                    pl.col("rf_max_ipc_per_sm")
                    * pl.col("sm_count")
                    * pl.col("measured_clock_hz")
                ),
                pl.col("rf_dram_sectors") / pl.col("peak_sectors_per_s"),
            ).alias("roofline_duration"),
        )
    )


def _bound_split_lf(config: Configuration) -> pl.LazyFrame:
    return (
        _bound_classified_lf(config)
        .group_by("gpu", "dataset", "sf", "sm_clock_mhz")
        .agg(
            (
                pl.col("nsys_time_ns").filter("memory_bound").sum()
                / pl.col("nsys_time_ns").sum()
            ).alias("memory_bound_share"),
            (
                pl.col("roofline_duration").filter("memory_bound").sum()
                / pl.col("roofline_duration").sum()
            ).alias("memory_bound_projected_share"),
            pl.col("ridge").first(),
            pl.col("measured_clock_hz").first(),
        )
    )


@dataclass
class BoundSplitSeries:
    column: str
    label: str
    linestyle: str
    alpha: float


# Solid line is Table 6's quantity, weighted by kernel time. The dotted line
# counts each kernel launch once: it shares no term with the intensity that
# does the classifying (unlike weighting by instructions or DRAM sectors) and
# carries no execution speed (unlike time), so it is the one neutral weight.
TIME_LABEL = "measured"
PROJECTED_LABEL = "projected"
BOUND_SPLIT_PANEL_INCHES = 1.9
BOUND_SPLIT_SERIES = [
    BoundSplitSeries("memory_bound_share", TIME_LABEL, "-", 1.0),
    BoundSplitSeries("memory_bound_projected_share", PROJECTED_LABEL, (0, (4, 1.5)), 0.55),
]
BOUND_SPLIT_PROJECTED_DATASETS = {"h2o"}


def _bound_split_series(dataset: str) -> list[BoundSplitSeries]:
    if dataset in BOUND_SPLIT_PROJECTED_DATASETS:
        return BOUND_SPLIT_SERIES
    return [BOUND_SPLIT_SERIES[0]]

# The crossing percentages go in a block in the empty top-left corner rather
# than beside the guide, because four numbers at one x position collide once
# both series are time-weighted and therefore close together.
BOUND_SPLIT_LABEL_FONTSIZE = 7
BOUND_SPLIT_LABEL_HEIGHT = BOUND_SPLIT_LABEL_FONTSIZE / 72 / BOUND_SPLIT_PANEL_INCHES


def _crossing_rows(
    ds_df: pl.DataFrame, gpus: list[str], reference_ridge: float
) -> dict[str, dict]:
    return {
        gpu: ds_df.filter(pl.col("gpu") == gpu)
        .sort((pl.col("ridge").log() - np.log(reference_ridge)).abs())
        .row(0, named=True)
        for gpu in gpus
    }


BOUND_SPLIT_CORNER_ORIGIN = (0.05, 0.97)
BOUND_SPLIT_CORNER_ROW_HEIGHT = BOUND_SPLIT_LABEL_HEIGHT + 0.04
BOUND_SPLIT_SEPARATOR_COLOR = "0.35"

# Column widths are measured rather than guessed, so the block stays tight
# whether a value is "5%" or "51%". These are DejaVu Sans advances in em; bold
# is a few percent wider.
BOUND_SPLIT_GLYPH_EM = {"%": 0.95, "|": 0.34}
BOUND_SPLIT_DIGIT_EM = 0.64
BOUND_SPLIT_BOLD_WIDENING = 1.05
BOUND_SPLIT_CORNER_TIGHT_GAP = 0.2


def _text_width(text: str, bold: bool) -> float:
    em = BOUND_SPLIT_LABEL_FONTSIZE / 72 / BOUND_SPLIT_PANEL_INCHES
    advances = sum(
        BOUND_SPLIT_GLYPH_EM.get(character, BOUND_SPLIT_DIGIT_EM) for character in text
    )
    return advances * em * (BOUND_SPLIT_BOLD_WIDENING if bold else 1.0)


def _draw_crossing_labels(
    ax_def: grapher.GraphAxDefinition,
    crossings: dict[str, dict],
    gpus: list[str],
    series: list[BoundSplitSeries],
) -> None:
    # `gpus` arrives in x-axis order, so the two values in a row read in the
    # same order as the lines they belong to.
    # One block in the empty top-left corner: a row per series, each reading
    # "L4 | GH200". Nothing can collide, and putting the two GPUs on the same
    # row makes the cross-GPU gap the thing the eye lands on -- which is the
    # comparison the figure exists to make. The cost is that the numbers no
    # longer sit next to the points they describe.
    origin_x, origin_y = BOUND_SPLIT_CORNER_ORIGIN
    rows = [
        (entry, [round(crossings[gpu][entry.column] * 100) for gpu in gpus])
        for entry in series
    ]
    bold = any(entry.linestyle == "-" for entry, _ in rows)
    em = BOUND_SPLIT_LABEL_FONTSIZE / 72 / BOUND_SPLIT_PANEL_INCHES
    tight = BOUND_SPLIT_CORNER_TIGHT_GAP * em
    # Both rows share one set of column positions, sized by the widest entry in
    # each column, so the separators line up down the block.
    first_width = max(_text_width(f"{v[0]}%", bold) for _, v in rows)
    separator_x = first_width + tight
    second_x = separator_x + _text_width("|", False) + tight

    for row, (entry, values) in enumerate(rows):
        y = origin_y - row * BOUND_SPLIT_CORNER_ROW_HEIGHT
        weight = "bold" if entry.linestyle == "-" else "normal"
        cells = [
            (separator_x - tight, "right", f"{values[0]}%", GPU_COLORS[gpus[0]], weight),
            (separator_x, "left", "|", BOUND_SPLIT_SEPARATOR_COLOR, "normal"),
            (second_x, "left", f"{values[1]}%", GPU_COLORS[gpus[1]], weight),
        ]
        for offset, align, text, color, cell_weight in cells:
            ax_def.draw_text(
                text,
                origin_x + offset,
                y,
                color=color,
                fontsize=BOUND_SPLIT_LABEL_FONTSIZE,
                fontweight=cell_weight,
                ha=align,
                va="top",
                coords="axes",
            )


def bound_split_ridge_plot(config: Configuration) -> None:
    df = _bound_split_lf(config).sort("gpu", "dataset", "ridge").collect()

    gpus = discover_gpus(df.lazy())
    # Left to right along the x axis: the GPU whose sweep reaches the lower
    # ridges is drawn on the left, so its number comes first in the labels.
    gpus_by_ridge = sorted(
        gpus, key=lambda gpu: df.filter(pl.col("gpu") == gpu)["ridge"].max()
    )
    datasets = discover_datasets(df.lazy())
    reference_ridge = df.filter(pl.col("gpu") == RIDGE_MATCH_REFERENCE_GPU)["ridge"].max()
    x_limits = (df["ridge"].min() / 1.3, df["ridge"].max() * 1.3)

    gd = grapher.GraphDefinition(
        sink=_sink("bound_split_ridge", config),
        n=len(datasets),
        cols=len(datasets),
        figsize=(BOUND_SPLIT_PANEL_INCHES, BOUND_SPLIT_PANEL_INCHES),
        x_axis_title="Roofline Ridge Position (Instructions / DRAM Sector)",
    )
    axes = list(gd.iter_axes())

    for i, dataset in enumerate(datasets):
        ds_df = df.filter(pl.col("dataset") == dataset)
        ax_def = grapher.GraphAxDefinition(
            ax=axes[i],
            title=_paper_dataset_label(dataset, ds_df["sf"][0]),
            y_axis_title="Memory Bound" if i == 0 else None,
            show_y_labels=i == 0,
            x_scale="log2",
            x_limits=x_limits,
            x_ticks=log2_ticks(x_limits[1]),
            y_limits=(0, 1),
            show_y_axis_as_percentages=True,
            #show_x_ticker_lines=True,
            #show_y_ticker_lines=True,
        )
        for entry in _bound_split_series(dataset):
            ax_def.draw_as_line(
                [
                    grapher.XYData(
                        ds_df.filter(pl.col("gpu") == gpu), "ridge", entry.column, gpu.upper()
                    )
                    for gpu in gpus
                ],
                marker="o",
                marker_size=2.5,
                colors=[GPU_COLORS[gpu] for gpu in gpus],
                linestyles=entry.linestyle,
                linewidths=1.6 if entry.linestyle == "-" else 1.3,
            )
            for line in ax_def.ax.get_lines()[-len(gpus):]:
                line.set_alpha(entry.alpha)

        ax_def.draw_vertical_line(
            reference_ridge, color="#888888", linestyle="--", linewidth=0.9
        )
        _draw_crossing_labels(
            ax_def,
            _crossing_rows(ds_df, gpus, reference_ridge),
            gpus_by_ridge,
            _bound_split_series(dataset),
        )

    line = lambda **kwargs: matplotlib.lines.Line2D([], [], **kwargs)
    # Same x-axis order as the crossing labels, so the legend, the labels and
    # the lines all read left to right the same way.
    handles = [
        line(color=GPU_COLORS[gpu], linewidth=1.6, label=gpu.upper())
        for gpu in gpus_by_ridge
    ]
    handles += [
        line(color="0.35", linewidth=1.6 if e.linestyle == "-" else 1.3,
             linestyle=e.linestyle, label=e.label)
        for e in BOUND_SPLIT_SERIES
    ]
    legend = gd.fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncols=len(handles),
        fontsize=6,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
    )
    # The solid series is bold everywhere it is written as a number, so its
    # legend entry is bold too.
    for text in legend.get_texts():
        if text.get_text() == TIME_LABEL:
            text.set_fontweight("bold")

    gd.process()


if __name__ == "__main__":
    plotting_functions = {
        "bound_split_ridge": bound_split_ridge_plot,
    }
    parser = argparse.ArgumentParser(prog="program", description=__doc__)

    parser.add_argument(
        "input_dir", type=str, help="Postprocessed clock-sweep directory"
    )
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

    plotting_function(Configuration.from_args(args))
