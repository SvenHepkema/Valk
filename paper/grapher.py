import os
import math
from typing import Any, Callable, Generator, Sequence

import enum

import polars as pl
import numpy as np

from dataclasses import dataclass, field

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.path import Path
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, Normalize, LogNorm
from matplotlib.cm import ScalarMappable

DEFAULT_FIG_SIZE = (3, 3)

COLOR_SET = [
    "tab:blue",
    "tab:orange",
    "tab:red",
    "tab:green",
    "tab:pink",
    "tab:purple",
    "tab:brown",
    "tab:olive",
    "tab:gray",
    "tab:cyan",
]


class GraphType(enum.Enum):
    PNG = "png"
    SVG = "svg"
    EPS = "eps"
    PDF = "pdf"
    SHOW = "show"


@dataclass
class GraphSink:
    filename: str | None
    graph_type: GraphType
    dpi: int = 100
    out_dir: str = ""

    def __post_init__(self) -> None:
        if self.graph_type != GraphType.SHOW:
            assert self.filename
            assert "." not in self.filename, "No extensions in filename"

    def flush(self, fig: Any) -> None:
        if self.graph_type == GraphType.SHOW:
            plt.show()
        else:
            assert self.filename
            format = self.graph_type.value
            path = os.path.join(self.out_dir, self.filename + f".{format}")
            fig.savefig(path, format=format, bbox_inches="tight", dpi=self.dpi)
            print(f"Wrote figure to {path}")

####################
#
# User-facing data input types
#
# These are the types users construct to feed data into plotting functions.
# Each type has a clear contract on what the source dataframe must look like.
#
####################


@dataclass
class SingleDimensionData:
    source: pl.DataFrame
    value_col: str
    label: str

    def __post_init__(self) -> None:
        assert self.value_col in self.source.columns, (
            f"Column '{self.value_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.source.height > 0, "Source dataframe must not be empty"

    def values(self) -> list[Any]:
        return self.source[self.value_col].to_list()


@dataclass
class XYData:
    """Input for line plots and scatter plots.

    Contract:
        - source must contain columns named x_col and y_col.
        - Both columns must contain numeric values.
        - Each row is one data point: (x_col, y_col) form a coordinate pair.
        - No aggregation is performed; the data is plotted as-is.
    """

    source: pl.DataFrame
    x_col: str
    y_col: str
    label: str

    def __post_init__(self) -> None:
        assert self.x_col in self.source.columns, (
            f"Column '{self.x_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.y_col in self.source.columns, (
            f"Column '{self.y_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.source.height > 0, "Source dataframe must not be empty"

    def x_values(self) -> list[Any]:
        return self.source[self.x_col].to_list()

    def y_values(self) -> list[Any]:
        return self.source[self.y_col].to_list()


@dataclass
class CategoricalData:
    """Input for bar charts, grouped bar charts, and stacked bar charts.

    Contract:
        - source must contain columns named category_col and value_col.
        - source must be pre-aggregated: exactly one row per unique category.
        - category_col contains the category labels (x-axis tick labels).
        - value_col contains the numeric value for each category (y-axis).
        - The caller is responsible for aggregation before constructing this.
    """

    source: pl.DataFrame
    category_col: str
    value_col: str
    label: str

    def __post_init__(self) -> None:
        assert self.category_col in self.source.columns, (
            f"Column '{self.category_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.value_col in self.source.columns, (
            f"Column '{self.value_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.source.height > 0, "Source dataframe must not be empty"

        n_unique = self.source[self.category_col].n_unique()
        n_rows = self.source.height
        assert n_unique == n_rows, (
            f"Source must have exactly one row per category. "
            f"Got {n_rows} rows but {n_unique} unique categories in '{self.category_col}'"
        )

    def categories(self) -> list[Any]:
        return self.source[self.category_col].to_list()

    def values(self) -> list[Any]:
        return self.source[self.value_col].to_list()

    @staticmethod
    def assert_all_categories_match(data_list: list["CategoricalData"]) -> None:
        """Assert that all CategoricalData in the list share the same categories."""
        assert len(data_list) > 0
        reference_categories = data_list[0].categories()
        for entry in data_list[1:]:
            assert entry.categories() == reference_categories, (
                f"Category mismatch: expected {reference_categories}, "
                f"got {entry.categories()} in series '{entry.label}'"
            )


@dataclass
class DistributionData:
    """Input for box plots.

    Contract:
        - source must contain columns named category_col and value_col.
        - source is raw, unaggregated data: many rows per category are expected.
        - Each unique value in category_col produces one box in the plot.
        - value_col contains the raw numeric values that form the distribution.
    """

    source: pl.DataFrame
    category_col: str
    value_col: str

    def __post_init__(self) -> None:
        assert self.category_col in self.source.columns, (
            f"Column '{self.category_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.value_col in self.source.columns, (
            f"Column '{self.value_col}' not found in dataframe. "
            f"Available: {self.source.columns}"
        )
        assert self.source.height > 0, "Source dataframe must not be empty"

    def category_labels(self) -> list[Any]:
        return self.source[self.category_col].unique(maintain_order=True).to_list()

    def values_per_category(self) -> list[list[Any]]:
        labels = self.category_labels()
        return [
            self.source.filter(pl.col(self.category_col) == label)[
                self.value_col
            ].to_list()
            for label in labels
        ]


def _sorted_unique(values: list[Any]) -> list[Any]:
    """Numeric-aware sort of unique values, falling back to string sort.

    So scale factors 1, 3, 10, 30, 100 sort numerically rather than
    lexicographically, but arbitrary string labels still sort sensibly.
    """
    uniq = list(set(values))
    try:
        return sorted(uniq, key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(uniq, key=str)


def _first_seen_unique(values: list[Any]) -> list[Any]:
    seen: dict[Any, None] = {}
    for v in values:
        if v not in seen:
            seen[v] = None
    return list(seen.keys())


@dataclass
class TableData:
    """Input for matrix / heatmap tables (see TableAxDefinition.draw_table).

    Contract:
        - source must contain columns named row_col, col_col, value_col.
        - Each row is one cell: (row_col, col_col) -> value_col.
        - At most one row per (row_col, col_col) pair is expected; the last
          occurrence wins if duplicates exist.
        - (row, col) pairs absent from `source` are rendered as empty cells.
          No "status" semantics are imposed: a cell either has a value or it
          does not.
        - row_order / col_order control axis ordering:
            "sorted"     -> numeric-aware sort (default)
            "first_seen" -> order of first appearance in the source
            list[Any]    -> explicit ordering (values not present are dropped)
    """

    source: pl.DataFrame
    row_col: str
    col_col: str
    value_col: str
    row_order: str | Sequence[Any] = "sorted"
    col_order: str | Sequence[Any] = "sorted"

    def __post_init__(self) -> None:
        for col in (self.row_col, self.col_col, self.value_col):
            assert col in self.source.columns, (
                f"Column '{col}' not found in dataframe. "
                f"Available: {self.source.columns}"
            )
        assert self.source.height > 0, "Source dataframe must not be empty"

    def _ordered(self, values: list[Any], order: str | Sequence[Any]) -> list[Any]:
        if isinstance(order, str):
            if order == "sorted":
                return _sorted_unique(values)
            if order == "first_seen":
                return _first_seen_unique(values)
            raise ValueError(f"Unknown ordering '{order}'")
        present = set(values)
        return [v for v in order if v in present]

    def row_labels(self) -> list[Any]:
        return self._ordered(self.source.get_column(self.row_col).to_list(), self.row_order)

    def col_labels(self) -> list[Any]:
        return self._ordered(self.source.get_column(self.col_col).to_list(), self.col_order)

    def grid(self) -> tuple[list[Any], list[Any], list[list[Any]]]:
        """Return (row_labels, col_labels, values).

        `values[i][j]` is the cell at (row i, col j), or None if that
        (row, col) pair is absent from the source.
        """
        rows = self.row_labels()
        cols = self.col_labels()
        r_index = {r: i for i, r in enumerate(rows)}
        c_index = {c: j for j, c in enumerate(cols)}

        values: list[list[Any]] = [[None] * len(cols) for _ in rows]
        for r, c, v in zip(
            self.source.get_column(self.row_col).to_list(),
            self.source.get_column(self.col_col).to_list(),
            self.source.get_column(self.value_col).to_list(),
        ):
            if r in r_index and c in c_index:
                values[r_index[r]][c_index[c]] = v
        return rows, cols, values


####################
#
# Colour scales for tables / heatmaps
#
# A ColorScale maps a numeric cell value onto an RGB(A) colour. Scales are
# fitted once over the whole table's valid values (global normalisation) and
# then queried per cell. Stops may be given as matplotlib colours or as OKLCH
# triples; OKLCH interpolation gives perceptually-matched arms (e.g. a red and
# a green that read as equally saturated at equal lightness), which sRGB does
# not.
#
####################


@dataclass
class OKLCH:
    """A colour in OKLCH (lightness 0..1, chroma, hue in degrees)."""

    l: float
    c: float
    h: float

    def to_rgb(self) -> tuple[float, float, float]:
        return oklch_to_srgb(self.l, self.c, self.h)


def oklch_to_srgb(l: float, c: float, h: float) -> tuple[float, float, float]:
    """Convert OKLCH to gamma-encoded sRGB in [0, 1], clipped to gamut."""
    h_rad = math.radians(h)
    a = c * math.cos(h_rad)
    b = c * math.sin(h_rad)

    l_ = l + 0.3963377774 * a + 0.2158037573 * b
    m_ = l - 0.1055613458 * a - 0.0638541728 * b
    s_ = l - 0.0894841775 * a - 1.2914855480 * b

    l3, m3, s3 = l_**3, m_**3, s_**3

    lr = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    lg = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    lb = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3

    def gamma(x: float) -> float:
        x = min(max(x, 0.0), 1.0)
        if x <= 0.0031308:
            return 12.92 * x
        return 1.055 * (x ** (1 / 2.4)) - 0.055

    return (gamma(lr), gamma(lg), gamma(lb))


def _to_rgb(color: Any) -> tuple[float, float, float]:
    if isinstance(color, OKLCH):
        return color.to_rgb()
    return tuple(matplotlib.colors.to_rgb(color))  # type: ignore[return-value]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _interp_stops(stops: Sequence[Any], t: float) -> tuple[float, float, float]:
    """Interpolate a colour at position t in [0, 1] across a list of stops.

    If every stop is an OKLCH, interpolation happens in OKLCH space (then
    converts to sRGB); otherwise it happens in sRGB. OKLCH interpolation keeps
    perceptual lightness/chroma even and matches the web prototype.
    """
    t = min(max(t, 0.0), 1.0)
    n = len(stops)
    if n == 1:
        return _to_rgb(stops[0])
    pos = t * (n - 1)
    i = min(int(pos), n - 2)
    local = pos - i
    a, b = stops[i], stops[i + 1]
    if isinstance(a, OKLCH) and isinstance(b, OKLCH):
        return oklch_to_srgb(
            _lerp(a.l, b.l, local),
            _lerp(a.c, b.c, local),
            _lerp(a.h, b.h, local),
        )
    ar, ag, ab = _to_rgb(a)
    br, bg, bb = _to_rgb(b)
    return (_lerp(ar, br, local), _lerp(ag, bg, local), _lerp(ab, bb, local))


class ColorScale:
    """Maps a numeric value to an RGB colour. Subclasses implement fit/rgb."""

    def fit(self, values: Sequence[float]) -> None:
        raise NotImplementedError

    def rgb(self, value: Any) -> tuple[float, float, float] | None:
        raise NotImplementedError

    def colorbar_mappable(self, n: int = 256) -> ScalarMappable | None:
        """A matplotlib ScalarMappable approximating this scale, for colorbars.

        Returns None if the scale cannot be sampled (e.g. never fitted).
        """
        return None


class SequentialScale(ColorScale):
    """A one-directional gradient across `stops`, optionally log-spaced.

    Lower values map to the first stop, higher to the last (set reverse=True
    to flip). vmin/vmax pin the domain; otherwise it is taken from the data.
    """

    def __init__(
        self,
        stops: Sequence[Any],
        log: bool = False,
        reverse: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        assert len(stops) >= 2, "A sequential scale needs at least two stops"
        self.stops = list(stops)
        self.log = log
        self.reverse = reverse
        self._vmin = vmin
        self._vmax = vmax
        self._lo = 0.0
        self._hi = 1.0
        self._dmin = 0.0
        self._dmax = 1.0

    def fit(self, values: Sequence[float]) -> None:
        arr = np.asarray([float(v) for v in values], dtype=float)
        if self.log:
            arr = arr[arr > 0]
        if arr.size == 0:
            return
        dmin = self._vmin if self._vmin is not None else float(arr.min())
        dmax = self._vmax if self._vmax is not None else float(arr.max())
        self._dmin, self._dmax = dmin, dmax
        lo = math.log(dmin) if self.log else dmin
        hi = math.log(dmax) if self.log else dmax
        if hi <= lo:
            hi = lo + 1e-9
        self._lo, self._hi = lo, hi

    def _t(self, value: float) -> float | None:
        if self.log and value <= 0:
            return None
        x = math.log(value) if self.log else value
        t = (x - self._lo) / (self._hi - self._lo)
        t = min(max(t, 0.0), 1.0)
        return 1 - t if self.reverse else t

    def rgb(self, value: Any) -> tuple[float, float, float] | None:
        if value is None:
            return None
        t = self._t(float(value))
        if t is None:
            return None
        return _interp_stops(self.stops, t)

    def colorbar_mappable(self, n: int = 256) -> ScalarMappable | None:
        if self._hi <= self._lo:
            return None
        cmap = ListedColormap([_interp_stops(self.stops, i / (n - 1)) for i in range(n)])
        norm = LogNorm(self._dmin, self._dmax) if self.log else Normalize(self._dmin, self._dmax)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        return sm


class DivergingScale(ColorScale):
    """A diverging gradient anchored at `center` (white by default).

    Values above center ramp toward `high`, below toward `low`. Each arm is
    normalised against its own extent so the colour spread fills the data
    range on both sides independently. With log=True the ramp is linear in
    log-ratio to the center (natural for speedups, where 2x and 0.5x should
    be symmetric). `round_ndigits` rounds the value before colouring, so a
    cell printing exactly the center prints as the center colour.
    """

    def __init__(
        self,
        low: Any,
        mid: Any,
        high: Any,
        center: float = 0.0,
        log: bool = False,
        round_ndigits: int | None = None,
        gamma: float = 1.0,
        fixed_extent: float | None = None,
    ) -> None:
        self.low = low
        self.mid = mid
        self.high = high
        self.center = center
        self.log = log
        self.round_ndigits = round_ndigits
        self.gamma = gamma
        # When set, both arms use this extent (in the scale's own units:
        # log-ratio if log else linear distance from center) instead of each
        # arm normalising against its own data extent. This ties the two sides
        # to one shared magnitude, so e.g. a lone small regression is coloured
        # on the same scale as the largest improvement rather than saturating.
        self.fixed_extent = fixed_extent
        self._up = 0.0
        self._down = 0.0
        self._dmin = center
        self._dmax = center

    def _ratio(self, value: float) -> float | None:
        v = value
        if self.round_ndigits is not None:
            v = round(v, self.round_ndigits)
        if self.log:
            if v <= 0 or self.center <= 0:
                return None
            return math.log(v) - math.log(self.center)
        return v - self.center

    def fit(self, values: Sequence[float]) -> None:
        up = down = 0.0
        dmin = dmax = self.center
        for value in values:
            lg = self._ratio(float(value))
            if lg is None:
                continue
            if lg > up:
                up = lg
            elif -lg > down:
                down = -lg
            dmin = min(dmin, float(value))
            dmax = max(dmax, float(value))
        if self.fixed_extent is not None:
            up = down = self.fixed_extent
        self._up, self._down = up, down
        self._dmin, self._dmax = dmin, dmax

    def _ramp(self, t: float, arm: Any) -> tuple[float, float, float]:
        k = min(max(t, 0.0), 1.0) ** self.gamma
        return _interp_stops([self.mid, arm], k)

    def rgb(self, value: Any) -> tuple[float, float, float] | None:
        if value is None:
            return None
        lg = self._ratio(float(value))
        if lg is None:
            return None
        if lg == 0 or (self._up == 0 and self._down == 0):
            return _to_rgb(self.mid)
        if lg > 0:
            return self._ramp(lg / self._up, self.high) if self._up > 0 else _to_rgb(self.mid)
        return self._ramp(-lg / self._down, self.low) if self._down > 0 else _to_rgb(self.mid)

    def colorbar_mappable(self, n: int = 256) -> ScalarMappable | None:
        if self._dmax <= self._dmin:
            return None
        xs = np.linspace(self._dmin, self._dmax, n)
        colors = [self.rgb(float(x)) or _to_rgb(self.mid) for x in xs]
        cmap = ListedColormap(colors)
        norm = Normalize(self._dmin, self._dmax)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        return sm


class ColorScales:
    """Ready-made scales. Reproduce the overview-matrix colours by default."""

    @staticmethod
    def execution_time(reverse: bool = False) -> SequentialScale:
        # Faster (smaller) = pale, slower (larger) = vivid blue, log-spaced.
        return SequentialScale(
            [OKLCH(0.985, 0.0, 255), OKLCH(0.66, 0.13, 255)],
            log=True,
            reverse=reverse,
        )

    @staticmethod
    def speedup(center: float = 1.0) -> DivergingScale:
        # Parity = white, faster = green, slower = red, symmetric in log-ratio.
        return DivergingScale(
            low=OKLCH(0.66, 0.13, 25),
            mid=OKLCH(0.985, 0.0, 150),
            high=OKLCH(0.66, 0.135, 150),
            center=center,
            log=True,
            round_ndigits=2,
        )

    @staticmethod
    def speedup_green(center: float = 1.0) -> DivergingScale:
        # One-sided speedup: at/below parity = white, faster = green. The "slower"
        # arm is white too, so sub-1x cells (usually small-query noise) don't shout
        # in red.
        white = OKLCH(0.985, 0.0, 150)
        return DivergingScale(
            low=white,
            mid=white,
            high=OKLCH(0.66, 0.135, 150),
            center=center,
            log=True,
            round_ndigits=2,
        )

    @staticmethod
    def error(center: float = 1.0) -> DivergingScale:
        return DivergingScale(
            low=OKLCH(0.66, 0.13, 25),
            mid=OKLCH(0.985, 0.0, 150),
            high=OKLCH(0.66, 0.13, 25),
            center=center,
            log=True,
            round_ndigits=2,
        )

    @staticmethod
    def sequential(color: Any, log: bool = False, reverse: bool = False) -> SequentialScale:
        return SequentialScale([(1.0, 1.0, 1.0), color], log=log, reverse=reverse)

    @staticmethod
    def diverging(
        low: Any,
        high: Any,
        center: float = 0.0,
        log: bool = False,
        fixed_extent: float | None = None,
    ) -> DivergingScale:
        return DivergingScale(
            low=low, mid=(1.0, 1.0, 1.0), high=high, center=center, log=log,
            fixed_extent=fixed_extent,
        )


@dataclass
class Aggregator:
    """A reduction over a list of cell values, for table margins."""

    reduce: Callable[[list[float]], float]
    label: str


class Aggregators:
    @staticmethod
    def _finite(values: list[float]) -> list[float]:
        return [float(v) for v in values if v is not None and math.isfinite(float(v))]

    @staticmethod
    def sum(label: str = "Sum") -> Aggregator:
        return Aggregator(lambda xs: float(np.sum(Aggregators._finite(xs))), label)

    @staticmethod
    def mean(label: str = "Mean") -> Aggregator:
        def r(xs: list[float]) -> float:
            f = Aggregators._finite(xs)
            return float(np.mean(f)) if f else float("nan")
        return Aggregator(r, label)

    @staticmethod
    def geometric_mean(label: str = "Geo. mean") -> Aggregator:
        def r(xs: list[float]) -> float:
            f = [v for v in Aggregators._finite(xs) if v > 0]
            return float(math.exp(np.mean(np.log(f)))) if f else float("nan")
        return Aggregator(r, label)


####################
#
# Graph layout and axis definition (backend)
#
####################

@dataclass(kw_only=True)
class LegendDefinition:
    loc: str = 'best'
    fontsize: int | float = 12
    markerscale: float = 1.0
    ncols: int = 1
    frameon: bool | None = None
    bbox_to_anchor: tuple[float, float] | None = None
    handlelength: float | None = None
    columnspacing: float | None = None

    def as_kwargs(self) -> dict:
        kwargs = {
            "loc": self.loc,
            "fontsize": self.fontsize,
            "markerscale": self.markerscale,
            "ncols": self.ncols,
        }
        for key in ("frameon", "bbox_to_anchor", "handlelength", "columnspacing"):
            value = getattr(self, key)
            if value is not None:
                kwargs[key] = value
        return kwargs

class GraphDefinition:
    cols: int
    rows: int
    fig: Any
    axes: list[list[Any]]
    sink: GraphSink
    title: str | None
    x_axis_title: str | None
    y_axis_title: str | None

    def __init__(
        self,
        sink: GraphSink,
        n: int,
        cols: int = 1,
        figsize: list[tuple[int | float, int | float]] | tuple[int | float, int | float] = DEFAULT_FIG_SIZE,
        title: str | None = None,
        x_axis_title: str | None = None,
        y_axis_title: str | None = None,
    ) -> None:
        assert n > 0
        assert cols > 0
        self.sink = sink
        self.cols = cols
        self.rows = math.ceil(n / cols)

        if isinstance(figsize, tuple):
            col_widths  = [figsize[0]] * self.cols
            row_heights = [figsize[1]] * self.rows
        else:
            padded = (figsize + [figsize[-1]] * (self.rows * self.cols - len(figsize)))
            grid   = [padded[r * self.cols:(r + 1) * self.cols] for r in range(self.rows)]
            col_widths  = [max(grid[r][c][0] for r in range(self.rows)) for c in range(self.cols)]
            row_heights = [max(grid[r][c][1] for c in range(self.cols)) for r in range(self.rows)]

        self.fig, self.axes = plt.subplots(
            self.rows,
            self.cols,
            figsize=(sum(col_widths), sum(row_heights)),
            gridspec_kw={"width_ratios": col_widths, "height_ratios": row_heights},
            squeeze=False,
            constrained_layout=True,
        )

        self.title = title
        if self.title:
            self.fig.suptitle(self.title)

        self.x_axis_title = x_axis_title
        if self.x_axis_title:
            self.fig.supxlabel(self.x_axis_title)

        self.y_axis_title = y_axis_title
        if self.y_axis_title:
            self.fig.supylabel(self.y_axis_title)

    def iter_axes(self, with_coordinates: bool=False) -> Generator[Any, None, None]:
        for row in range(self.rows):
            for col in range(self.cols):
                if with_coordinates:
                    yield self.axes[row][col], col, row
                else:
                    yield self.axes[row][col]

    def draw_figure_legend(
        self, legend: LegendDefinition, from_ax: Any = None
    ) -> "GraphDefinition":
        handles, labels = (
            from_ax if from_ax is not None else self.axes[0][0]
        ).get_legend_handles_labels()
        self.fig.legend(handles, labels, **legend.as_kwargs())
        return self

    def process(self) -> None:
        self.sink.flush(self.fig)


@dataclass
class _BaseAxDefinition:
    """Fields shared by every kind of single-axes definition.

    Both GraphAxDefinition and TableAxDefinition wrap one matplotlib `ax`
    (obtained from GraphDefinition.iter_axes()) and share the title / axis
    titles / label-visibility knobs below.
    """

    ax: Any
    title: str | None = None
    x_axis_title: str | None = None
    y_axis_title: str | None = None
    show_x_labels: bool = True
    show_y_labels: bool = True


@dataclass
class GraphAxDefinition(_BaseAxDefinition):
    """Per-axes definition for conventional plots (lines, bars, scatter, ...).

    This is the former `AxDefinition`. It owns the value-axis machinery
    (scales, limits, percentages, gridlines) that does not apply to tables.
    """

    show_legend: bool | LegendDefinition = False

    # Font size of the x/y axis titles; None keeps the matplotlib default.
    x_axis_title_fontsize: float | None = None
    y_axis_title_fontsize: float | None = None

    # "linear", "log" (base 10), or "log2" (base 2).
    x_scale: str | None = None
    y_scale: str | None = None

    show_x_ticker_lines: bool = False
    show_y_ticker_lines: bool = False

    x_limits: tuple[int, int] | None = None
    y_limits: tuple[int, int] | None = None

    x_ticks: list[float | int | str] | None = None
    y_ticks: list[float | int | str] | None = None

    show_y_axis_as_percentages: bool = False

    def _apply_config(self) -> None:
        if self.title:
            self.ax.set_title(self.title)

        if self.x_axis_title:
            kwargs = {} if self.x_axis_title_fontsize is None else {"fontsize": self.x_axis_title_fontsize}
            self.ax.set_xlabel(self.x_axis_title, **kwargs)

        if self.y_axis_title:
            kwargs = {} if self.y_axis_title_fontsize is None else {"fontsize": self.y_axis_title_fontsize}
            self.ax.set_ylabel(self.y_axis_title, **kwargs)

        if self.show_legend is not False:
            options = self.show_legend.as_kwargs() if isinstance(self.show_legend, LegendDefinition) else {}
            kwargs = dict(
                frameon=True,
                facecolor="white",
                edgecolor="black",
                framealpha=1,
                fancybox=False,
            )
            kwargs.update(options)  # LegendDefinition overrides the house frame
            self.ax.legend(**kwargs)

        if not self.show_x_labels:
            self.ax.tick_params(axis="x", labelbottom=False)

        if not self.show_y_labels:
            self.ax.tick_params(axis="y", labelleft=False)

        if self.show_x_ticker_lines:
            self.ax.grid(True, axis='x', which='major', linestyle='-',  linewidth=0.6, color='gray', alpha=0.35)
            self.ax.grid(True, axis='x', which='minor', linestyle=':',  linewidth=0.4, color='gray', alpha=0.20)

        if self.show_y_ticker_lines:
            self.ax.grid(True, axis='y', which='major', linestyle='-',  linewidth=0.6, color='gray', alpha=0.35)
            self.ax.grid(True, axis='y', which='minor', linestyle=':',  linewidth=0.4, color='gray', alpha=0.20)

        if self.show_x_ticker_lines or self.show_y_ticker_lines:
            self.ax.set_axisbelow(True)

        if self.x_scale:
            if self.x_scale == "log2":
                self.ax.set_xscale("log", base=2)
            else:
                self.ax.set_xscale(self.x_scale)
        if self.x_limits:
            self.ax.set_xlim(self.x_limits)

        if self.x_ticks is not None:
            self._apply_ticks("x", self.x_ticks)

        if self.y_scale:
            if self.y_scale == "log2":
                self.ax.set_yscale("log", base=2)
            else:
                self.ax.set_yscale(self.y_scale)

        if self.y_limits:
            self.ax.set_ylim(self.y_limits)

        if self.y_ticks is not None:
            self._apply_ticks("y", self.y_ticks)

        if self.show_y_axis_as_percentages:
            self.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))

    def _apply_ticks(self, which: str, ticks: list[float | int | str]) -> None:
        """Pin explicit major ticks (and drop minor ticks) on the ``x`` or ``y``
        axis. Numeric ticks sit at their value with a plain numeric label; string
        ticks are categorical labels placed at 0, 1, 2, ... in order."""
        axis = self.ax.xaxis if which == "x" else self.ax.yaxis
        set_ticks = self.ax.set_xticks if which == "x" else self.ax.set_yticks

        numeric = all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in ticks)
        if numeric:
            set_ticks(list(ticks))
            axis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _pos: f"{v:g}")
            )
        else:
            set_ticks(range(len(ticks)))
            axis.set_major_formatter(
                matplotlib.ticker.FixedFormatter([str(t) for t in ticks])
            )
        set_ticks([], minor=True)

    def draw_as_line(
        self,
        data: list[XYData],
        use_x_as_ticks: bool = False,
        marker: str | None = None,
        marker_size: float | None = None,
        colors: list[str] | str | None = None,
        linewidths: list[float] | float | None = None,
        linestyles: list[str] | str | None = None,
    ) -> "GraphAxDefinition":
        def per_series(value: Any) -> list[Any]:
            return value if isinstance(value, list) else [value] * len(data)

        colors = per_series(colors)
        linewidths = per_series(linewidths)
        linestyles = per_series(linestyles)

        for i, series in enumerate(data):
            self.ax.plot(
                series.x_values(),
                series.y_values(),
                label=series.label,
                marker=marker,
                markersize=marker_size,
                color=colors[i],
                linewidth=linewidths[i],
                linestyle=linestyles[i],
            )

        if use_x_as_ticks:
            self.ax.set_xticks(data[0].x_values())

        self._apply_config()
        return self

    def draw_as_scatter(
        self,
        data: list[XYData],
        marker_symbols: list[str] | str | None = None,
        marker_sizes: list[float] | float | None = None,
        marker_colors: list[str] | str | None = None,
    ) -> "GraphAxDefinition":
        if marker_symbols is not None and not isinstance(marker_symbols, list):
            marker_symbols = [marker_symbols] * len(data)

        if marker_sizes is not None and not isinstance(marker_sizes, list):
            marker_sizes = [marker_sizes] * len(data)

        if marker_colors is not None and not isinstance(marker_colors, list):
            marker_colors = [marker_colors] * len(data)

        for i, series in enumerate(data):
            self.ax.scatter(
                series.x_values(),
                series.y_values(),
                label=series.label,
                marker=marker_symbols[i] if marker_symbols is not None else None,
                s=marker_sizes[i] if marker_sizes is not None else None,
                c=marker_colors[i] if marker_colors is not None else None,
            )

        self._apply_config()
        return self

    def draw_as_bar(self, data: list[CategoricalData]) -> "GraphAxDefinition":
        assert len(data) == 1, "Use draw_as_grouped_bar for multiple series"
        series = data[0]
        self.ax.bar(series.categories(), series.values(), label=series.label)

        self._apply_config()
        return self

    def draw_as_grouped_bar(
        self, data: list[CategoricalData], rotation_xticks: int = 0
    ) -> "GraphAxDefinition":
        assert len(data) > 0
        CategoricalData.assert_all_categories_match(data)

        categories = data[0].categories()
        n_groups = len(data)
        x = np.arange(len(categories))
        bar_width = 0.8 / n_groups

        for i, series in enumerate(data):
            offset = (i - n_groups / 2 + 0.5) * bar_width
            self.ax.bar(x + offset, series.values(), bar_width, label=series.label)

        self.ax.tick_params("x", rotation=rotation_xticks)
        self.ax.set_xticks(x)
        self.ax.set_xticklabels(
            categories, ha="right" if rotation_xticks != 0 else "center"
        )

        self._apply_config()
        return self

    def draw_as_stacked_bar(
        self,
        data: list[CategoricalData],
        normalize: bool = False,
    ) -> "GraphAxDefinition":
        assert len(data) > 0
        CategoricalData.assert_all_categories_match(data)

        if normalize:
            assert self.show_y_axis_as_percentages

        categories = data[0].categories()
        n_categories = len(categories)

        all_values = [series.values() for series in data]

        if normalize:
            totals = [
                sum(all_values[s][c] for s in range(len(data)))
                for c in range(n_categories)
            ]
            all_values = [
                [v / t if t != 0 else 0 for v, t in zip(series_vals, totals)]
                for series_vals in all_values
            ]

        bottoms = [0.0] * n_categories
        for i, series in enumerate(data):
            values = all_values[i]
            self.ax.bar(categories, values, bottom=bottoms, label=series.label)
            bottoms = [b + v for b, v in zip(bottoms, values)]

        self._apply_config()
        return self

    def draw_as_stacked_barh(
        self,
        data: list[CategoricalData],
        colors: list[str] | None = None,
        bar_height: float = 0.62,
        segment_edge_color: str | None = "white",
        segment_label_min: float | None = None,
        segment_label_colors: list[str] | str = "white",
        segment_label_fmt: Callable[[float], str] = lambda v: f"{v:.0f}",
        segment_label_fontsize: float = 7,
        category_label_fontsize: float | None = None,
        clean_category_axis: bool = True,
    ) -> "GraphAxDefinition":
        """Horizontal stacked bars: one bar per category (listed top to
        bottom), one stack segment per series. Segments at least
        ``segment_label_min`` wide get an in-bar value label (None disables
        labels); ``segment_edge_color`` draws a thin spacer between segments.
        ``clean_category_axis`` hides the category axis' spine and tick marks,
        the usual look for labelled bars."""
        assert len(data) > 0
        CategoricalData.assert_all_categories_match(data)

        if colors is None:
            colors = COLOR_SET[: len(data)]
        if not isinstance(segment_label_colors, list):
            segment_label_colors = [segment_label_colors] * len(data)

        categories = data[0].categories()
        # first category on top
        y_pos = np.arange(len(categories))[::-1]
        left = np.zeros(len(categories))
        for series, color, label_color in zip(data, colors, segment_label_colors):
            values = np.asarray(series.values(), dtype=float)
            self.ax.barh(
                y_pos,
                values,
                left=left,
                height=bar_height,
                color=color,
                label=series.label,
                edgecolor=segment_edge_color,
                linewidth=0.8 if segment_edge_color else 0.0,
            )
            if segment_label_min is not None:
                for y, x0, v in zip(y_pos, left, values):
                    if v >= segment_label_min:
                        self.ax.text(
                            x0 + v / 2,
                            y,
                            segment_label_fmt(v),
                            ha="center",
                            va="center",
                            fontsize=segment_label_fontsize,
                            color=label_color,
                        )
            left += values

        self.ax.set_yticks(y_pos)
        self.ax.set_yticklabels(categories, fontsize=category_label_fontsize)
        if clean_category_axis:
            self.ax.tick_params(axis="y", length=0)
            self.ax.spines["left"].set_visible(False)

        self._apply_config()
        return self

    def draw_as_boxplot(self, data: DistributionData) -> "GraphAxDefinition":
        labels = data.category_labels()
        values = data.values_per_category()

        self.ax.boxplot(values)
        self.ax.set_xticklabels(labels)

        self._apply_config()
        return self

    def draw_as_histogram(
        self,
        data: SingleDimensionData,
        bins: int | list[float] | np.ndarray = 20,
    ) -> "GraphAxDefinition":
        self.ax.hist(
            data.values(),
            bins=bins,
            label=data.label,
        )

        self._apply_config()
        return self

    def draw_as_weighted_histogram(
        self,
        data: XYData,
        bins: int | list[float] | np.ndarray = 20,
    ) -> "GraphAxDefinition":
        self.ax.hist(
            data.x_values(),
            bins=bins,
            weights=data.y_values(),
            label=data.label,
        )

        self._apply_config()
        return self

    def draw_horizontal_line(
        self,
        y_value: Any,
        offset_from_y_axis: float = 0.1,
        color: str | None = None,
        linestyle: str | None | tuple[int, tuple[int, int]] = None,
        linewidth: float | None = None,
        legend_label: str | None = None,
        float_label: str | None = None,
    ) -> "GraphAxDefinition":
        self.ax.axhline(
            y=y_value,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=legend_label,
        )
        if float_label:
            x_pos = (
                self.ax.get_xlim()[1] - self.ax.get_xlim()[0]
            ) * offset_from_y_axis + self.ax.get_xlim()[0]
            self.ax.text(
                x_pos,
                y_value * 1.13,
                float_label,
                color=color,
                fontsize="small",
                ha="left",
                va="top",
            )

        return self

    def draw_vertical_line(
        self,
        x_value: Any,
        offset_from_top: float = 0.9,
        color: str | None = None,
        linestyle: str | None | tuple[int, tuple[int, int]] = None,
        linewidth: float | None = None,
        legend_label: str | None = None,
        float_label: str | None = None,
    ) -> "GraphAxDefinition":
        self.ax.axvline(
            x=x_value,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=legend_label,
        )
        if float_label:
            y_pos = self.ax.get_ylim()[1] * offset_from_top
            self.ax.text(
                x_value * 1.05,
                y_pos,
                float_label,
                color=color,
                fontsize="small",
                ha="left",
                va="top",
            )

        return self

    def draw_diagonal_line(
        self,
        point: tuple[int, int] | tuple[float, float] = (0,0),
        slope: float = 1,
    ) -> "GraphAxDefinition":
        # On log-scaled axes an infinite `axline` from the origin is undefined
        # (log(0)), so draw an explicit y=x segment across the axis limits. A
        # straight data-space segment between (lo, lo) and (hi, hi) is exactly
        # y=x under both linear and log transforms.
        if self.x_scale in ("log", "log2") or self.y_scale in ("log", "log2"):
            lo = min(self.x_limits[0], self.y_limits[0])
            hi = max(self.x_limits[1], self.y_limits[1])
            self.ax.plot(
                [lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1
            )
            return self
        self.ax.axline(point, slope=slope, color="gray", linestyle="--", linewidth=1)
        return self

    def draw_text(
        self,
        text: str,
        x_pos: float | int,
        y_pos: float | int,
        color: str = 'black',
        fontsize: str | float = "medium",
        fontweight: str = "normal",
        ha: str="left",
        va: str="top",
        coords: str="data", # | axes
        box: bool=False,
        box_style: str="round,pad=0.2",
        box_facecolor: str="white",
        box_edgecolor: str="none",
        box_alpha: float=0.7,
    ) -> "GraphAxDefinition":
        # coords="data" positions x_pos/y_pos in data coordinates; coords="axes"
        # positions them in axes-fraction coordinates (0,0 = bottom-left,
        # 1,1 = top-right), which is convenient for corner annotations.
        transform = self.ax.transAxes if coords == "axes" else self.ax.transData

        bbox = None
        if box:
            bbox = dict(
                boxstyle=box_style,
                facecolor=box_facecolor,
                edgecolor=box_edgecolor,
                alpha=box_alpha,
            )

        self.ax.text(
            x_pos,
            y_pos,
            text,
            color=color,
            fontsize=fontsize,
            fontweight=fontweight,
            ha=ha,
            va=va,
            transform=transform,
            bbox=bbox,
        )

        return self

    def _draw_roofline_lines(
        self,
        levels: list[
            # label, color, peak_bw, data
            tuple[str, str, float, XYData],
        ],
        peak_operations_per_second: float,
    ) -> list[tuple[str, float, float, str]]:
        """Draw the ceiling, per-level diagonals and ridge lines.

        Returns (label, peak_bw, ridge, color) for every level so the caller
        can optionally annotate them via _finalize_roofline. Shared by the
        scatter roofline (_impl_draw_roofline) and the heatmap roofline
        (draw_heatmap_roofline) so both render an identical frame.
        """
        x_min = self.x_limits[0] if self.x_limits else 1e-2
        x_max = self.x_limits[1] if self.x_limits else 1e3
        roof_x = np.logspace(np.log10(x_min), np.log10(x_max), 500)

        ridge_points = {
            label: peak_operations_per_second / peak_bw
            for label, _, peak_bw, _ in levels
        }

        # Flat ceiling starts at the smallest ridge point
        leftmost_ridge = min(ridge_points.values())
        flat_x = roof_x[roof_x >= leftmost_ridge]
        self.ax.plot(
            flat_x,
            np.full_like(flat_x, peak_operations_per_second),
            color="black",
            linewidth=1.5,
        )

        label_info: list[tuple[str, float, float, str]] = []
        for label, color, peak_bw, _ in levels:
            ridge = ridge_points[label]

            diag_x = roof_x[roof_x <= ridge]
            diag_y = peak_bw * diag_x
            self.ax.plot(diag_x, diag_y, color=color, linewidth=1.5)

            self.ax.axvline(
                x=ridge, color=color, linestyle="--", linewidth=0.6, alpha=0.5
            )

            label_info.append((label, peak_bw, ridge, color))

        return label_info

    def _clip_under_roofline(
        self,
        artist: Any,
        peak_operations_per_second: float,
        peak_bw: float,
    ) -> None:
        """Clip an artist to the region at or below the roofline.

        A hexagon is wider than the bin it stands for, so the ones resting
        against the ceiling or the bandwidth diagonal paint a fringe across a
        boundary no kernel can be on the far side of. Clipping cuts that
        fringe off at the line, which keeps the heatmap's edge honest however
        fine the grid is.
        """
        x_min, x_max = self.ax.get_xlim()
        y_min, y_max = self.ax.get_ylim()

        # Sampled rather than drawn corner to corner, so that clamping to the
        # axes box stays exact where the roofline leaves it.
        xs = np.logspace(np.log10(x_min), np.log10(x_max), 200)
        ys = np.clip(
            np.minimum(peak_bw * xs, peak_operations_per_second), y_min, y_max
        )

        verts = [(x_min, y_min), *zip(xs, ys), (x_max, y_min), (x_min, y_min)]
        artist.set_clip_path(Path(verts), self.ax.transData)

    def _finalize_roofline(
        self,
        label_info: list[tuple[str, float, float, str]],
        bandwidth_legend: bool,
    ) -> None:
        """Apply axis config, then draw bandwidth annotations if requested.

        Must run after the per-kernel data (scatter / hexbin) is plotted: it
        calls _apply_config to lock in scales and limits before the diagonal
        label angles are computed from display coordinates.
        """
        # Apply scales, limits, etc. BEFORE computing label angles
        self._apply_config()

        if not bandwidth_legend:
            return

        # Draw legend-style labels in the top-left corner
        for idx, (label, peak_bw, ridge, color) in enumerate(
            reversed(label_info)
        ):
            bw_gb_s = peak_bw * 32 / (1024**3)
            if bw_gb_s < 1000:
                self.ax.text(
                    0.02,
                    0.98 - idx * 0.06,
                    f"{label}: {bw_gb_s:.1f} GiB/s",
                    fontsize=6,
                    color=color,
                    ha="left",
                    va="top",
                    transform=self.ax.transAxes,
                )
            else:
                self.ax.text(
                    0.02,
                    0.98 - idx * 0.06,
                    f"{label}: {bw_gb_s/1024:.1f} TiB/s",
                    fontsize=6,
                    color=color,
                    ha="left",
                    va="top",
                    transform=self.ax.transAxes,
                )

        # Draw short labels at the bottom of each roofline, rotated to match the slope
        y_min = self.y_limits[0] if self.y_limits else self.ax.get_ylim()[0]
        for label, peak_bw, ridge, color in label_info:
            # x where the diagonal intersects y_min
            label_x = y_min / peak_bw

            # Compute rotation from display coordinates
            slope_x0 = ridge * 0.1
            slope_x1 = ridge * 0.5
            slope_y0 = peak_bw * slope_x0
            slope_y1 = peak_bw * slope_x1
            self.ax.get_figure().canvas.draw()
            disp0 = self.ax.transData.transform((slope_x0, slope_y0))
            disp1 = self.ax.transData.transform((slope_x1, slope_y1))
            angle_deg = np.degrees(np.arctan2(disp1[1] - disp0[1], disp1[0] - disp0[0]))

            self.ax.text(
                label_x,
                y_min,
                f" {label}",
                fontsize=5,
                color=color,
                ha="left",
                va="bottom",
                rotation=angle_deg,
                rotation_mode="anchor",
                clip_on=True,
            )

    def _impl_draw_roofline(
        self,
        levels: list[
            # label, color, peak_bw, data
            tuple[str, str, float, XYData],
        ],
        peak_operations_per_second: float,
        size_col: str | None = None,
        size_range: tuple[float, float] = (10, 100),
        bandwidth_legend: bool = False,
    ) -> "GraphAxDefinition":
        label_info = self._draw_roofline_lines(levels, peak_operations_per_second)

        for label, color, peak_bw, dataset in levels:
            sizes = None
            if size_col is not None:
                raw = dataset.source[size_col].cast(pl.Float64)
                fractions = raw / raw.sum()
                sizes = (
                    fractions * (size_range[1] - size_range[0]) + size_range[0]
                ).to_list()
            self.ax.scatter(
                dataset.x_values(),
                dataset.y_values(),
                color=color,
                s=sizes,
                zorder=5,
                alpha=0.8,
            )

        # Connect same-kernel dots across memory levels
        multiple_levels = len(levels) > 1
        if multiple_levels:
            x_points = [v[-1].x_values() for v in levels]
            y_points = [v[-1].y_values() for v in levels]

            for j in range(len(x_points[0])):
                self.ax.plot(
                    [x[j] for x in x_points],
                    [y[j] for y in y_points],
                    color="gray",
                    linewidth=0.5,
                    alpha=0.4,
                    zorder=2,
                )

        self._finalize_roofline(label_info, bandwidth_legend)
        return self

    def draw_roofline(
        self,
        data: XYData,
        peak_operations_per_second: float,
        peak_dram_bandwidth: float,
        size_col: str | None = None,
        size_range: tuple[float, float] = (10, 100),
        bandwidth_legend: bool = False,
    ) -> "GraphAxDefinition":
        self._impl_draw_roofline(
            levels=[
                ("DRAM", "#1f77b4", peak_dram_bandwidth, data),
            ],
            peak_operations_per_second=peak_operations_per_second,
            size_col=size_col,
            size_range=size_range,
            bandwidth_legend=bandwidth_legend,
        )

        return self

    def draw_hierarchical_roofline(
        self,
        dram_data: XYData,
        l2_data: XYData,
        l1_data: XYData,
        peak_operations_per_second: float,
        peak_dram_bandwidth: float,
        peak_l2_bandwidth: float,
        peak_l1_bandwidth: float,
        size_col: str | None = None,
        size_range: tuple[float, float] = (10, 100),
        bandwidth_legend: bool = False,
    ) -> "GraphAxDefinition":
        self._impl_draw_roofline(
            levels=[
                ("L1", "#2ca02c", peak_l1_bandwidth, l1_data),
                ("L2", "#ff7f0e", peak_l2_bandwidth, l2_data),
                ("DRAM", "#1f77b4", peak_dram_bandwidth, dram_data),
            ],
            peak_operations_per_second=peak_operations_per_second,
            size_col=size_col,
            size_range=size_range,
            bandwidth_legend=bandwidth_legend,
        )

        return self

    def draw_heatmap_roofline(
        self,
        data: XYData,
        peak_operations_per_second: float,
        peak_dram_bandwidth: float,
        weight_col: str | None = None,
        gridsize: int = 50,
        cmap: str = "viridis",
        roofline_color: str = "black",
        color_limits: tuple[float, float] | None = None,
        colorbar: bool = True,
        colorbar_label: str | None = None,
        bandwidth_legend: bool = False,
        rasterized: bool = True,
        clip_to_roofline: bool = True,
    ) -> "GraphAxDefinition":
        # hexbin only bins in "log" (any base) or "linear"; the axis-tick base
        # is handled separately via set_xscale/set_yscale.
        x_scale = "log" if self.x_scale in ("log", "log2") else "linear"
        y_scale = "log" if self.y_scale in ("log", "log2") else "linear"

        levels = [("DRAM", roofline_color, peak_dram_bandwidth, data)]
        label_info = self._draw_roofline_lines(levels, peak_operations_per_second)

        # Log colour mapping in real units, so color_limits is intuitive and
        # shared limits across GPUs are apples-to-apples.
        norm = LogNorm(
            vmin=color_limits[0] if color_limits else None,
            vmax=color_limits[1] if color_limits else None,
        )

        hexbin_kwargs: dict[str, Any] = dict(
            xscale=x_scale,
            yscale=y_scale,
            gridsize=gridsize,
            cmap=cmap,
            mincnt=1,        # leave empty bins transparent so rooflines show
            linewidths=0.0,
            norm=norm,
            zorder=1,        # under the rooflines (lines default to zorder 2)
        )

        if weight_col is not None:
            weights = data.source[weight_col].cast(pl.Float64).to_list()
            hb = self.ax.hexbin(
                data.x_values(),
                data.y_values(),
                C=weights,
                reduce_C_function=np.sum,
                **hexbin_kwargs,
            )
            default_clabel = "time per bin"
        else:
            hb = self.ax.hexbin(
                data.x_values(),
                data.y_values(),
                **hexbin_kwargs,
            )
            default_clabel = "kernels per bin"

        # Exposed so callers can share one colour scale across several panels
        # (rescale every hexbin's clim, then draw a single shared colorbar).
        self.last_hexbin = hb

        # The hexagons are rasterized, the rooflines and labels around them
        # stay vector. hexbin offsets its polygons through an
        # AffineDeltaTransform, whose output the PDF backend's marker culling
        # (matplotlib 3.11) mistakes for canvas coordinates: it then drops
        # every hexagon that falls outside the page box, silently emptying
        # most of a small panel. Agg does not cull, so this only ever showed
        # up in the PDFs.
        hb.set_rasterized(rasterized)

        if colorbar:
            cb = self.ax.get_figure().colorbar(
                hb, ax=self.ax, pad=0.02, fraction=0.046
            )
            cb.set_label(colorbar_label or default_clabel, fontsize=6)
            cb.ax.tick_params(labelsize=6)

        self._finalize_roofline(label_info, bandwidth_legend)

        # After _finalize_roofline: the clip region is read off the axes
        # limits, which only _apply_config pins down.
        if clip_to_roofline:
            self._clip_under_roofline(
                hb, peak_operations_per_second, peak_dram_bandwidth
            )

        return self

    def draw_heatmap(
        self,
        data: XYData,
        weight_col: str | None = None,
        gridsize: int = 50,
        cmap: str = "viridis",
        color_limits: tuple[float, float] | None = None,
        colorbar: bool = True,
        colorbar_label: str | None = None,
        rasterized: bool = True,
    ) -> "GraphAxDefinition":
        # hexbin only bins in "log" (any base) or "linear"; the axis-tick base
        # is handled separately via set_xscale/set_yscale.
        x_scale = "log" if self.x_scale in ("log", "log2") else "linear"
        y_scale = "log" if self.y_scale in ("log", "log2") else "linear"

        norm = LogNorm(
            vmin=color_limits[0] if color_limits else None,
            vmax=color_limits[1] if color_limits else None,
        )

        hexbin_kwargs: dict[str, Any] = dict(
            xscale=x_scale,
            yscale=y_scale,
            gridsize=gridsize,
            cmap=cmap,
            mincnt=1,
            linewidths=0.0,
            norm=norm,
            zorder=1,
        )

        if weight_col is not None:
            weights = data.source[weight_col].cast(pl.Float64).to_list()
            hb = self.ax.hexbin(
                data.x_values(),
                data.y_values(),
                C=weights,
                reduce_C_function=np.sum,
                **hexbin_kwargs,
            )
            default_clabel = "weight per bin"
        else:
            hb = self.ax.hexbin(
                data.x_values(),
                data.y_values(),
                **hexbin_kwargs,
            )
            default_clabel = "points per bin"

        # Exposed so callers can share one colour scale across several panels
        # (rescale every hexbin's clim, then draw a single shared colorbar).
        self.last_hexbin = hb

        # See draw_heatmap_roofline: vector hexagons are culled by the PDF backend.
        hb.set_rasterized(rasterized)

        if colorbar:
            cb = self.ax.get_figure().colorbar(
                hb, ax=self.ax, pad=0.02, fraction=0.046
            )
            cb.set_label(colorbar_label or default_clabel, fontsize=6)
            cb.ax.tick_params(labelsize=6)

        self._apply_config()
        return self


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@dataclass
class TableAxDefinition(_BaseAxDefinition):
    """Per-axes definition for matrix / heatmap tables.

    Renders a grid of cells in a clean, paper-style look (VLDB/SIGMOD): sharp
    rectangular cells separated by hairlines, a value centered in each cell,
    muted row/column headers, and an optional aggregate margin set off by a
    rule. Cell colours come from a ColorScale fitted over the whole table.

    Only the shared `_BaseAxDefinition` knobs apply here (title, x_axis_title,
    y_axis_title as axis captions, show_x_labels / show_y_labels). The
    value-axis machinery of GraphAxDefinition (scales, limits, percentages) is
    intentionally absent — it is meaningless for a table.

    `corner_label` labels the top-left header cell (e.g. "SF \\ Q").
    Column headers sit on top; row headers on the left.
    """

    corner_label: str | None = None

    def draw_table(
        self,
        data: TableData,
        color: ColorScale | None = None,
        value_formatter: Callable[[Any], str] = str,
        row_label_formatter: Callable[[Any], str] = str,
        col_label_formatter: Callable[[Any], str] = str,
        aggregate: Aggregator | None = None,
        colorbar: bool = False,
        colorbar_label: str | None = None,
        text_color: str | None = None,
        auto_text_contrast: bool = False,
        missing_color: Any = "#f5f5f5",
        empty_text: str = "",
        font_family: str = "serif",
        fontsize: float = 9.0,
        label_fontsize: float = 9.0,
        gridline_color: Any = "#d4d4d8",
        gridline_width: float = 0.6,
    ) -> "TableAxDefinition":
        ax = self.ax
        rows, cols, values = data.grid()
        n_rows, n_cols = len(rows), len(cols)

        # Fit the colour scale once over all present numeric values (global
        # normalisation; a heatmap always spans the whole table).
        if color is not None:
            present = [v for r in values for v in r if v is not None]
            numeric = []
            for v in present:
                try:
                    numeric.append(float(v))
                except (TypeError, ValueError):
                    pass
            if numeric:
                color.fit(numeric)

        has_margin = aggregate is not None
        # A gap separates the data block from the aggregate margins, with a
        # rule drawn in it (booktabs-style).
        gap = 0.35 if has_margin else 0.0
        total_cols = n_cols + (gap + 1 if has_margin else 0)
        total_rows = n_rows + (gap + 1 if has_margin else 0)

        def cell_facecolor(v: Any) -> tuple[float, float, float]:
            if v is None:
                return _to_rgb(missing_color)
            if color is None:
                return (1.0, 1.0, 1.0)
            c = color.rgb(v)
            return c if c is not None else _to_rgb(missing_color)

        def draw_cell(
            x: float,
            y: float,
            face: tuple[float, float, float],
            text: str,
            *,
            bold: bool = False,
            edge: Any = gridline_color,
        ) -> None:
            ax.add_patch(
                Rectangle(
                    (x, y),
                    1.0,
                    1.0,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=gridline_width,
                    zorder=1,
                )
            )
            if text:
                tc = text_color
                if tc is None:
                    if auto_text_contrast:
                        tc = "#18181b" if _relative_luminance(face) > 0.5 else "#fafafa"
                    else:
                        tc = "#18181b"
                t = ax.text(
                    x + 0.5,
                    y + 0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    family=font_family,
                    fontweight="bold" if bold else "normal",
                    color=tc,
                    zorder=2,
                )
                # Defensive: a too-long value is clipped to its own cell rather
                # than bleeding into neighbours. The right fix for chronic
                # overflow is a wider figsize or a more compact formatter.
                t.set_clip_box(
                    matplotlib.transforms.TransformedBbox(
                        matplotlib.transforms.Bbox.from_bounds(x, y, 1.0, 1.0),
                        ax.transData,
                    )
                )
                t.set_clip_on(True)

        # --- Data cells (row 0 at top via inverted y-axis). ------------------
        for i in range(n_rows):
            for j in range(n_cols):
                v = values[i][j]
                txt = empty_text if v is None else value_formatter(v)
                draw_cell(float(j), float(i), cell_facecolor(v), txt)

        # --- Aggregate margins. ----------------------------------------------
        if has_margin:
            assert aggregate is not None
            agg_x = n_cols + gap
            agg_y = n_rows + gap
            agg_face = (1.0, 1.0, 1.0)
            agg_edge = "#a1a1aa"

            # Per-row margin (right column).
            for i in range(n_rows):
                row_vals = [values[i][j] for j in range(n_cols) if values[i][j] is not None]
                agg = aggregate.reduce(row_vals) if row_vals else None
                txt = "" if agg is None or not math.isfinite(agg) else value_formatter(agg)
                draw_cell(agg_x, float(i), agg_face, txt, bold=True, edge=agg_edge)

            # Per-column margin (bottom row).
            for j in range(n_cols):
                col_vals = [values[i][j] for i in range(n_rows) if values[i][j] is not None]
                agg = aggregate.reduce(col_vals) if col_vals else None
                txt = "" if agg is None or not math.isfinite(agg) else value_formatter(agg)
                draw_cell(float(j), agg_y, agg_face, txt, bold=True, edge=agg_edge)

            # Grand total (corner).
            all_vals = [v for r in values for v in r if v is not None]
            agg = aggregate.reduce(all_vals) if all_vals else None
            txt = "" if agg is None or not math.isfinite(agg) else value_formatter(agg)
            draw_cell(agg_x, agg_y, (0.96, 0.96, 0.97), txt, bold=True, edge=agg_edge)

            # Separating rules in the gap.
            ax.add_line(
                Line2D(
                    [n_cols + gap / 2, n_cols + gap / 2],
                    [0, total_rows],
                    color=agg_edge,
                    linewidth=0.8,
                    zorder=3,
                )
            )
            ax.add_line(
                Line2D(
                    [0, total_cols],
                    [n_rows + gap / 2, n_rows + gap / 2],
                    color=agg_edge,
                    linewidth=0.8,
                    zorder=3,
                )
            )

        # --- Axes framing, ticks and labels. ---------------------------------
        ax.set_xlim(0, total_cols)
        ax.set_ylim(total_rows, 0)  # inverted: row 0 on top
        ax.set_aspect("auto")
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Column headers on top.
        col_ticks = [j + 0.5 for j in range(n_cols)]
        col_text = [col_label_formatter(c) for c in cols]
        if has_margin:
            assert aggregate is not None
            col_ticks.append(n_cols + gap + 0.5)
            col_text.append(aggregate.label)
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        if self.show_x_labels:
            ax.set_xticks(col_ticks)
            ax.set_xticklabels(
                col_text, fontsize=label_fontsize, family=font_family, color="#52525b"
            )
        else:
            ax.set_xticks([])
        ax.tick_params(axis="x", length=0)

        # Row headers on the left.
        row_ticks = [i + 0.5 for i in range(n_rows)]
        row_text = [row_label_formatter(r) for r in rows]
        if has_margin:
            assert aggregate is not None
            row_ticks.append(n_rows + gap + 0.5)
            row_text.append(aggregate.label)
        if self.show_y_labels:
            ax.set_yticks(row_ticks)
            ax.set_yticklabels(
                row_text, fontsize=label_fontsize, family=font_family, color="#52525b"
            )
        else:
            ax.set_yticks([])
        ax.tick_params(axis="y", length=0)

        # Corner label.
        if self.corner_label:
            ax.text(
                -0.4,
                -0.4,
                self.corner_label,
                ha="right",
                va="bottom",
                fontsize=label_fontsize,
                family=font_family,
                color="#71717a",
            )

        if self.x_axis_title:
            ax.set_xlabel(self.x_axis_title, fontsize=label_fontsize, family=font_family)
        if self.y_axis_title:
            ax.set_ylabel(self.y_axis_title, fontsize=label_fontsize, family=font_family)
        if self.title:
            ax.set_title(self.title, family=font_family)

        # --- Optional colourbar. ---------------------------------------------
        if colorbar and color is not None:
            sm = color.colorbar_mappable()
            if sm is not None:
                cb = ax.figure.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
                if colorbar_label:
                    cb.set_label(colorbar_label, fontsize=label_fontsize, family=font_family)
                cb.ax.tick_params(labelsize=label_fontsize - 1)

        return self


####################
#
# Paper-table generation (LaTeX / CSV / terminal)
#
# A standalone, dataframe-first table API for VLDB/SIGMOD-style tables. It is
# deliberately independent of the matplotlib path above: `draw_table` only ever
# renders to matplotlib, and `Table` only ever renders to text (LaTeX, CSV, or a
# monospace terminal preview). The two share nothing but the pure-computation
# helpers (ColorScale, the colour conversions, _relative_luminance).
#
# Mental model: a `Table` *is* your dataframe. Render it and you get that
# dataframe as a table -- column names become headers, rows become rows, numeric
# columns right-align. Everything else (renaming, alignment, heatmaps, bold,
# extra rules, spanning headers, captions) is opt-in and off by default.
#
# The one firm rule: a float column must be given a rounding (or an explicit
# formatter, or a table-wide default_round). We never emit a full-precision
# float into a paper table.
#
####################


class Align(enum.Enum):
    LEFT = "l"
    RIGHT = "r"
    CENTER = "c"


class Raw:
    """A cell value that is already LaTeX and must not be escaped.

    Useful for injecting markup into a single data cell even when escaping is on.
    Plain (non-dataclass) on purpose: polars structifies dataclasses, so this
    must stay an opaque object to survive inside an Object-dtype column, e.g.
    `pl.Series("note", [Raw(r"$\\dagger$"), Raw("")], dtype=pl.Object)`. To mark a
    whole string column as raw instead, use `Table.raw(key)`.
    """

    __slots__ = ("s",)

    def __init__(self, s: str) -> None:
        self.s = s

    def __repr__(self) -> str:
        return f"Raw({self.s!r})"


class fmt:
    """Ready-made cell formatters. Each returns a `value -> raw LaTeX` function,
    so they slot straight into `Table.format(key, fmt.xxx())`.

    Their output is treated as raw LaTeX (never escaped), which is why the math
    ones (`sci`, `speedup`) can emit `$...$`.
    """

    @staticmethod
    def sci(ndigits: int = 2) -> Callable[[Any], str]:
        def f(v: Any) -> str:
            x = float(v)
            if x == 0:
                return "0"
            exp = int(math.floor(math.log10(abs(x))))
            mant = x / (10.0**exp)
            return f"${mant:.{ndigits}f}\\times10^{{{exp}}}$"
        return f

    @staticmethod
    def pct(ndigits: int = 1) -> Callable[[Any], str]:
        # Assumes the value is already in percent units (42.0 -> "42.0\%").
        return lambda v: f"{float(v):.{ndigits}f}\\%"

    @staticmethod
    def thousands(ndigits: int = 0) -> Callable[[Any], str]:
        return lambda v: f"{float(v):,.{ndigits}f}"

    @staticmethod
    def speedup(ndigits: int = 2) -> Callable[[Any], str]:
        return lambda v: f"{float(v):.{ndigits}f}$\\times$"

    @staticmethod
    def sigfig(n: int) -> Callable[[Any], str]:
        return lambda v: _fmt_sigfig(float(v), n)


@dataclass
class LatexStyle:
    """Knobs for the LaTeX renderer. All defaults aim at booktabs paper style."""

    booktabs: bool = True
    float_env: bool = False        # auto-enabled when a caption or label is set
    full_width: bool = False       # use table* (spans both columns in a 2-col layout)
    fit_width: bool = False         # wrap the tabular in \resizebox{\linewidth}{!}{...}
    position: str = "t"
    escape: bool = True             # escape raw text *values* (not headers / formatter output)
    centering: bool = True
    table_env: str = "tabular"      # tabular | tabular* | tabularx
    bold_header: bool = True       # wrap every column header in \textbf{...}


_FLOAT_DTYPES = {pl.Float32, pl.Float64}
_INT_DTYPES = {
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
}


def _aslist(x: Any) -> list[Any]:
    return [x] if isinstance(x, str) else list(x)


def _try_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt_sigfig(v: float, n: int) -> str:
    """Format `v` to `n` significant figures in fixed (non-scientific) notation."""
    if v == 0:
        return "0"
    d = n - 1 - int(math.floor(math.log10(abs(v))))
    if d <= 0:
        return f"{round(v, d):.0f}"
    return f"{v:.{d}f}"


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    def cc(x: float) -> int:
        return max(0, min(255, int(round(x * 255))))
    r, g, b = rgb
    return f"{cc(r):02X}{cc(g):02X}{cc(b):02X}"


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _escape_latex(s: Any) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(s))


@dataclass
class _Prepared:
    keys: list[str]
    headers: list[str]
    aligns: list[str]
    types: dict[str, str]
    text_grid: list[list[str]]   # display string per cell (post format/round)
    raw_grid: list[list[bool]]   # True -> already LaTeX (do not escape)
    num_grid: list[list[float | None]]  # numeric value per cell, for colour / extremes
    # Footer rows (totals / weighted averages) rendered below the body, after a
    # rule. Kept out of the grids above so heatmaps / bold-extremes / colours,
    # which fit over the body, never see them.
    summary_text: list[list[str]] = field(default_factory=list)
    summary_raw: list[list[bool]] = field(default_factory=list)
    summary_bold: list[bool] = field(default_factory=list)


class Table:
    """A dataframe rendered as a paper table.

    Construct with `Table.from_polars(df)`, optionally configure columns, then
    render with `to_latex()`, `to_csv()`, or `to_terminal()`. Builder methods all
    return `self` for chaining.
    """

    def __init__(self, df: pl.DataFrame, *, default_round: int | None = None) -> None:
        assert isinstance(df, pl.DataFrame), (
            "Table.from_polars expects a polars DataFrame (collect a LazyFrame first)"
        )
        assert df.width > 0, "Source dataframe must have at least one column"
        self._df = df
        self._keys: list[str] = list(df.columns)
        self._default_round = default_round

        self._headers: dict[str, str] = {}
        self._aligns: dict[str, Any] = {}
        self._formats: dict[str, Callable[[Any], str]] = {}
        self._rounds: dict[str, int] = {}
        self._sigfigs: dict[str, int] = {}
        self._raw_cols: set[str] = set()
        self._na: dict[str, str] = {}
        self._na_default = ""

        self._heatmaps: list[
            tuple[Any, ColorScale, bool, bool, Any, Any]
        ] = []
        self._bold_predicates: dict[str, Callable[[Any], bool]] = {}
        self._bold_extremes: list[tuple[Any, str, str]] = []
        self._midrules_after: set[int] = set()
        self._summary_rows: list[tuple[dict[str, Any], bool]] = []
        self._groups: dict[str, list[str]] | None = None
        self._caption: str | None = None
        self._label: str | None = None

    @staticmethod
    def from_polars(df: pl.DataFrame, *, default_round: int | None = None) -> "Table":
        return Table(df, default_round=default_round)

    # --- column selection / headers / alignment ------------------------------

    def select(self, keys: Sequence[str]) -> "Table":
        for k in keys:
            assert k in self._df.columns, (
                f"Column '{k}' not in dataframe. Available: {self._df.columns}"
            )
        self._keys = list(keys)
        return self

    def header(self, mapping: dict[str, str]) -> "Table":
        self.select(list(mapping.keys()))
        self._headers.update(mapping)
        return self

    def align(self, mapping: dict[str, str | Align]) -> "Table":
        self._aligns.update(mapping)
        return self

    # --- number formatting ---------------------------------------------------

    def round(self, keys: str | Sequence[str], ndigits: int) -> "Table":
        for k in _aslist(keys):
            self._rounds[k] = ndigits
        return self

    def sigfig(self, keys: str | Sequence[str], n: int) -> "Table":
        for k in _aslist(keys):
            self._sigfigs[k] = n
        return self

    def format(self, key: str, fn: Callable[[Any], str]) -> "Table":
        self._formats[key] = fn
        return self

    def raw(self, keys: str | Sequence[str]) -> "Table":
        """Mark string column(s) as already-LaTeX (skip escaping)."""
        for k in _aslist(keys):
            self._raw_cols.add(k)
        return self

    def na(self, rep: str, key: str | None = None) -> "Table":
        if key is None:
            self._na_default = rep
        else:
            self._na[key] = rep
        return self

    # --- emphasis / colour / rules -------------------------------------------

    def bold(self, key: str, predicate: Callable[[Any], bool]) -> "Table":
        self._bold_predicates[key] = predicate
        return self

    def bold_extreme(
        self, keys: str | Sequence[str], which: str = "max", axis: str = "column"
    ) -> "Table":
        assert which in ("max", "min"), "which must be 'max' or 'min'"
        assert axis in ("column", "row"), "axis must be 'column' or 'row'"
        self._bold_extremes.append((keys, which, axis))
        return self

    def heatmap(
        self,
        keys: str | Sequence[str],
        scale: ColorScale,
        *,
        shared: bool = False,
        text_contrast: bool = False,
        rows: Sequence[int] | None = None,
        values: dict[tuple[int, str], float] | None = None,
    ) -> "Table":
        """Colour cell backgrounds via a ColorScale.

        shared=False fits the scale per column; shared=True fits one scale across
        all listed columns (the matrix-heatmap look). text_contrast switches text
        to white on dark cells so values stay legible.

        rows restricts the heatmap (both the scale fit and the painting) to those
        body row indices; None covers every body row. Register several calls with
        disjoint row ranges to colour separate blocks of a column independently.

        values overrides the number a cell is *coloured* by (keyed by
        ``(row_index, column_key)``) without changing the text that is printed —
        e.g. print an error but colour by its delta versus the row above. Cells
        absent from the mapping fall back to their own displayed value.
        """
        self._heatmaps.append((keys, scale, shared, text_contrast, rows, values))
        return self

    def midrule_after(self, row: int) -> "Table":
        self._midrules_after.add(row)
        return self

    def summary_row(self, values: dict[str, Any], *, bold: bool = False) -> "Table":
        """Append a footer row (totals / weighted averages) below the body,
        separated by a rule from the data. ``values`` maps column key -> cell
        content; keys absent from the mapping render as the na string. Values are
        rendered through each column's normal formatter (so a numeric total is
        formatted identically to the column above it); pass a ``Raw`` to inject
        LaTeX verbatim (e.g. a bold row label in a ``.format``-wrapped column).
        Repeatable; rows render in call order. Footer rows are excluded from
        heatmaps, bold-extreme scans and colour scales."""
        self._summary_rows.append((dict(values), bold))
        return self

    def group_headers(self, groups: dict[str, list[str]]) -> "Table":
        """Spanning column headers: {group label -> contiguous column keys}."""
        self._groups = groups
        return self

    def caption(self, text: str) -> "Table":
        self._caption = text
        return self

    def label(self, text: str) -> "Table":
        self._label = text
        return self

    # --- internal preparation -------------------------------------------------

    def _coltype(self, dt: Any) -> str:
        try:
            if dt.is_float():
                return "float"
            if dt.is_integer():
                return "int"
        except AttributeError:
            if dt in _FLOAT_DTYPES:
                return "float"
            if dt in _INT_DTYPES:
                return "int"
        if dt == pl.Boolean:
            return "bool"
        if dt in (pl.Utf8, pl.String):
            return "str"
        return "other"

    def _resolve_align(self, key: str, ctype: str) -> str:
        a = self._aligns.get(key)
        if a is not None:
            return a.value if isinstance(a, Align) else str(a)
        return "r" if ctype in ("float", "int") else "l"

    def _render_value(
        self, key: str, v: Any, ctype: str
    ) -> tuple[str, bool, float | None]:
        if v is None:
            return self._na.get(key, self._na_default), True, None
        if isinstance(v, Raw):
            return v.s, True, None

        fn = self._formats.get(key)
        if fn is not None:
            return fn(v), True, _try_float(v)
        if key in self._raw_cols:
            return str(v), True, _try_float(v)

        if ctype == "float":
            x = float(v)
            if key in self._rounds:
                return f"{x:.{self._rounds[key]}f}", True, x
            if key in self._sigfigs:
                return _fmt_sigfig(x, self._sigfigs[key]), True, x
            if self._default_round is not None:
                return f"{x:.{self._default_round}f}", True, x
            raise ValueError(
                f"float column '{key}' has no rounding set. Add "
                f".round('{key}', n) or .format('{key}', fn), or pass "
                f"from_polars(..., default_round=n)."
            )
        if ctype == "int":
            return str(int(v)), True, float(v)
        if ctype == "bool":
            return ("true" if v else "false"), False, None
        return str(v), False, _try_float(v)

    def _prepare(self) -> _Prepared:
        keys = self._keys
        schema = self._df.schema
        types = {k: self._coltype(schema[k]) for k in keys}
        cols = {k: self._df.get_column(k).to_list() for k in keys}
        n = self._df.height

        headers = [self._headers.get(k, k) for k in keys]
        aligns = [self._resolve_align(k, types[k]) for k in keys]

        text_grid: list[list[str]] = []
        raw_grid: list[list[bool]] = []
        num_grid: list[list[float | None]] = []
        for i in range(n):
            trow: list[str] = []
            rrow: list[bool] = []
            nrow: list[float | None] = []
            for k in keys:
                text, is_raw, num = self._render_value(k, cols[k][i], types[k])
                trow.append(text)
                rrow.append(is_raw)
                nrow.append(num)
            text_grid.append(trow)
            raw_grid.append(rrow)
            num_grid.append(nrow)

        summary_text: list[list[str]] = []
        summary_raw: list[list[bool]] = []
        summary_bold: list[bool] = []
        for values, bold in self._summary_rows:
            trow = []
            rrow = []
            for k in keys:
                text, is_raw, _ = self._render_value(k, values.get(k), types[k])
                trow.append(text)
                rrow.append(is_raw)
            summary_text.append(trow)
            summary_raw.append(rrow)
            summary_bold.append(bold)

        return _Prepared(
            keys, headers, aligns, types, text_grid, raw_grid, num_grid,
            summary_text, summary_raw, summary_bold,
        )

    def _bold_positions(self, prep: _Prepared) -> set[tuple[int, int]]:
        pos: set[tuple[int, int]] = set()
        n = len(prep.num_grid)

        for k, fn in self._bold_predicates.items():
            if k not in prep.keys:
                continue
            j = prep.keys.index(k)
            col = self._df.get_column(k).to_list()
            for i, v in enumerate(col):
                try:
                    if v is not None and fn(v):
                        pos.add((i, j))
                except Exception:
                    pass

        for keys, which, axis in self._bold_extremes:
            ks = [k for k in _aslist(keys) if k in prep.keys]
            if axis == "column":
                for k in ks:
                    j = prep.keys.index(k)
                    vals = [(i, prep.num_grid[i][j]) for i in range(n)
                            if prep.num_grid[i][j] is not None]
                    if not vals:
                        continue
                    nums = [v for _, v in vals]
                    target = max(nums) if which == "max" else min(nums)
                    for i, v in vals:
                        if v == target:
                            pos.add((i, j))
            else:  # row
                js = [prep.keys.index(k) for k in ks]
                for i in range(n):
                    vals = [(j, prep.num_grid[i][j]) for j in js
                            if prep.num_grid[i][j] is not None]
                    if not vals:
                        continue
                    nums = [v for _, v in vals]
                    target = max(nums) if which == "max" else min(nums)
                    for j, v in vals:
                        if v == target:
                            pos.add((i, j))
        return pos

    def _cell_colors(self, prep: _Prepared) -> dict[tuple[int, int], tuple[str, bool]]:
        colors: dict[tuple[int, int], tuple[str, bool]] = {}
        n = len(prep.num_grid)

        def color_val(i: int, j: int, key: str, override: Any) -> Any:
            # The number this cell is coloured by: an override if one is supplied,
            # else the cell's own displayed value.
            if override is not None and (i, key) in override:
                return override[(i, key)]
            return prep.num_grid[i][j]

        def paint(i: int, j: int, v: Any, scale: ColorScale, contrast: bool) -> None:
            if v is None:
                return
            rgb = scale.rgb(v)
            if rgb is None:
                return
            white = contrast and _relative_luminance(rgb) <= 0.5
            colors[(i, j)] = (_rgb_to_hex(rgb), white)

        for keys, scale, shared, contrast, rows, override in self._heatmaps:
            ks = [k for k in _aslist(keys) if k in prep.keys]
            js = [prep.keys.index(k) for k in ks]
            row_idxs = range(n) if rows is None else [i for i in rows if 0 <= i < n]
            if shared:
                vals = [color_val(i, j, k, override)
                        for i in row_idxs for k, j in zip(ks, js)
                        if color_val(i, j, k, override) is not None]
                if not vals:
                    continue
                scale.fit(vals)
                for i in row_idxs:
                    for k, j in zip(ks, js):
                        paint(i, j, color_val(i, j, k, override), scale, contrast)
            else:
                for k, j in zip(ks, js):
                    vals = [color_val(i, j, k, override) for i in row_idxs
                            if color_val(i, j, k, override) is not None]
                    if not vals:
                        continue
                    scale.fit(vals)
                    for i in row_idxs:
                        paint(i, j, color_val(i, j, k, override), scale, contrast)
        return colors

    def _group_header_row(self, prep: _Prepared) -> tuple[list[str], list[str]]:
        assert self._groups is not None
        keys = prep.keys
        key_group: dict[str, str] = {}
        for g, gkeys in self._groups.items():
            present = [k for k in gkeys if k in keys]
            if not present:
                continue
            idxs = sorted(keys.index(k) for k in present)
            if idxs != list(range(idxs[0], idxs[0] + len(idxs))):
                raise ValueError(
                    f"group '{g}' columns must be contiguous in the column order; "
                    f"got positions {idxs}"
                )
            for k in present:
                key_group[k] = g

        cells: list[str] = []
        cmids: list[str] = []
        j = 0
        while j < len(keys):
            g = key_group.get(keys[j])
            if g is None:
                cells.append("")
                j += 1
            else:
                # span = run length of this group starting at column j
                span = 0
                while j + span < len(keys) and key_group.get(keys[j + span]) == g:
                    span += 1
                cells.append(f"\\multicolumn{{{span}}}{{c}}{{{g}}}")
                cmids.append(f"\\cmidrule(lr){{{j + 1}-{j + span}}}")
                j += span
        return cells, cmids

    def _latex_cell(
        self,
        text: str,
        is_raw: bool,
        bold: bool,
        color: tuple[str, bool] | None,
        style: LatexStyle,
    ) -> str:
        content = text if (is_raw or not style.escape) else _escape_latex(text)
        if bold:
            # \bfseries bolds text; \boldmath bolds any inline math ($...$) in the
            # cell (\textbf alone leaves math-mode glyphs unbolded). \boldmath is a
            # no-op on plain text, so this is safe for every cell type.
            content = f"{{\\bfseries\\boldmath {content}}}"
        prefix = ""
        if color is not None:
            hexcol, white = color
            if white:
                content = f"\\textcolor{{white}}{{{content}}}"
            prefix = f"\\cellcolor[HTML]{{{hexcol}}}"
        return prefix + content

    # --- renderers ------------------------------------------------------------

    def to_latex(self, style: LatexStyle | None = None) -> str:
        style = style or LatexStyle()
        prep = self._prepare()
        bold = self._bold_positions(prep)
        colors = self._cell_colors(prep)

        rule_top = "\\toprule" if style.booktabs else "\\hline"
        rule_mid = "\\midrule" if style.booktabs else "\\hline"
        rule_bot = "\\bottomrule" if style.booktabs else "\\hline"

        colspec = "".join(prep.aligns)
        tab: list[str] = [f"\\begin{{{style.table_env}}}{{{colspec}}}", rule_top]

        if self._groups:
            grp_cells, cmids = self._group_header_row(prep)
            tab.append(" & ".join(grp_cells) + " \\\\")
            if cmids:
                tab.append(" ".join(cmids))

        def header_latex(j: int) -> str:
            h = prep.headers[j]
            user_set = prep.keys[j] in self._headers
            out = h if (user_set or not style.escape) else _escape_latex(h)
            return f"\\textbf{{{out}}}" if style.bold_header else out

        tab.append(" & ".join(header_latex(j) for j in range(len(prep.headers))) + " \\\\")
        tab.append(rule_mid)

        for i, row in enumerate(prep.text_grid):
            cells = [
                self._latex_cell(row[j], prep.raw_grid[i][j], (i, j) in bold,
                                 colors.get((i, j)), style)
                for j in range(len(row))
            ]
            tab.append(" & ".join(cells) + " \\\\")
            if i in self._midrules_after:
                tab.append(rule_mid)

        if prep.summary_text:
            tab.append(rule_mid)
            for row, raws, bold in zip(
                prep.summary_text, prep.summary_raw, prep.summary_bold
            ):
                cells = [
                    self._latex_cell(row[j], raws[j], bold, None, style)
                    for j in range(len(row))
                ]
                tab.append(" & ".join(cells) + " \\\\")

        tab.append(rule_bot)
        tab.append(f"\\end{{{style.table_env}}}")
        tabular = "\n".join(tab)

        if style.fit_width:
            tabular = "\\resizebox{\\linewidth}{!}{%\n" + tabular + "\n}"

        need_float = style.float_env or self._caption is not None or self._label is not None
        if not need_float:
            return tabular

        env = "table*" if style.full_width else "table"
        out = [f"\\begin{{{env}}}[{style.position}]"]
        if style.centering:
            out.append("\\centering")
        if self._caption is not None:
            out.append(f"\\caption{{{self._caption}}}")
        if self._label is not None:
            out.append(f"\\label{{{self._label}}}")
        out.append(tabular)
        out.append(f"\\end{{{env}}}")
        return "\n".join(out)

    def _flat_headers(self, prep: _Prepared) -> list[str]:
        if not self._groups:
            return list(prep.headers)
        key_group: dict[str, str] = {}
        for g, gkeys in self._groups.items():
            for k in gkeys:
                key_group[k] = g
        return [
            f"{key_group[k]}: {h}" if k in key_group else h
            for k, h in zip(prep.keys, prep.headers)
        ]

    def to_csv(self) -> str:
        import csv
        import io

        prep = self._prepare()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(self._flat_headers(prep))
        for row in prep.text_grid:
            writer.writerow(row)
        for row in prep.summary_text:
            writer.writerow(row)
        return buf.getvalue()

    def to_terminal(self) -> str:
        prep = self._prepare()
        headers = self._flat_headers(prep)
        rows = prep.text_grid
        ncol = len(headers)

        all_rows = rows + prep.summary_text
        widths = []
        for j in range(ncol):
            body = max((len(all_rows[i][j]) for i in range(len(all_rows))), default=0)
            widths.append(max(len(headers[j]), body))

        def cell(s: str, w: int, a: str) -> str:
            if a == "r":
                return s.rjust(w)
            if a == "c":
                return s.center(w)
            return s.ljust(w)

        sep_len = sum(widths) + 2 * max(ncol - 1, 0)
        lines = ["  ".join(cell(headers[j], widths[j], prep.aligns[j]) for j in range(ncol))]
        lines.append("-" * sep_len)
        for i, row in enumerate(rows):
            lines.append("  ".join(cell(row[j], widths[j], prep.aligns[j]) for j in range(ncol)))
            if i in self._midrules_after:
                lines.append("-" * sep_len)
        if prep.summary_text:
            lines.append("-" * sep_len)
            for row in prep.summary_text:
                lines.append("  ".join(cell(row[j], widths[j], prep.aligns[j]) for j in range(ncol)))
        return "\n".join(lines)

    # --- saving ---------------------------------------------------------------

    def save_latex(self, path: str, style: LatexStyle | None = None) -> None:
        p = path if path.endswith(".tex") else path + ".tex"
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w") as f:
            f.write(self.to_latex(style))

    def save_csv(self, path: str) -> None:
        p = path if path.endswith(".csv") else path + ".csv"
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w") as f:
            f.write(self.to_csv())


def latex_table(
    df: pl.DataFrame, *, default_round: int | None = None, **style: Any
) -> str:
    """One-liner: render a dataframe to a booktabs LaTeX tabular with defaults."""
    return Table.from_polars(df, default_round=default_round).to_latex(LatexStyle(**style))
