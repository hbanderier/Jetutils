# coding: utf-8
import datetime
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial, wraps
from itertools import product
from math import ceil, floor, log10
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase
from typing import Any, Literal, ParamSpec

import cartopy.crs as ccrs
import cartopy.feature as feat
import colormaps
import matplotlib as mpl
import numpy as np
import polars as pl
import polars.selectors as cs
import polars_ds as pds
import xarray as xr
from contourpy import contour_generator
from IPython.display import clear_output
from matplotlib import path as mpath
from matplotlib import pyplot as plt
from matplotlib import ticker as mticker
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import (
    BoundaryNorm,
    Colormap,
    LinearSegmentedColormap,
    ListedColormap,
    hsv_to_rgb,
    rgb_to_hsv,
    to_hex,
    to_rgb, hex2color,
)
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure, SubFigure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import PathPatch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from polars.exceptions import ColumnNotFoundError
from scipy.interpolate import LinearNDInterpolator
from scipy.stats import chi2, gaussian_kde, t, ttest_ind_from_stats
from scipy.stats import norm as normal_dist
from tqdm import tqdm, trange
from xarray import DataArray

import jetutils
from jetutils.jet_finding import average_jet_categories

from .anyspell import extend_spells, mask_from_spells_pl
from .data import periodic_rolling_pl
from .definitions import (
    FACTORS,
    FACTORS_UNITS,
    FIGURES,
    JJADOYS,
    PRETTIER_VARNAME,
    SEASONS,
    UNITS,
    get_index_columns,
    infer_direction,
    maybe_circular_mean,
    polars_to_xarray,
    squarify,
)
from .geospatial import (
    central_diff,
    compute_relative_anom,
    compute_relative_clim,
    compute_relative_sm,
    compute_relative_std,
)
from .stats import (
    bs_times_with_jet_ID,
    create_bootstrapped_times,
    field_significance,
    trends_and_pvalues,
)

TEXTWIDTH_IN = 0.0138889 * 503.61377
STYLE_SHEET = Path(jetutils.__path__[0]).joinpath("matplotlibrc").as_posix()

plt.style.use(STYLE_SHEET)

COLORS5 = [
    "#167e1b",
    "#8d49c5",
    "#d2709c",
    "#c48b45",
    "#5ccc99",
]

COLORS10 = [  # https://coolors.co/palette/f94144-f3722c-f8961e-f9844a-f9c74f-90be6d-43aa8b-4d908e-577590-277da1
    "#F94144",  # Vermilion
    "#F3722C",  # Orange
    "#F8961E",  # Atoll
    "#F9844A",  # Cadmium orange
    "#F9C74F",  # Caramel
    "#90BE6D",  # Lettuce green
    "#43AA8B",  # Bright Parrot Green
    "#4D908E",  # Abyss Green
    "#577590",  # Dusty Blue
    "#277DA1",  # Night Blue
]

COLORS = np.asarray(
    [
        colormaps.cet_l_bmw(0.47)[:3],
        to_rgb("#7a1cfe"),
        to_rgb("#ff2ec0"),
        to_rgb("#CE1C66"),
    ]
)

GRAMS_COLORS = [
    (128, 128, 128),
    (75, 0, 130),
    (255, 0, 0),
    (255, 140, 0),
    (255, 215, 0),
    (154, 205, 50),
    (0, 100, 0),
    (0, 0, 255),
]
GRAMS_COLORS = [np.asarray(color) / 255 for color in GRAMS_COLORS]


COLORS_EXT = np.repeat(COLORS, 3, axis=0)
for i in range(len(COLORS)):
    for sign in [1, -1]:
        newcol_hsv = rgb_to_hsv(COLORS[i][:3]) * (
            1 + sign * np.asarray([0.0, 0.4, -0.4])
        )
        newcol_hsv[1] = np.clip(newcol_hsv[1], 0, 1)
        newcol_hsv[2] = np.clip(newcol_hsv[2], 0, 1)
        COLORS_EXT[3 * i + 1 + sign, :3] = hsv_to_rgb(newcol_hsv)

COLORS = [to_hex(c) for c in COLORS]
COLORS_EXT = [to_hex(c) for c in COLORS_EXT]

MYBLUES = LinearSegmentedColormap.from_list(
    "myblues", ["#f2f2f2", COLORS[0], COLORS_EXT[2]]
)
MYPURPLES = LinearSegmentedColormap.from_list(
    "mypurples", ["#f2f2f2", COLORS[1], COLORS_EXT[5]]
)
MYPINKS = LinearSegmentedColormap.from_list(
    "mypinks", ["#f2f2f2", COLORS[2], COLORS_EXT[8]]
)
MYREDS = LinearSegmentedColormap.from_list(
    "myreds", ["#f2f2f2", COLORS[3], COLORS_EXT[11]]
)
PINKPURPLE = LinearSegmentedColormap.from_list("pinkpurple", [COLORS[2], COLORS[1]])
BLUEWHITERED = LinearSegmentedColormap.from_list(
    "bluewhitered", [COLORS_EXT[11], COLORS[3], "#f2f2f2", COLORS[0], COLORS_EXT[2]]
)
# from franziska's case study paper
WERNLI_FLAIR: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "wernli_flair",
    [
        "#6F88F4",
        "#96ABEE",
        "#B4C5E8",
        "#D8C4C3",
        "#D29998",
        "#D95B3F",
        "#EA7F30",
        "#F0B73F",
        "#F4D448",
        "#FDF552",
        "#C4DB48",
        "#8BC63F",
        "#6F9531",
        "#3C8029",
    ],
)
WERNLI_FLAIR.set_extremes(bad="#ffffff", under="#2962F6", over="#183610")
WERNLI_FLAIR_LEVELS: list[float] = [
    -0.5,
    0,
    0.5,
    1,
    1.5,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
]


COASTLINE = feat.NaturalEarthFeature(
    "physical", "coastline", "110m", edgecolor="black", facecolor="none"
)
BORDERS = feat.NaturalEarthFeature(
    "cultural",
    "admin_0_boundary_lines_land",
    "10m",
    edgecolor="grey",
    facecolor="none",
)

COLOR_JETS = colormaps.bold(np.arange(12))
DEFAULT_COLORMAP = colormaps.fusion_r


def num2tex(x: float, force: bool = False, ncomma: int = 1) -> str:
    float_str = f"{x:.{ncomma}e}" if force else f"{x:.{ncomma}g}"
    if "e" in float_str:
        base, exponent = float_str.split("e")
        return r"{0} \times 10^{{{1}}}".format(base, int(exponent))
    else:
        return float_str


def p_to_tex(c1: float, c0: float, no_intercept: bool = True) -> str:
    coef1 = num2tex(c1)
    if no_intercept:
        return rf"$y\sim {coef1}\cdot x$"
    coef0 = num2tex(c0)
    sign = "+" if np.sign(c0) else "-"
    return rf"$y={coef1}\cdot x {sign} {coef0}$"


def make_boundary_path(
    minlon: float, maxlon: float, minlat: float, maxlat: float, n: int = 50
) -> mpath.Path:
    """Creates path to be used by GeoAxes.

    Args:
        minlon (float): minimum longitude
        maxlon (float): maximum longitude
        minlat (float): minimum latitude
        maxlat (float): maximum latitude
        n (int, optional): Interpolation points for each segment. Defaults to 50.

    Returns:
        boundary_path (mpath.Path): Boundary Path in flat projection
    """

    boundary_path = []
    # North (E->W)
    if maxlon > minlon:
        linspace = np.linspace(minlon, maxlon, n)
    else:
        linspace = (180 + np.linspace(minlon % 360, maxlon % 360, n)) % 360 - 180
    edge = [linspace, np.full(n, maxlat)]
    boundary_path += [[i, j] for i, j in zip(*edge)]

    # West (N->S)
    edge = [np.full(n, maxlon), np.linspace(maxlat, minlat, n)]
    boundary_path += [[i, j] for i, j in zip(*edge)]

    # South (W->E)
    edge = [linspace[::-1], np.full(n, minlat)]
    boundary_path += [[i, j] for i, j in zip(*edge)]

    # East (S->N)
    edge = [np.full(n, minlon), np.linspace(minlat, maxlat, n)]
    boundary_path += [[i, j] for i, j in zip(*edge)]

    boundary_path = mpath.Path(boundary_path)

    return boundary_path


def figtitle(
    minlon: float,
    maxlon: float,
    minlat: float,
    maxlat: float,
    season: str,
) -> str:
    title = f"${np.abs(minlon):.1f}°$ {'W' if minlon < 0 else 'E'} - "
    title += f"${np.abs(maxlon):.1f}°$ {'W' if maxlon < 0 else 'E'}, "
    title += f"${np.abs(minlat):.1f}°$ {'S' if minlat < 0 else 'N'} - "
    title += f"${np.abs(maxlat):.1f}°$ {'S' if maxlat < 0 else 'N'} "
    title += season
    return title


def honeycomb_panel(
    nrow,
    ncol,
    ratio: float = 1.4,
    hspace: float = 0.0,
    wspace: float = 0.0,
    row_height: float = 2.0,
    fig: Figure | SubFigure | None = None,
    **subplot_kw,
) -> tuple[Figure | SubFigure, np.ndarray]:
    if fig is None:
        fig = plt.figure(figsize=(row_height * nrow, row_height * ratio * nrow))
    elif isinstance(fig, Figure):
        fig.set_size_inches(row_height * nrow, row_height * ratio * nrow)
    gs = GridSpec(nrow, 2 * ncol + 1, hspace=hspace, wspace=wspace)
    axes = np.empty((nrow, ncol), dtype=object)
    if subplot_kw is None:
        subplot_kw = {}
    for i, j in product(range(ncol), range(nrow)):
        if j % 2 == 1:
            slice_x = slice(2 * i, 2 * i + 2)
        else:
            slice_x = slice(2 * i + 1, 2 * i + 2 + 1)
        axes[j, i] = fig.add_subplot(gs[j, slice_x], **subplot_kw)
    return fig, axes


def make_transparent(
    cmap: str | Colormap,
    nlev: int | None = None,
    alpha_others: float = 1,
    n_transparent: int = 1,
    direction: int = 1,
) -> Colormap:
    if isinstance(cmap, str):
        cmap = mpl.colormaps[cmap]
    if nlev is None:
        nlev = cmap.N
    colorlist = cmap(np.linspace(0, 1, nlev + int(direction == 0)))
    if direction == 0:
        midpoint = int(np.ceil(nlev / 2))
        colorlist[midpoint - n_transparent + 1 : midpoint + n_transparent, -1] = 0
        colorlist[midpoint + n_transparent :, -1] = alpha_others
        colorlist[: midpoint - n_transparent + 1, -1] = alpha_others
    elif direction == 1:
        colorlist[:n_transparent, -1] = 0
        colorlist[n_transparent:, -1] = alpha_others
    else:
        colorlist[-n_transparent:, -1] = 0
        colorlist[:-n_transparent, -1] = alpha_others
    return ListedColormap(colorlist)


def create_levels(
    to_plot: list,
    levels: int | Sequence | None = None,
    q: float = 0.99,
    direction: int | None = None,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    if to_plot[0].dtype == bool:
        if levels is None:
            return np.array([0, 0.5, 1]), np.array([0, 0.5, 1]), "neither", 1
        else:
            return levels, levels, "neither", 1
    extend = {-1: "min", 0: "both", 1: "max"}
    if direction is None:
        direction = infer_direction(to_plot)
    extend = extend[direction] if q < 1 else "neither"
    if isinstance(levels, Sequence):
        levelsc = np.asarray(levels)
        if direction == 0:
            levelscf = np.delete(levelsc, np.nonzero(levelsc == 0)[0])
        else:
            levelscf = levelsc
        return levelsc, levelscf, extend, direction

    if levels is None:
        levels = 7 if direction is None else 4

    try:
        lowbound, highbound = np.nanquantile(to_plot, q=[1 - q, q])
    except ValueError:
        lowbound = np.mean([np.nanquantile(tplt, q=1 - q) for tplt in to_plot])
        highbound = np.mean([np.nanquantile(tplt, q=q) for tplt in to_plot])
    lowbound = 0 if direction == 1 else lowbound
    highbound = 0 if direction == -1 else highbound
    levelsc = MaxNLocator(levels, symmetric=(direction == 0)).tick_values(
        lowbound, highbound
    )
    if direction == 0:
        levelscf = np.delete(levelsc, len(levelsc) // 2)
    else:
        levelscf = levelsc
    return levelsc, levelscf, extend, direction


def doubleit(thing: list | str | None, length: int, default: str) -> list:
    if isinstance(thing, str):
        return [thing] * length
    elif isinstance(thing, list):
        lover2 = int(length / 2)
        if len(thing) == 3:
            return (
                lover2 * [thing[0]] + (length % 2) * [thing[1]] + (lover2) * [thing[2]]
            )
        else:
            return (
                lover2 * [thing[0]] + (length % 2) * [default] + (lover2) * [thing[1]]
            )
    else:
        return [default] * length


def setup_lon_lat(
    to_plot: list[xr.DataArray] | xr.DataArray,
    lon: np.ndarray | None,
    lat: np.ndarray | None,
):
    if lon is None or lat is None:
        try:
            lon = to_plot[0].lon.values
            lat = to_plot[0].lat.values
        except AttributeError:
            print("Either provide lon / lat or make to_plot items dataArrays")
            raise
    return to_plot, lon, lat


def to_prettier_order(n: int | np.ndarray, width: int = 6, height: int = 4):
    col, row = divmod(n, height)
    row = height - 1 - row
    return 1 + width * row + col


# def inv_prettier_order(n: int | np.ndarray, width: int = 6, height: int = 4):
#     col, row = divmod(n, height)
#     row = height - 1 - row
#     return 1 + width * row + col


class Clusterplot:
    def __init__(
        self,
        nrow: int,
        ncol: int,
        region: np.ndarray | list | tuple | None = None,
        backwards: bool = False,
        lambert_projection: bool = False,
        honeycomb: bool = False,
        numbering: bool | Callable | Sequence = False,
        coastline: bool = True,
        row_height: float = 3,
        fig: Figure | SubFigure | None = None,
    ) -> None:
        self.nrow = nrow
        self.ncol = ncol
        self.lambert_projection = lambert_projection
        if region is None:
            region = (-80, 20, 15, 80)  # Default region ?
        self.region = region
        self.minlon, self.maxlon, self.minlat, self.maxlat = region
        if backwards:
            self.central_longitude = 180
        else:
            self.central_longitude = 0
        if self.lambert_projection:
            projection = ccrs.LambertConformal(central_longitude=self.central_longitude)
            ratio = 0.6 * self.nrow / (self.ncol + (0.5 if honeycomb else 0))
            self.boundary = make_boundary_path(*region)
        else:
            projection = ccrs.PlateCarree(central_longitude=self.central_longitude)
            ratio = (
                (self.maxlat - self.minlat)
                / np.abs(self.minlon - self.maxlon)
                * (0.8 if honeycomb else 1)
            )
        if honeycomb:
            self.fig, self.axes = honeycomb_panel(
                self.nrow,
                self.ncol,
                ratio,
                row_height=row_height,
                projection=projection,
                fig=fig,
            )
        else:
            if fig is not None:
                self.fig = fig
            else:
                self.fig = plt.figure(
                    figsize=(row_height * self.ncol / ratio, row_height * self.nrow)
                )
            if isinstance(self.fig, Figure):
                self.fig.set_size_inches(
                    row_height * self.ncol / ratio, row_height * self.nrow
                )
                self.fig.set_constrained_layout(not lambert_projection)
            self.axes = self.fig.subplots(
                self.nrow, self.ncol, subplot_kw={"projection": projection}
            )
        self.axes = np.atleast_1d(self.axes).flatten()
        for ax in self.axes:
            if coastline:
                ax.add_feature(COASTLINE)
            ax.set_extent([self.minlon, self.maxlon, self.minlat, self.maxlat])
            ax.set_ylim(self.minlat, self.maxlat)
            if self.lambert_projection:
                ax.set_boundary(self.boundary)
        if numbering:
            plt.draw()
            for i, ax in enumerate(self.axes):
                if isinstance(numbering, Callable):
                    j = str(numbering(i))
                elif isinstance(numbering, Sequence):
                    j = str(numbering[i])
                else:
                    j = str(i + 1)
                ax.annotate(
                    j,
                    (2.2, 4),
                    xycoords="axes points",
                    ha="left",
                    va="baseline",
                    fontweight="demi",
                    bbox={
                        "boxstyle": "square, pad=0.1",
                        "edgecolor": "none",
                        "facecolor": "white",
                    },
                    usetex=False,
                )

    def _add_gridlines(self, step: int | tuple | None = None) -> None:
        for ax in self.axes:
            gl = ax.gridlines(
                dms=False, x_inline=False, y_inline=False, draw_labels=True
            )
            if step is not None:
                if isinstance(step, int):
                    step = (step, step)
            else:
                step = (30, 20)
            gl.xlocator = mticker.FixedLocator(
                np.arange(self.minlon, self.maxlon + 1, step[0])
            )
            gl.ylocator = mticker.FixedLocator(
                np.arange(self.minlat, self.maxlat + 1, step[1])
            )
            # gl.xlines = (False,)
            # gl.ylines = False
            plt.draw()
            # for ea in gl.label_artists:
            #     current_pos = ea.get_position()
            #     if ea.get_text()[-1] in ["N", "S"]:
            #         ea.set_visible(True)
            #         continue
            #     if current_pos[1] > 4000000:
            #         ea.set_visible(False)
            #         continue
            #     ea.set_visible(True)
            #     ea.set_rotation(0)
            #     ea.set_position([current_pos[0], current_pos[1] - 200000])

    def _add_titles(self, titles: Sequence) -> None:
        if len(titles) > len(self.axes):
            titles = titles[: len(self.axes)]
        for title, ax in zip(titles, self.axes):
            if isinstance(title, float):
                title = f"{title:.2f}"
            ax.set_title(title)

    def resize_relative(self, ratios=Sequence[float]):
        self.fig.set_size_inches(self.fig.get_size_inches() * np.asarray(ratios))

    def resize_absolute(self, size=Sequence[float]):
        self.fig.set_size_inches(np.asarray(size))

    def add_contour(
        self,
        to_plot: list | xr.DataArray,
        lon: np.ndarray | None = None,
        lat: np.ndarray | None = None,
        levels: int | Sequence | None = None,
        clabels: bool | list = False,
        draw_gridlines: bool = False,
        titles: Sequence | None = None,
        colors: list | str | None = None,
        linestyles: list | str | None = None,
        q: float = 0.99,
        direction: int | None = None,
        **kwargs,
    ) -> None:
        to_plot, lon, lat = setup_lon_lat(to_plot, lon, lat)  # d r y too much
        lon = lon + self.central_longitude

        levelsc, levelscf, _, direction = create_levels(
            to_plot, levels, q=q, direction=direction
        )

        if direction == 0 and linestyles is None:
            linestyles = ["dashed", "solid"]

        if direction == 0 and not isinstance(colors, list):
            colors = doubleit(colors, len(levelsc), "black")
            linestyles = doubleit(linestyles, len(levelsc), "solid")

        if direction != 0 and colors is None:
            colors = "black"
        if direction != 0 and linestyles is None:
            linestyles = "solid"
        if "cmap" in kwargs and kwargs["cmap"] is not None:
            colors = None

        for ax, toplt in zip(self.axes, to_plot):
            cs = ax.contour(
                lon,
                lat,
                toplt,
                transform=ccrs.PlateCarree(self.central_longitude),
                levels=levelscf,
                colors=colors,
                linestyles=linestyles,
                **kwargs,
            )

            if isinstance(clabels, bool) and clabels:
                ax.clabel(cs)
            elif isinstance(clabels, list):
                ax.clabel(cs, levels=clabels)

            if self.lambert_projection and self.boundary is not None:
                ax.set_boundary(self.boundary, transform=ccrs.PlateCarree())

        if titles is not None:
            self._add_titles(titles)

        if draw_gridlines:
            self._add_gridlines()

    def setup_contourf(
        self,
        to_plot: list | xr.DataArray,
        levels: int | Sequence | None = None,
        cmap: str | Colormap = DEFAULT_COLORMAP,
        transparify: bool | float | int = False,
        contours: bool = False,
        clabels: bool | list = False,
        cbar_label: str | None = None,
        cbar_kwargs: Mapping | None = None,
        q: float = 0.99,
        direction: int | None = None,
        **kwargs,
    ) -> tuple[Mapping, Mapping, ScalarMappable, np.ndarray]:
        levelsc, levelscf, extend, direction = create_levels(
            to_plot, levels, q=q, direction=direction
        )

        if isinstance(cmap, str):
            cmap = mpl.colormaps[cmap]
        if transparify:
            if isinstance(transparify, int):
                cmap = make_transparent(
                    cmap,
                    nlev=len(levelscf),
                    n_transparent=transparify,
                    direction=direction,
                )
            elif isinstance(transparify, float):
                cmap = make_transparent(
                    cmap,
                    nlev=len(levelscf),
                    alpha_others=transparify,
                    direction=direction,
                )
            else:
                cmap = make_transparent(cmap, nlev=len(levelscf), direction=direction)

        if cbar_kwargs is None:
            cbar_kwargs = {}

        if cbar_label is not None:  # backwards compat
            cbar_kwargs["label"] = cbar_label

        norm = BoundaryNorm(levelscf, cmap.N, extend=extend)
        im = ScalarMappable(norm=norm, cmap=cmap)

        if contours or clabels:
            self.add_contour(to_plot, levels, clabels)

        return (
            dict(
                transform=ccrs.PlateCarree(self.central_longitude),
                levels=levelscf,
                cmap=cmap,
                norm=norm,
                extend=extend,
                **kwargs,
            ),
            cbar_kwargs,
            im,
            levelsc,
        )

    def add_contourf(
        self,
        to_plot: list | xr.DataArray,
        lon: np.ndarray | None = None,
        lat: np.ndarray | None = None,
        levels: int | Sequence | None = None,
        cmap: str | Colormap = DEFAULT_COLORMAP,
        transparify: bool | float | int = False,
        contours: bool = False,
        clabels: bool | list = False,
        draw_gridlines: bool = False,
        draw_cbar: bool = True,
        cbar_label: str | None = None,
        titles: Iterable | None = None,
        cbar_kwargs: Mapping | None = None,
        q: float = 0.99,
        direction: int | None = None,
        **kwargs,
    ) -> tuple[ScalarMappable, Mapping]:
        to_plot, lon, lat = setup_lon_lat(to_plot, lon, lat)

        kwargs, cbar_kwargs, im, levelsc = self.setup_contourf(
            to_plot,
            levels,
            cmap,
            transparify,
            contours,
            clabels,
            cbar_label,
            cbar_kwargs,
            q=q,
            direction=direction,
            **kwargs,
        )

        for ax, toplt in zip(self.axes, to_plot):
            try:
                toplt = toplt.values
            except AttributeError:
                pass
            ax.contourf(lon, lat, toplt, **kwargs)

            if self.lambert_projection and self.boundary is not None:
                ax.set_boundary(
                    self.boundary,
                    transform=ccrs.PlateCarree(central_longitude=0),
                )

        if titles is not None:
            self._add_titles(titles)

        if draw_gridlines:
            self._add_gridlines()

        if draw_cbar:
            self.cbar = self.fig.colorbar(
                im, ax=self.fig.axes, spacing="proportional", **cbar_kwargs
            )
        else:
            self.cbar = None

        return im, kwargs

    def add_stippling(
        self,
        da: DataArray,
        mask: np.ndarray | None = None,
        FDR: bool = False,
        invert: bool = False,
        linewidth: float = 0.4,
        color: str = "black",
        hatch: str = "xx",
    ) -> None:
        lon = da.lon.values
        lat = da.lat.values

        if mask is not None:
            to_test = []
            for mas in mask.T:
                if np.sum(mas) < 1:
                    to_test.append(da[:1].copy(data=np.zeros((1, *da.shape[1:]))))
                    continue
                to_test.append(da.isel(time=mas))

            significances = []
            da_ = da.values
            # da = np.sort(da, axis=0)
            for i in trange(mask.shape[1]):
                significances.append(
                    field_significance(to_test[i], da_, 100, q=0.1)[int(FDR)]
                )
        else:
            significances = da
        if significances.ndim == 2:
            significances = [significances]

        for ax, signif in zip(self.axes, significances):
            if invert:
                signif = ~signif
            ax.pcolor(
                lon,
                lat,
                da[0].where(signif),
                hatch=hatch,
                facecolor="none",
                edgecolor=color,
                hatch_linewidth=linewidth,
                linewidth=0.0,
                transform=ccrs.PlateCarree(self.central_longitude),
            )

            # cs.set_edgecolor(color)
            # cs.set_linewidth(0.0)

    def add_any_contour_from_mask(
        self,
        da: DataArray,
        mask: np.ndarray,
        type: str = "contourf",
        stippling: bool = False,
        reduction_function: Callable = np.mean,
        stippling_kwargs: dict | None = None,
        **kwargs,
    ) -> ScalarMappable | None:
        to_plot = []
        time_name = "time" if "time" in da.dims else da.dims[0]
        if stippling_kwargs is None:
            stippling_kwargs = {}
        for mas in tqdm(mask.T, total=mask.shape[1]):
            if np.sum(mas) < 1:
                to_plot.append(da[0].copy(data=np.zeros(da.shape[1:])))
                continue
            to_plot.append(
                da.isel({time_name: mas}).reduce(reduction_function, dim=time_name)
            )

        if type == "contourf":
            im = self.add_contourf(
                to_plot,
                contours=False,
                clabels=False,
                **kwargs,
            )
        elif type == "contour":
            self.add_contour(
                to_plot,
                **kwargs,
            )
            im = None
        elif type == "both":
            im = self.add_contourf(
                to_plot,
                contours=True,
                **kwargs,
            )
        else:
            raise ValueError(
                f'Wrong {type=}, choose among "contourf", "contour" or "both"'
            )
        if stippling:
            self.add_stippling(da, mask, **stippling_kwargs)
        return im

    def cluster_on_fig(
        self,
        coords: np.ndarray,
        clu_labs: np.ndarray,
        cmap: str | Colormap | None = None,
    ) -> None:
        unique_labs = np.unique(clu_labs)
        sym = np.any(unique_labs < 0)

        if cmap is None:
            cmap = "PiYG" if sym else "Greens"
        if isinstance(cmap, str):
            cmap = mpl.colormaps[cmap]
        nabove = np.sum(unique_labs > 0)
        if isinstance(cmap, list | np.ndarray):
            colors = cmap
        else:
            if sym:
                nbelow = np.sum(unique_labs < 0)
                cab = np.linspace(1, 0.66, nabove)
                cbe = np.linspace(0.33, 0, nbelow)
                if 0 in unique_labs:
                    zerocol = [0.5]
                else:
                    zerocol = []
                colors = [*cbe, *zerocol, *cab]
            else:
                if 0 in unique_labs:
                    zerocol = [0.0]
                else:
                    zerocol = []
                colors = np.linspace(1.0, 0.33, nabove)
                colors = [*zerocol, *colors]
            colors = cmap(colors)

        xmin, ymin = self.axes[0].get_position().xmin, self.axes[0].get_position().ymin
        xmax, ymax = (
            self.axes[-1].get_position().xmax,
            self.axes[-1].get_position().ymax,
        )
        x = np.linspace(xmin, xmax, 200)
        y = np.linspace(ymin, ymax, 200)
        newmin, newmax = np.asarray([xmin, ymin]), np.asarray([xmax, ymax])
        dx = coords[self.nrow, 0] - coords[0, 0]
        dy = (coords[2, 1] - coords[0, 1]) / 2
        for coord, val in zip(coords, clu_labs):
            newcs = [
                [coord[0] + sgnx * dx / 2.01, coord[1] + sgny * dy / 2.01]
                for sgnx, sgny in product([-1, 0, 1], [-1, 0, 1])
            ]
            coords = np.append(coords, newcs, axis=0)
            clu_labs = np.append(clu_labs, [val] * len(newcs))
        min, max = np.amin(coords, axis=0), np.amax(coords, axis=0)
        reduced_coords = (coords - min[None, :]) / (max - min)[None, :] * (
            newmax - newmin
        )[None, :] + newmin[None, :]
        for i, lab in enumerate(unique_labs):
            interp = LinearNDInterpolator(reduced_coords, clu_labs == lab)
            r = interp(*np.meshgrid(x, y))

            if lab == 0:
                iter = contour_generator(x, y, r).filled(0.99, 1)[0]
                ls = "none"
                fc = "black"
                alpha = 0.2
                ec = "none"
            else:
                iter = contour_generator(x, y, r).lines(0.99)
                ls = "solid" if lab >= 0 else "dashed"
                alpha = 1
                fc = "none"
                ec = colors[i]

            for p in iter:
                self.fig.add_artist(
                    PathPatch(
                        mpath.Path(p),
                        fc=fc,
                        alpha=alpha,
                        ec=ec,
                        lw=6,
                        ls=ls,
                    )
                )


P = ParamSpec("P")


def clear(func: Callable[P, Figure]) -> Callable[P, None | Figure]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None | Figure:
        clear = kwargs.get("clear", True)
        if clear:
            plt.show()
            clear_output()
        fig = func(*args, **kwargs)
        if clear:
            del fig
            plt.close()
            clear_output()
            return
        return fig

    return wrapper


def common_title(
    varname,
    pre_factor: float = 1.0,
):
    if "-" in varname:
        varname, where = varname.split("-")
        where = f", {where}"
    else:
        varname = varname
        where = ""
    factor = FACTORS.get(varname, 1)
    factor = factor * pre_factor
    if factor == 1:
        factor_str = ""
    elif factor < 0:
        factor_str = r"$- 10^{" + f"{int(np.log10(np.abs(factor)))}" + r"}$"
    else:
        factor_str = r"$10^{" + f"{int(np.log10(np.abs(factor)))}" + r"}$"
    unit = UNITS.get(varname, "~")
    if unit != "~" and factor_str != "":
        factor_str = factor_str + r"$\cdot$"
    title = f"{PRETTIER_VARNAME.get(varname, varname)}{where} [{factor_str}{unit}]"
    return factor, title


@clear
def plot_trends(
    props_as_df: pl.DataFrame,
    data_vars: list,
    season: str | None = None,
    bootstrap_len: int = 4,
    n_bootstraps: int = 1000,
    std: bool = False,
    nrows: int = 3,
    ncols: int = 4,
    folder: str | None = None,
    suffix: str = "",
    numbering: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
) -> Figure:
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.7, nrows * 2.5),
        constrained_layout=True,
        sharex="all",
    )
    axes = axes.flatten()

    x, y, slopes, constants, pvals = trends_and_pvalues(
        props_as_df=props_as_df,
        data_vars=data_vars,
        season=season,
        std=std,
        bootstrap_len=bootstrap_len,
        n_bootstraps=n_bootstraps,
    )

    for letter, varname, ax in zip(ascii_lowercase, data_vars, axes):
        dji = varname == "double_jet_index"
        if varname in ["mean_lev"]:
            ax.invert_yaxis()
        factor, title = common_title(varname)
        if numbering:
            title = f"{letter}) {title}"
        ax.set_title(title)
        for j_, jet in enumerate(["STJ", "EDJ"]):
            j = 1 - j_
            filter_ = (pl.col("jet") == jet, pl.col("sample_index") == n_bootstraps)
            c1 = slopes.filter(*filter_)[varname].item()
            c0 = constants.filter(filter_[0])[varname].item()
            p = pvals.filter(filter_[0])[varname].item()
            p = min(p, 1 - p) * 2
            this_da = y.filter(pl.col("jet") == jet)[varname]
            color = "black" if dji else COLORS[2 - j_]
            ls = "dashed" if p < 0.05 else "dotted"
            label = f"{p_to_tex(c1, c0, True)}, $p={p:.2f}$"
            ax.plot(x, this_da.to_numpy() / factor, lw=2, color=color)
            ax.plot(
                x,
                (c1 * x + c0) / factor,
                lw=1.5,
                color=color,
                ls=ls,
                label=label,
            )
            if dji:
                break
        ax.legend(
            ncol=1,
            borderpad=0.2,
            labelspacing=0.3,
            handlelength=1.5,
            handletextpad=0.6,
            borderaxespad=0.2,
        )
    if save:
        if folder is None:
            subtitle = "_std_" if std else "_"
            folder = f"jet_props{subtitle}trends"
        fig.savefig(f"{FIGURES}/{folder}/trends_{season}{suffix}.pdf")
    return fig


@clear
def plot_seasonal(
    props_as_df: pl.DataFrame,
    data_vars: list,
    nrows: int = 3,
    ncols: int = 4,
    folder: str | None = None,
    suffix: str = "",
    numbering: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
):
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.5, nrows * 2.4),
        constrained_layout=True,
        sharex="all",
    )
    axes = axes.flatten()
    jets = props_as_df["jet"].unique().sort(descending=True).to_numpy()
    njets = len(jets)
    gb = props_as_df.group_by(
        [pl.col("time").dt.ordinal_day().alias("dayofyear"), pl.col("jet")],
    )

    def _squarify(df: pl.DataFrame):
        return (
            pl.Series("dayofyear", np.arange(1, 367))
            .to_frame()
            .join(df["jet"].unique().sort(descending=True).to_frame(), how="cross")
            .join(df, how="left", on=["dayofyear", "jet"])
        )

    means = gb.agg(
        [
            pl.col(col)
            .replace([float("-inf"), float("inf"), float("nan")], None)
            .mean()
            for col in data_vars
        ]
    ).sort("dayofyear", "jet", descending=[False, True])
    means = _squarify(means)
    means = periodic_rolling_pl(
        means, 15, [pl.col(var).mean() for var in data_vars], group_by=["jet"]
    )

    x = means["dayofyear"].unique()
    medians = gb.agg([pl.col(col).median() for col in data_vars]).sort(
        "dayofyear", "jet", descending=[False, True]
    )
    medians = _squarify(medians)
    medians = periodic_rolling_pl(
        medians, 15, [pl.col(var).mean() for var in data_vars], group_by=["jet"]
    )
    q025 = _squarify(
        gb.quantile(0.25).sort("dayofyear", "jet", descending=[False, True])
    )
    q075 = _squarify(
        gb.quantile(0.75).sort("dayofyear", "jet", descending=[False, True])
    )
    if njets == 3:
        color_order = [2, 3, 1]
    else:
        color_order = [2, 1]
    for letter, varname, ax in zip(ascii_lowercase, data_vars, axes.ravel()):
        dji = varname == "double_jet_index"
        if varname in ["mean_lev"]:
            ax.invert_yaxis()
        factor, title = common_title(varname)
        if numbering:
            title = f"{letter}) {title}"
        ax.set_title(title)
        ys = means[varname].to_numpy().reshape(366, njets)
        qs = np.stack(
            [
                q025[varname].to_numpy().reshape(366, njets),
                q075[varname].to_numpy().reshape(366, njets),
            ],
            axis=2,
        )
        median = medians[varname].to_numpy().reshape(366, njets)
        for i in range(njets):
            color = "black" if dji else COLORS[color_order[i]]
            ax.fill_between(
                x,
                qs[:, i, 0] / factor,
                qs[:, i, 1] / factor,
                color=color,
                alpha=0.2,
                zorder=-10,
            )
            ax.plot(x, median[:, i] / factor, lw=2, color=color, ls="dotted", zorder=0)
            ax.plot(x, ys[:, i] / factor, lw=3, color=color, label=jets[i], zorder=10)
            if dji:
                break
        ax.xaxis.set_major_locator(MonthLocator(range(0, 13, 3)))
        ax.xaxis.set_major_formatter(DateFormatter("%b"))
        ax.set_xlim(min(x), max(x))
        ylim = ax.get_ylim()
        wherex = np.isin(x, JJADOYS)
        ax.fill_between(x, *ylim, where=wherex, alpha=0.1, color="black", zorder=-10)
        ax.set_ylim(ylim)
        ax.grid(True)
    axes.ravel()[1].legend().set_zorder(102)
    if save:
        if folder is None:
            folder = "jet_props_misc"
        plt.savefig(f"{FIGURES}/{folder}/seasonal{suffix}.pdf")
    return fig


def dayofyear_trends(
    props_as_df: pl.DataFrame,
    data_vars: list,
    bootstrap_len: int = 4,
    n_bootstraps: int = 500,
    win_size: int = 15,
    std: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    index_columns = get_index_columns(props_as_df, ["member", "jet", "time"])
    member = ["member"] if "member" in index_columns else []
    props_as_df = squarify(props_as_df, index_columns)
    if member:
        n_bootstraps = 0
    n_years = props_as_df["time"].dt.year().n_unique()
    rng = np.random.default_rng()
    num_blocks = n_years // bootstrap_len

    sample_indices = rng.choice(
        n_years - bootstrap_len - 1, size=(n_bootstraps, n_years // bootstrap_len)
    )
    sample_indices = sample_indices[..., None] + np.arange(bootstrap_len)[None, None, :]
    sample_indices = sample_indices.reshape(n_bootstraps, num_blocks * bootstrap_len)
    sample_indices = np.append(sample_indices, np.arange(n_years)[None, :], axis=0)
    sample_indices = sample_indices.flatten()

    # props_as_df = props_as_df.with_columns(dayofyear=pl.col("time").dt.ordinal_day(), year=pl.col("time").dt.year())
    # to_add = pl.concat([
    #     props_as_df.with_columns(dayofyear=pl.col("dayofyear") - pl.col("dayofyear").max().over("year"), year=pl.col("year") + 1).filter(pl.col("dayofyear") >= -win_size // 2),
    #     props_as_df.with_columns(dayofyear=pl.col("dayofyear") + pl.col("dayofyear").max().over("year"), year=pl.col("year") - 1).filter(pl.col("dayofyear") <= pl.col("dayofyear").min().over("year") + win_size // 2)
    # ])
    # props_as_df = pl.concat([
    #     props_as_df,
    #     to_add
    # ]).with_columns(hourofyear=pl.col("dayofyear") * 24 + pl.col("time").dt.hour()).sort("year", "hourofyear", "jet")

    period = f"{win_size}d"
    offset = f"{-win_size // 2}d"

    def target(col):
        return (
            pl.col(col)
            .cast(pl.Float32())
            .replace((float("-inf"), float("inf"), float("nan")), None)
            .cast(pl.Float32())
        )

    if std:
        aggs = {data_var: target(data_var).std() for data_var in data_vars}
    else:
        aggs = {data_var: target(data_var).mean() for data_var in data_vars}
    props_as_df_smoothed = (
        props_as_df.rolling(
            pl.col("time"), period=period, offset=offset, group_by=["jet", *member]
        )
        .agg(**aggs)
        .sort(index_columns)
        .filter(pl.col("time").dt.ordinal_day() <= 365)
        .with_columns(
            hourofyear=pl.col("time").dt.ordinal_day() * 24 + pl.col("time").dt.hour(),
            year=pl.col("time").dt.year(),
        )
    )
    ts_bootstrapped = (
        props_as_df_smoothed.group_by(
            ["hourofyear", "jet", *member],
            maintain_order=True,
        )
        .agg(
            **{
                data_var: pl.col(data_var).gather(sample_indices)
                for data_var in data_vars
            },
            year=pl.col("year").gather(sample_indices),
            inside_index=pl.int_range(len(sample_indices)) % n_years,
            sample_index=pl.int_range(len(sample_indices)) // n_years,
        )
        .explode([*data_vars, "year", "inside_index", "sample_index"])
    )
    slopes = ts_bootstrapped.group_by(
        ["hourofyear", "sample_index", "jet", *member], maintain_order=True
    ).agg(
        **{
            data_var: pds.lin_reg_report(
                pl.col("inside_index"),
                target=pl.col(data_var),
                add_bias=True,
                null_policy="skip",
            )
            .struct.field("beta")
            .first()
            for data_var in data_vars
        }
    )
    if member:
        agg1 = [pl.col(data_var).mean() for data_var in data_vars]
        agg2 = [
            (
                0.1
                - 0.1
                * (pl.col(data_var).mean().abs() > (1 * pl.col(data_var).std())).cast(
                    pl.Float32()
                )
            ).alias(data_var)
            for data_var in data_vars
        ]
        pvals = slopes.group_by(["hourofyear", "jet"], maintain_order=True).agg(*agg2)
        ys = slopes.group_by(["hourofyear", "jet"], maintain_order=True).agg(*agg1)
    else:
        pvals = slopes.group_by(["hourofyear", "jet"], maintain_order=True).agg(
            **{
                data_var: pl.col(data_var)
                .head(n_bootstraps)
                .sort()
                .search_sorted(pl.col(data_var).get(-1))
                .item()
                / n_bootstraps
                for data_var in data_vars
            }
        )
        ys = slopes.filter(pl.col("sample_index") == n_bootstraps)
    return ys, pvals


@clear
def plot_dayofyear_trends(
    props_as_df: pl.DataFrame,
    data_vars: list,
    bootstrap_len: int = 4,
    n_bootstraps: int = 500,
    win_size: int = 15,
    nrows: int = 3,
    ncols: int = 4,
    std: bool = False,
    folder: str | None = None,
    suffix: str = "",
    numbering: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
):
    ys, pvals = dayofyear_trends(
        props_as_df=props_as_df,
        data_vars=data_vars,
        bootstrap_len=bootstrap_len,
        n_bootstraps=n_bootstraps,
        win_size=win_size,
        std=std,
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.5, nrows * 2.4),
        constrained_layout=True,
        sharex="all",
    )
    axes = axes.flatten()

    for letter, varname, ax in zip(ascii_lowercase, data_vars, axes.ravel()):
        dji = varname == "double_jet_index"
        factor, title = common_title(varname, pre_factor=0.01)
        if numbering:
            title = f"{letter}) {title}"
        ax.set_title(title)
        if varname in ["mean_lev"]:
            ax.invert_yaxis()
        for i, jet in enumerate(["STJ", "EDJ"]):
            color = "black" if dji else COLORS[2 - i]
            y = ys.filter(pl.col("jet") == jet)[varname]
            ps = pvals.filter(pl.col("jet") == jet)[varname]
            x = ys.filter(pl.col("jet") == jet)["hourofyear"].to_numpy() / 24
            ax.plot(x, y / factor, lw=2, color=color, label=jet, zorder=11)
            filter_ = (ps > 0.975) | (ps < 0.025)
            ax.scatter(
                x[filter_],
                y.filter(filter_) / factor,
                marker=".",
                color=color,
                s=60,
                linewidths=2,
                zorder=12,
            )
            if dji:
                break
        ax.xaxis.set_major_locator(MonthLocator(range(0, 13, 3)))
        ax.xaxis.set_major_formatter(DateFormatter("%b"))
        ax.set_xlim(min(x), max(x))
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.plot(xlim, [0, 0], lw=1.5, color="black", zorder=10, alpha=1)
        # wherex = np.isin(x, JJADOYS)
        # ax.fill_between(x, *ylim, where=wherex, alpha=0.1, color="black", zorder=-10)
        ax.set_ylim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True)

    if save:
        if folder is None:
            folder = "jet_props_misc"
        plt.savefig(f"{FIGURES}/{folder}/doy_trends{suffix}_{win_size=}.pdf")
    return fig


@clear
def plot_seasonal_diff(
    props1: pl.DataFrame,
    props2: pl.DataFrame,
    data_vars: list,
    init_factor: float = 1,
    nrows: int = 3,
    ncols: int = 4,
    folder: str | None = None,
    unit_suffix: str = "/year",
    suffix: str = "",
    numbering: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
):
    index_columns_1 = get_index_columns(props1, ["member", "jet", "time"])
    index_columns_no_time_1 = get_index_columns(props1, ["member", "jet"])
    index_columns_2 = get_index_columns(props2, ["member", "jet", "time"])
    index_columns_no_time_2 = get_index_columns(props2, ["member", "jet"])
    index_columns_both = list(set(index_columns_1).union(index_columns_2))
    p1 = props1.group_by(
        *index_columns_no_time_1, dayofyear=pl.col("time").dt.ordinal_day()
    ).agg(cs.numeric().mean().cast(pl.Float32()))
    p2 = props2.group_by(
        *index_columns_no_time_2, dayofyear=pl.col("time").dt.ordinal_day()
    ).agg(cs.numeric().mean().cast(pl.Float32()))
    aggs = [
        (pl.col(f"{col}_other") - pl.col(col)).alias(col) / init_factor
        for col in data_vars
    ]
    diffs = p1.join(p2, on=["dayofyear", "jet"], suffix="_other").select(
        "jet", "dayofyear", *aggs
    )
    member = ["member"] if "member" in index_columns_1 else []
    if "member" in index_columns_2:
        member.append("member_other")

    means = (
        diffs.group_by("jet", "dayofyear")
        .agg(cs.exclude(*member).mean())
        .sort("jet", "dayofyear")
    )
    q1 = (
        diffs.group_by("jet", "dayofyear")
        .agg(cs.exclude(*member).quantile(0.2))
        .sort("jet", "dayofyear")
    )
    q2 = (
        diffs.group_by("jet", "dayofyear")
        .agg(cs.exclude(*member).quantile(0.8))
        .sort("jet", "dayofyear")
    )

    means = periodic_rolling_pl(
        means, 15, [pl.col(col).mean() for col in data_vars], group_by=["jet"]
    )
    q1 = periodic_rolling_pl(
        q1, 15, [pl.col(col).mean() for col in data_vars], group_by=["jet"]
    )
    q2 = periodic_rolling_pl(
        q2, 15, [pl.col(col).mean() for col in data_vars], group_by=["jet"]
    )

    init_factor_rounded = 10 ** np.round(np.log10(init_factor))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.5, nrows * 2.4),
        constrained_layout=True,
        sharex="all",
    )
    axes = axes.flatten()

    for letter, varname, ax in zip(ascii_lowercase, data_vars, axes.ravel()):
        dji = varname == "double_jet_index"
        factor, title = common_title(varname, pre_factor=1 / init_factor_rounded)
        if numbering:
            title = f"{letter}) {title}"
        ax.set_title(title)
        if varname in ["mean_lev"]:
            ax.invert_yaxis()
        for i, jet in enumerate(["STJ", "EDJ"]):
            color = "black" if dji else COLORS[2 - i]
            means_ = means.filter(pl.col("jet") == jet)[varname] / factor
            q1_ = q1.filter(pl.col("jet") == jet)[varname] / factor
            q2_ = q2.filter(pl.col("jet") == jet)[varname] / factor
            x = means.filter(pl.col("jet") == jet)["dayofyear"]
            ax.plot(x, means_, lw=2, color=color, label=jet, zorder=11)
            ax.fill_between(x, q1_, q2_, alpha=0.2, color=color)
            if dji:
                break
        ax.xaxis.set_major_locator(MonthLocator(range(0, 13, 3)))
        ax.xaxis.set_major_formatter(DateFormatter("%b"))
        ax.set_xlim(min(x), max(x))
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.plot(xlim, [0, 0], lw=1.5, color="black", zorder=10, alpha=1)
        # wherex = np.isin(x, JJADOYS)
        # ax.fill_between(x, *ylim, where=wherex, alpha=0.1, color="black", zorder=-10)
        ax.set_ylim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True)

    if save:
        if folder is None:
            folder = "jet_props_misc"
        plt.savefig(f"{FIGURES}/{folder}/seasonal_diff{suffix}.pdf")
    return fig


@clear
def props_vs_quantiles(
    props_as_df: pl.DataFrame,
    summary_comp: pl.DataFrame,
    data_vars: list,
    season: pl.Series,
    n_bootstraps: int = 100,
    n_catd: int = 20,
    win_size: int = 15,
    n_col: int = 4,
    n_row: int | None = None,
    col_width: float = 2.0,
    row_height: float = 1.7,
    folder: str | None = None,
    suffix: str = "",
    numbering: bool = False,
    one_ax_each: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
) -> Figure:
    qs = np.linspace(0, 2.0, n_catd + 1).tolist()
    dq = qs[1] - qs[0]
    labels = [f"{float((q + dq / 2)):.3f}" for q in qs]

    by = pl.col("slowness_sum")
    filter_ = by.cut(qs[1:], labels=labels).cast(pl.String()).cast(pl.Float32())

    relative_time = (pl.col("time") - pl.col("time").first()).over("spell")
    relative_index = (relative_time / datetime.timedelta(hours=6)).cast(pl.Float64())

    summary_comp = summary_comp.filter(
        pl.col("time")
        .is_in(pl.lit(season.implode().first(), pl.List(pl.Datetime("ms"))))
        .over("spell")
    )

    summary_comp = summary_comp.with_columns(
        catd=filter_,
        spell=pl.col("spell").cast(pl.UInt32()),
        relative_time=relative_time,
        relative_index=relative_index,
        len=pl.len().over("spell"),
    )

    bs_times = bs_times_with_jet_ID(
        summary_comp,
        season,
        n_bootstraps,
        props_as_df,
        ("catd", "jet", "slowness_sum"),
    )
    huh = bs_times.join(props_as_df, on=["time", "jet ID"])
    huh = (
        huh.group_by("sample_index", "jet", "catd")
        .agg(
            pl.col("spell").n_unique().log10(),
            *[pl.col(col).mean() for col in data_vars],
        )
        .sort("sample_index", "jet", "catd")
    )
    # if "spell" not in data_vars:
    #     data_vars.append("spell")
    catd_index = huh["catd"].unique().sort().to_frame().with_row_index("catd_index")
    half_period = int(win_size / 2)
    huh = (
        huh.join(catd_index, on="catd")
        .rolling(
            pl.col("catd_index"),
            period=f"{win_size}i",
            offset=f"-{half_period}i",
            group_by=("sample_index", "jet"),
        )
        .agg(pl.col("catd").mean(), *[pl.col(col).mean() for col in data_vars])
        .drop("catd")
        .join(catd_index, on=["catd_index"])
    )
    # huh = squarify(huh, ["sample_index", "jet", "catd"])
    to_plot = huh.filter(pl.col("sample_index") == n_bootstraps).sort("jet", "catd")
    pvals = (
        huh.group_by("jet", "catd")
        .agg(
            [
                (pl.col(col).sort_by("sample_index").rank().last() - 1) / n_bootstraps
                for col in data_vars
            ]
        )
        .sort("jet", "catd")
    )
    pvals = pvals.with_columns(
        **{
            var: 2 * pl.min_horizontal(pl.col(var), 1 - pl.col(var))
            for var in data_vars
        }
    )

    if n_row is None:
        n_row = int(ceil(len(data_vars) / n_col))
    total_width = col_width * n_col
    total_height = row_height * n_row

    fig, axes = plt.subplots(
        n_row * (1 + int(one_ax_each)),
        n_col,
        sharex="all",
        constrained_layout=True,
        figsize=(total_width, total_height),
    )

    for j, jet in enumerate(["STJ", "EDJ"]):
        hoho_ = to_plot.filter(pl.col("jet") == jet)
        pvals_ = pvals.filter(pl.col("jet") == jet)
        x = hoho_["catd"].to_numpy()
        color = COLORS[1] if jet == "EDJ" else COLORS[2]
        means = (
            summary_comp.join(props_as_df, on=["time", "jet ID"])
            .filter(pl.col("jet") == jet)
            .select([pl.mean(col) for col in data_vars if col in props_as_df.columns])
        )

        for i, letter, var in zip(
            range(len(data_vars)), ascii_lowercase + ascii_uppercase, data_vars
        ):
            row_index = i % n_col
            col_index = (i // n_col) * 2 + j if one_ax_each else i // n_col
            ax = axes[col_index, row_index]
            factor, title = common_title(var)
            if numbering:
                title = f"{letter}) {title}"
            if j == 0:
                ax.set_title(title)
            try:
                bottom = means[var].item() / factor
            except ColumnNotFoundError:
                bottom = 0
            y = hoho_[var].to_numpy() / factor
            p = pvals_[var].to_numpy() / factor
            f = p < 0.05

            ax.bar(
                x,
                y - bottom,
                bottom=bottom,
                facecolor="none",
                edgecolor=color,
                linewidth=1,
                width=0.1,
                alpha=0.9,
            )
            ax.bar(
                np.where(f, x, np.nan),
                np.where(f, y, np.nan) - bottom,
                bottom=bottom,
                facecolor=color,
                edgecolor="white",
                linewidth=1,
                width=0.1,
                alpha=0.9,
            )
            ax.axhline(bottom, color=COLORS[3], ls="dashed", lw=1)
            if i >= (n_row - 1) * n_col and j == 1:
                ax.set_xlabel("Persistence")
    if save:
        if folder is None:
            folder = "jet_props_misc"
        plt.savefig(f"{FIGURES}/{folder}/props_vs_catd{suffix}_{win_size=}.pdf")
    return fig


@clear
def props_vs_quantiles_bw(
    props_as_df: pl.DataFrame,
    summary_comp: pl.DataFrame,
    data_vars: list,
    season: pl.Series,
    n_bootstraps: int = 100,
    n_catd: int = 20,
    n_col: int = 4,
    n_row: int | None = None,
    col_width: float = 2.0,
    row_height: float = 1.7,
    folder: str | None = None,
    suffix: str = "",
    numbering: bool = False,
    *,
    save: bool = False,
    clear: bool = True,
) -> Figure:

    qs = np.linspace(0, 1.0, n_catd + 1).tolist()
    dq = qs[1] - qs[0]
    labels = [f"{float((q + dq / 2)):.3f}" for q in qs]

    def quantile_func_(col):
        by = pl.col(col)
        filter_ = (
            by.qcut(qs[1:-1], labels=labels[:-1], allow_duplicates=True)
            .cast(pl.String())
            .cast(pl.Float32())
        )
        return filter_

    catd_index = (
        pl.Series("catd", labels[:-1])
        .cast(pl.Float32())
        .to_frame()
        .with_row_index("catd_index")
    )
    relative_time = (pl.col("time") - pl.col("time").first()).over("spell")
    relative_index = (relative_time / datetime.timedelta(hours=6)).cast(pl.Float64())

    summary_comp = summary_comp.filter(
        pl.col("time")
        .is_in(pl.lit(season.implode().first(), pl.List(pl.Datetime("ms"))))
        .over("spell")
    )

    summary_comp = summary_comp.with_columns(
        spell=pl.col("spell").cast(pl.UInt32()),
        relative_time=relative_time,
        relative_index=relative_index,
        len=pl.len().over("spell"),
    )
    mean_pers = (
        summary_comp.group_by("spell")
        .agg(pl.col("slowness_sum").first())
        .select(pl.col("slowness_sum").mean())
        .item()
    )

    bs_times = bs_times_with_jet_ID(
        summary_comp,
        season,
        n_bootstraps,
        props_as_df,
        ("jet", "slowness_sum"),
    )
    huh = bs_times.join(props_as_df, on=["time", "jet ID"])
    huh = huh.with_columns(
        cs.contains(
            "APVO", "CPVO", "SAPVS", "TAPVS", "TCPVS", "SCPVS", "AAVO", "CAVO", "DPVO"
        )
        .mean()
        .over("spell", "sample_index")
    )
    keep = ["sample_index", "jet ID", "jet", "spell", "slowness_sum", "relative_index"]
    aggs = {data_var: quantile_func_(data_var) for data_var in data_vars}
    huh = huh.select(*keep, **aggs)

    indexer = pl.DataFrame({"dummy": 1})
    for series in [huh["sample_index"], huh["jet"], catd_index["catd_index"]]:
        indexer = indexer.join(series.unique().to_frame(), how="cross")
    indexer = indexer.drop("dummy")
    indexer_cols = indexer.columns

    for var in data_vars:
        this_one = (
            huh.group_by("sample_index", "jet", var)
            .agg(pl.col("slowness_sum").mean())
            .join(catd_index, left_on=var, right_on="catd")
            .drop(var)
            .rename({"slowness_sum": var})
        )
        indexer = indexer.join(this_one, on=indexer_cols, how="left")
    indexer = indexer.join(catd_index, on="catd_index").drop("catd_index")
    to_plot = indexer.filter(pl.col("sample_index") == n_bootstraps).sort("jet", "catd")
    pvals = (
        indexer.group_by("jet", "catd")
        .agg(
            [
                (pl.col(col).sort_by("sample_index").rank().last() - 1) / n_bootstraps
                for col in data_vars
            ]
        )
        .sort("jet", "catd")
    )
    pvals = pvals.with_columns(
        **{
            var: 2 * pl.min_horizontal(pl.col(var), 1 - pl.col(var))
            for var in data_vars
        }
    )

    if n_row is None:
        n_row = int(ceil(len(data_vars) / n_col))
    total_width = col_width * n_col
    total_height = row_height * n_row

    fig, axes = plt.subplots(
        n_row * 2,
        n_col,
        sharex="all",
        sharey="all",
        constrained_layout=True,
        figsize=(total_width, total_height),
    )

    for j, jet in enumerate(["STJ", "EDJ"]):
        hoho_ = to_plot.filter(pl.col("jet") == jet)
        pvals_ = pvals.filter(pl.col("jet") == jet)
        x = hoho_["catd"].to_numpy()
        color = COLORS[1] if jet == "EDJ" else COLORS[2]

        for i, letter, var in zip(
            range(len(data_vars)), ascii_lowercase + ascii_uppercase, data_vars
        ):
            row_index = i % n_col
            col_index = (i // n_col) * 2 + j
            ax = axes[col_index, row_index]
            if "-" in var:
                var_, where = var.split("-")
                where = f", {where}"
            else:
                var_ = var
                where = ""
            if numbering and jet and j == 0:
                ax.set_title(f"{letter}) {PRETTIER_VARNAME.get(var_, var_)}{where}")
            elif j == 0:
                ax.set_title(f"{PRETTIER_VARNAME.get(var_, var_)}{where}")
            y = hoho_[var].to_numpy()
            p = pvals_[var].to_numpy()
            f = p < 0.05

            ax.bar(
                x,
                y - mean_pers,
                bottom=mean_pers,
                facecolor="none",
                edgecolor=color,
                linewidth=1,
                width=dq,
                alpha=0.9,
            )
            ax.bar(
                np.where(f, x, np.nan),
                np.where(f, y - mean_pers, np.nan),
                bottom=mean_pers,
                facecolor=color,
                edgecolor="white",
                linewidth=1,
                width=dq,
                alpha=0.9,
            )
            ax.axhline(mean_pers, color=COLORS[3], ls="dashed", lw=1)
    fig.supylabel("Persistence [s/m]")
    axes[0, 0].set_ylim(0, 0.8)
    if save:
        if folder is None:
            folder = "jet_props_misc"
        plt.savefig(f"{FIGURES}/{folder}/props_vs_catd_bw{suffix}.pdf")
    return fig


def func_mean(col):
    if ":" in col and col.split(":")[-1] == "var":
        return pl.col(col.split(":")[0]).var()
    return pl.col(col).mean()


def mean_confidence(col: pl.Series, q: float) -> pl.Series:
    n = (col.is_not_null() & col.is_not_nan()).sum()
    mu = col.mean()
    s_sq = col.var()
    if s_sq is None:
        return None
    s = np.sqrt(s_sq)
    sign = 1 - 2 * int(q < 0.5)
    q = q if q < 0.5 else 1 - q
    if n > 10:
        to_ret = mu + sign * np.abs(normal_dist.ppf(q=q)) / np.sqrt(n) * s
    else:
        to_ret = mu + sign * s / np.sqrt(n) * t.ppf(q=1 - q, df=n - 1)
    to_ret = np.clip(to_ret, mu - 5 * s, mu + 5 * s)
    return to_ret


def var_confidence(col: pl.Series, q) -> float:
    n = (col.is_not_null() & col.is_not_nan()).sum()
    s_sq = col.var()
    if s_sq is None:
        return None
    sign = 1 - 2 * int(q < 0.5)
    if n > 50:
        q = q if q < 0.5 else 1 - q
        to_ret = s_sq + sign * np.sqrt(2 / n) * np.abs(normal_dist.ppf(q)) * s_sq
    else:
        to_ret = (n - 1) * s_sq / chi2.ppf(1 - q, df=n - 1)
    return np.clip(to_ret, 0, s_sq * 2)


def func_q(col, q):
    if ":" in col and col.split(":")[-1] == "var":
        return pl.col(col.split(":")[0]).map_batches(
            partial(var_confidence, q=q), return_dtype=pl.Float64(), returns_scalar=True
        )
    return pl.col(col).map_batches(
        partial(mean_confidence, q=q), return_dtype=pl.Float64(), returns_scalar=True
    )


def _inner_common(
    data_vars,
    spell_of_jet,
    axes,
    i,
    j,
    n_col,
    n_fig,
    jet,
    all_letters,
    colors,
    colors_cs,
    one_ax_each,
    only_one,
):
    data_var = data_vars[i]
    row_index = i % n_col
    col_index = (i // n_col) * 2 + j if one_ax_each else i // n_col
    ax = axes[col_index, row_index]
    i_letter = i
    if one_ax_each:
        i_letter = i_letter + n_fig * len(data_vars)
    letter = all_letters[i_letter]
    factor, title = common_title(data_var)
    title = f"{letter}) {title}"
    if j == 0 or only_one:
        ax.set_title(title)
    if one_ax_each and spell_of_jet == jet:
        ax.spines[["left", "right", "top", "bottom"]].set_color(COLORS[2 - j])
        ax.spines[["left", "right", "top", "bottom"]].set_linewidth(2)
    return ax, factor, hex2color(colors[j]), hex2color(colors_cs[j]), one_ax_each


def _prep_data_relative(
    props: pl.DataFrame,
    spells: pl.DataFrame,
    season: pl.Series,
    data_vars: list[str],
) -> tuple[pl.DataFrame]:
    props_masked = spells.join(props, on="time").sort("spell", "jet", "relative_index")
    aggs = {col: func_mean(col) for col in data_vars}
    aggs = aggs | {"alive": pl.col("time").len()}
    mean_ps = (
        props_masked.group_by("relative_time", "jet")
        .agg(**aggs)
        .sort("relative_time", "jet")
    )
    aggs_ = {col: func_q(col, 0.05) for col in data_vars}
    q05 = (
        props_masked.group_by("relative_time", "jet")
        .agg(**aggs_)
        .sort("relative_time", "jet")
    )
    aggs_ = {col: func_q(col, 0.95) for col in data_vars}
    q95 = (
        props_masked.group_by("relative_time", "jet")
        .agg(**aggs_)
        .sort("relative_time", "jet")
    )
    means = props.group_by("jet", maintain_order=True).agg(**aggs)
    alive_spells = (
        props_masked.group_by("relative_index")
        .agg(pl.col("spell").n_unique())
        .sort("relative_index")["spell"]
    )
    return mean_ps, q05, q95, means, alive_spells


def _plot_relative(
    data: tuple[pl.DataFrame],
    props_masked: pl.DataFrame,
    data_vars: list[str],
    case_studies_: int | None,
    j: int,
    jet: str,
    this_inner_common: Callable,
    show_alive: bool = False,
    mode: Literal["spaghetti", "shading"] = "shading",
):
    mean_ps, q05, q95, means, alive_spells = data
    to_plot = mean_ps.filter(pl.col("jet") == jet)
    if case_studies_ is not None:
        to_plot_cs = props_masked.filter(
            pl.col("spell") == case_studies_, pl.col("jet") == jet
        )
        x_cs = to_plot_cs["relative_time"].dt.total_hours().to_numpy() / 24
    else:
        to_plot_cs = None
    q05_ = q05.filter(pl.col("jet") == jet)
    q95_ = q95.filter(pl.col("jet") == jet)
    x = to_plot["relative_time"].dt.total_hours().to_numpy() / 24
    for i, data_var in zip(range(len(data_vars)), data_vars):
        ax, factor, color, color_cs, _ = this_inner_common(i=i, j=j, jet=jet)
        if mode == "spaghetti":
            for _, this_one in props_masked.group_by("spell"):
                this_one = this_one.filter(pl.col("jet") == jet)
                x_ = this_one["relative_time"].dt.total_hours().to_numpy() / 24
                y = this_one[data_var] / factor
                ax.plot(x_, y, color=color, lw=0.5, alpha=0.5)
        elif mode == "shading":
            ax.fill_between(
                x,
                q05_[data_var] / factor,
                q95_[data_var] / factor,
                color=color,
                alpha=0.4,
            )
        ax.plot(x, to_plot[data_var] / factor, color=color, lw=2.5)
        mean = means.filter(pl.col("jet") == jet)[data_var].item() / factor
        ax.plot([x[0], x[-1]], [mean, mean], color=color, ls="dashed", lw=2)
        if to_plot_cs is not None:
            ax.plot(x_cs, to_plot_cs[data_var] / factor, color=color_cs, lw=1.5)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.axvline(0, zorder=1, color="black", lw=2)
        if show_alive:
            alive_spells = alive_spells.to_numpy()
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            ybounds = [
                ylim[0] - 0.05 * (ylim[1] - ylim[0]),
                ylim[0] + 0.05 * (ylim[1] - ylim[0]),
            ]
            ax.pcolormesh(
                x,
                ybounds,
                alive_spells[None, :-1],
                zorder=-10,
                cmap=colormaps.greys,
                alpha=0.7,
                vmin=0,
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
    return ax


def _prep_data_box(
    props: pl.DataFrame,
    spells: pl.DataFrame,
    season: pl.Series,
    data_vars: list[str],
) -> tuple[np.ndarray]:
    aggs = {col: func_mean(col) for col in data_vars}
    means = props.group_by("jet", maintain_order=True).agg(**aggs)
    
    n_bootstraps = 1000
    props_masked = spells.join(props, on="time").sort("spell", "relative_index", "jet")

    arrs = (
        props_masked.group_by(pl.col("relative_index") > 0, "jet")
        .agg(
            *[
                pl.col(data_var).filter(pl.col(data_var).is_finite())
                for data_var in data_vars
            ]
        )
        .sort("relative_index", "jet")
    )

    times = create_bootstrapped_times(spells, season, n_bootstraps)
    props_masked = times.join(props, on="time")
    props_masked = (
        props_masked.group_by("sample_index", pl.col("relative_index") > 0, "jet")
        .agg(*[pl.col(data_var).median() for data_var in data_vars])
        .sort("sample_index", "relative_index", "jet")
    )
    props_masked = props_masked.join(means, on="jet").select(
        "sample_index", 
        "relative_index",
        "jet",
        *[(pl.col(var) - pl.col(f"{var}_right")).abs() for var in data_vars]
    )
    pvals = props_masked.group_by(
        "jet", pl.col("relative_index") > 0, maintain_order=True
    ).agg(*[pl.col(data_var).rank().last() / (n_bootstraps + 1) for data_var in data_vars])
    # pvals = pvals.with_columns(
    #     [
    #         pl.min_horizontal(pl.col(data_var), 1 - pl.col(data_var)) * 2
    #         for data_var in data_vars
    #     ]
    # )
    # medians = props_masked.group_by(
    #     pl.col("relative_index") > 0, "jet", maintain_order=True
    # ).agg([pl.col(data_var).last() for data_var in data_vars])
    return arrs, pvals, means


def _lighten(
    colors: np.ndarray, 
    ds: float = 0.4, 
    dv: float = -0.2
) -> np.ndarray:
    n_colors = len(colors)
    colors = rgb_to_hsv(colors[:, :3])
    offset = np.asarray([0, ds, dv])[None, :] * np.asarray([-1, 0])[:, None]
    colors = colors + offset[:, None, :]
    colors = colors.transpose(1, 0, 2).reshape(2 * n_colors, 3)
    colors = np.clip(colors, 0.01, 1)
    colors = hsv_to_rgb(colors)
    return colors


def _plot_box(
    data: tuple[pl.DataFrame],
    props_masked: pl.DataFrame,
    data_vars: list[str],
    case_studies_: int | None,
    j: int,
    jet: str,
    this_inner_common: Callable,
):
    arrs, pvals, means = data
    to_plot = arrs.filter(pl.col("jet") == jet)
    if case_studies_ is not None:
        to_plot_cs = (
            props_masked
            .filter(
                pl.col("spell") == case_studies_, pl.col("jet") == jet
            )
            .group_by(pl.col("relative_index") > 0)
            .agg(*[pl.col(data_var).median() for data_var in data_vars])
            .sort("relative_index")
        )
    else:
        to_plot_cs = None
    pvals = pvals.filter(pl.col("jet") == jet)
    signif = 0.05
    x = np.asarray([0, 1])
    for i, data_var in zip(range(len(data_vars)), data_vars):
        ax, factor, color, color_cs, one_ax_each = this_inner_common(i=i, j=j, jet=jet)
        if one_ax_each:
            width = 0.5
        else:
            width = 0.3
            x = x + (1 - 2 * j) * width / 2
        colors = _lighten(np.array([color]), 0.4, -0.2)
        colors_cs = _lighten(np.array([color_cs]), 0.4, -0.2)
        to_plot_ = to_plot.select(pl.col(data_var).list.eval(pl.element() / factor))
        to_plot_ = list(to_plot_[data_var])
        bplot = ax.boxplot(to_plot_, positions=x, widths=width, patch_artist=True, sym="")
        for patch, color_, pval in zip(bplot["boxes"], colors, pvals[data_var]):
            patch.set_facecolor(color_)
            if pval > 1 - signif:
                patch.set_linewidth(2)
        for median in bplot["medians"]:
            median.set_color("black")
        for x_, median, pval in zip(x, bplot["medians"], pvals[data_var]):
            if pval > 1 - signif:
                ax.scatter(x_, median.get_ydata()[0], s=100, zorder=20, color="white", marker="+", lw=3)
        
        mean = means.filter(pl.col("jet") == jet)[data_var].item() / factor
        ax.axhline(mean, color=color, ls="dashed", lw=2, zorder=-2)
        if to_plot_cs is not None:
            ax.scatter(x + width / 4, to_plot_cs[data_var] / factor, color="black", s=100, lw=3, zorder=30, marker="x")
    return ax


def _common_around_spells(
    props: pl.DataFrame,
    spells: pl.DataFrame,
    season: pl.Series,
    data_vars: list[str],
    prep_data_func: Callable,
    plot_func: Callable,
    *,
    n_figs: int = 1,
    n_col: int = 2,
    n_row: int | None = None,
    col_width: float = 2.0,
    row_height: float = 1.7,
    min_alive: int = 10,
    one_ax_each: bool = False,
    only_one: bool = False,
    filter_stj: bool = False,
    colors: dict | None = None,
    case_studies: dict[str, int] | None = None,
    days_before: int = 4,
    title_base: str = "persistent lifecycles of the",
    **kwargs,
) -> Figure:
    spells_of = spells["spell_of"].unique(maintain_order=True).to_list()
    if only_one:
        one_ax_each = False
    if colors is None:
        colors = {spell_of: [COLORS[2], COLORS[1]] for spell_of in spells_of}
    if n_row is None:
        n_row = int(ceil(len(data_vars) / n_col))
    if case_studies is None:
        case_studies: dict = {spell_of: None for spell_of in spells_of}
    colors_cs = [COLORS_EXT[11], "darkviolet"]
    total_width = col_width * n_col * n_figs
    total_height = row_height * n_row
    all_letters = ascii_lowercase + ascii_uppercase
    bigfig = plt.figure(figsize=(total_width, total_height), constrained_layout=True)
    subfigs = bigfig.subfigures(1, n_figs)
    if n_figs > 1:
        all_axes = [
            subfigs[n_fig].subplots(
                n_row * (1 + int(one_ax_each)), n_col, sharex="all", squeeze=False
            )
            for n_fig in range(n_figs)
        ]
    else:
        all_axes = [
            subfigs.subplots(
                n_row * (1 + int(one_ax_each)), n_col, sharex="all", squeeze=False
            )
        ]
    for ia, ja in product(range(all_axes[0].shape[0]), range(all_axes[0].shape[1])):
        for n_fig in range(1, n_figs):
            all_axes[0][ia, ja].sharey(all_axes[n_fig][ia, ja])
    if not isinstance(subfigs, Iterable):
        subfigs = [subfigs]

    for (
        n_fig,
        spell_of,
    ) in enumerate(spells_of):
        if "_" in spell_of:
            spell_of_jet, exp = spell_of.split("_")
            props_ = props.filter(pl.col("exp") == exp)
        else:
            spell_of_jet = spell_of
            props_ = props
        if filter_stj and spell_of == "STJ":
            times = props_.filter(pl.col("mean_lat") > 30).select("time")
            props_ = times.join(props_, on="time")
        colors_ = colors[spell_of]
        case_studies_ = case_studies[spell_of]
        n_fig_ = n_fig % n_figs
        fig = subfigs[n_fig_]
        axes = all_axes[n_fig_]
        spells_from_jet = spells.filter(pl.col("spell_of") == spell_of)
        if title_base == "persistent lifecycles of the":
            # temporary bandaid
            spells_from_jet = extend_spells(
                spells_from_jet, time_before=datetime.timedelta(days=days_before)
            )
        else:
            spells_from_jet = extend_spells(
                spells_from_jet,
                time_before=datetime.timedelta(days=days_before),
                time_after=datetime.timedelta(days=40),
            )
        spells_from_jet = spells_from_jet.filter(
            pl.col("spell").n_unique().over("relative_index") > min_alive
        )
        data = prep_data_func(props_, spells_from_jet, season, data_vars)
        props_masked = spells_from_jet.join(props_, on="time").sort("spell", "jet", "relative_index")
        this_inner_common = partial(
            _inner_common,
            data_vars=data_vars,
            spell_of_jet=spell_of_jet,
            axes=axes,
            n_col=n_col,
            n_fig=n_fig,
            all_letters=all_letters,
            colors=colors_,
            colors_cs=colors_cs,
            one_ax_each=one_ax_each,
            only_one=only_one,
        )
        for j, jet in enumerate(["STJ", "EDJ"]):
            if only_one and jet != spell_of_jet:
                continue
            plot_func(
                data,
                props_masked,
                data_vars,
                case_studies_,
                j,
                jet,
                this_inner_common=this_inner_common,
            )
        fig.suptitle(f"{props_masked['spell'].n_unique()} {title_base}  {spell_of_jet}")
    return bigfig


def plot_relative_time(
    props: pl.DataFrame,
    spells: pl.DataFrame,
    season: pl.Series,
    data_vars: list[str],
    *,
    n_figs: int = 1,
    n_col: int = 2,
    n_row: int | None = None,
    col_width: float = 2.0,
    row_height: float = 1.7,
    min_alive: int = 10,
    show_alive: bool = False,
    mode: Literal["spaghetti", "shading"] = "shading",
    one_ax_each: bool = False,
    only_one: bool = False,
    filter_stj: bool = False,
    colors: dict | None = None,
    case_studies: dict[str, int] | None = None,
    days_before: int = 4,
    title_base: str = "persistent lifecycles of the",
) -> Figure:
    fig = _common_around_spells(
        props,
        spells,
        season,
        data_vars,
        _prep_data_relative,
        _plot_relative,
        n_figs=n_figs,
        n_col=n_col,
        n_row=n_row,
        col_width=col_width,
        row_height=row_height,
        min_alive=min_alive,
        one_ax_each=one_ax_each,
        only_one=only_one,
        filter_stj=filter_stj,
        colors=colors,
        case_studies=case_studies,
        days_before=days_before,
        title_base=title_base,
        show_alive=show_alive,
        mode=mode,
    )
    for subfig in fig.subfigs:
        subfig.supxlabel("Relative time around onset [days]")
    return fig


def plot_box_relative(
    props: pl.DataFrame,
    spells: pl.DataFrame,
    season,
    data_vars: list[str],
    n_figs: int = 1,
    n_col: int = 2,
    n_row: int | None = None,
    col_width: float = 2.0,
    row_height: float = 1.7,
    one_ax_each: bool = False,
    only_one: bool = False,
    filter_stj: bool = False,
    colors: dict | None = None,
    case_studies: dict[str, int] | None = None,
    days_before: int = 4,
    title_base: str = "persistent lifecycles of the",
) -> Figure:
    fig = _common_around_spells(
        props,
        spells,
        season,
        data_vars,
        _prep_data_box,
        _plot_box,
        n_figs=n_figs,
        n_col=n_col,
        n_row=n_row,
        col_width=col_width,
        row_height=row_height,
        min_alive=0,
        one_ax_each=one_ax_each,
        only_one=only_one,
        filter_stj=filter_stj,
        colors=colors,
        case_studies=case_studies,
        days_before=days_before,
        title_base=title_base,
    )
    labels = [
        "Before \n onset",
        "During \n lifecycle",
    ]
    if one_ax_each:
        n_row = n_row * 2
    for subfig in fig.subfigs:
        for i, ax in enumerate(subfig.axes):
            if i // n_row < n_col - 1:
                continue
            ax.set_xticks([0, 1], labels=labels)
    return fig


def plot_interp(
    variables: dict,
    prefix: str,
    ipath: Path,
    jet: str,
    square_len: float = 3,
    n_col: int = 4,
    pad: float = 0.0,
    fraction: float = 0.12,
    alpha: float = 0.05,
    transpose: bool = False,
    handle_pvals: Literal["hide", "hatch"] = "hide",
    quivers: dict | None = None,
) -> Figure:
    if quivers is None:
        quivers = {}
    cbar_kwargs = dict(pad=pad, fraction=fraction, spacing="proportional")
    if transpose:
        n_row = n_col
        n_col = int(np.ceil(len(variables) / n_row))
        width = square_len * n_col * (1 + pad + fraction)
        height = square_len * n_row
        fig, axes = plt.subplots(
            n_row,
            n_col,
            figsize=(width, height),
            sharex="all",
            sharey="all",
            constrained_layout=True,
        )
        letters = np.asarray(list(ascii_lowercase[: n_col * n_row]))
        letters = letters.reshape(axes.shape)
        axes = axes.T.ravel()
        letters = letters.T.ravel()
    else:
        n_row = int(np.ceil(len(variables) / n_col))
        width = square_len * n_col * (1 + pad + fraction)
        height = square_len * n_row
        fig, axes = plt.subplots(
            n_row,
            n_col,
            figsize=(width, height),
            sharex="all",
            sharey="all",
            constrained_layout=True,
        )
        axes = axes.ravel()
        letters = ascii_lowercase
    for i, letter, ax, (varname_full, props) in zip(
        range(1000), letters, axes, variables.items()
    ):
        nlevels, cmap, (min_, max_) = props

        varname, mode = varname_full.split(":")
        varname_no_number = varname.rstrip("0123456789")
        long_name = PRETTIER_VARNAME.get(varname, varname)
        grad = mode[-4:] == "grad"
        is_polar = jet == "EDJ"
        if isinstance(nlevels, int):
            levels = MaxNLocator(nlevels).tick_values(min_, max_)
        else:
            levels = nlevels
        factor = FACTORS.get(varname, 1)
        ofile = ipath.joinpath(f"{prefix}{jet}_{varname_full}.nc")
        try:
            to_plot = xr.open_dataarray(ofile)
        except FileNotFoundError:
            if varname == "PV":
                varname = "PV350" if jet == "STJ" else "PV330"
                varname_full = f"{varname}:{mode}"
                ofile = ipath.joinpath(f"{prefix}{jet}_{varname_full}.nc")
                to_plot = xr.open_dataarray(ofile)
        y = to_plot.n / 1e6
        ofile_pvals = ipath.joinpath(f"{prefix}{jet}_{varname_full}_pvals.nc")
        if ofile_pvals.is_file():
            if handle_pvals != "hide":
                levels = np.delete(levels, np.where(np.abs(levels) < 1e-3)[0])
            norm = BoundaryNorm(levels, cmap.N)
            pvals = xr.open_dataarray(ofile_pvals)
            pvals_ = pvals.values.ravel()
            sort_order = np.argsort(pvals_)
            try:
                cutoff = np.amax(
                    np.where(
                        pvals_[sort_order] <= np.linspace(0, 1, len(sort_order)) * alpha
                    )[0]
                )
                filter_ = np.argsort(sort_order).reshape(pvals.shape) <= cutoff
            except ValueError:
                filter_ = pvals.values < alpha
            if handle_pvals == "hide":
                tplt = to_plot.where(filter_).values / factor
            elif handle_pvals == "hatch":
                tplt = to_plot.values / factor
            im = ax.pcolormesh(
                to_plot.norm_index,
                y,
                tplt,
                shading="nearest",
                cmap=cmap,
                norm=norm,
            )
            if handle_pvals == "hatch":
                _ = ax.pcolor(
                    to_plot.norm_index,
                    y,
                    pvals.where(filter_),
                    hatch="\\\\",
                    facecolor="none",
                    edgecolor="black",
                    hatch_linewidth=2.0,
                    linewidth=0,
                    rasterized=True,
                )
        else:
            norm = BoundaryNorm(levels, cmap.N)
            im = ax.pcolormesh(
                to_plot.norm_index,
                y,
                to_plot.values / factor,
                shading="nearest",
                cmap=cmap,
                norm=norm,
            )
        ax.plot([-0.5, 1.5], [0, 0], lw=2, color=COLORS[2 - int(is_polar)])
        ax.set_xlim(0, 1)
        quiver_ = quivers.get(varname_full, None)
        if quiver_ is not None:
            u, v, kwargs_quiv = quiver_
            u = xr.load_dataarray(ipath.joinpath(f"{prefix}{jet}_{u}.nc"))[::2, ::2]
            v = xr.load_dataarray(ipath.joinpath(f"{prefix}{jet}_{v}.nc"))[::2, ::2]
            print(u.shape, v.shape)
            ax.quiver(u.norm_index, u.n / 1e6, u.values, v.values, **kwargs_quiv)
        if factor == 1:
            factor_str = ""
        else:
            factor_str = str(int(np.log10(np.abs(factor))))
            factor_str = r"$10^{" + factor_str + r"} \cdot $"
        unit = UNITS.get(varname_no_number, UNITS.get(varname, "$~$"))
        unit = factor_str + unit
        unit = unit + r"$/1000\,\mathrm{km}$" if grad else unit
        unit = "pp" if unit == r"$\%$" and mode == "anom" else unit
        mode_pretty = mode.split("_")
        mode_pretty = f"{mode_pretty[0]} of {mode_pretty[1]}" if "_" in mode else mode
        ax.set_title(f"{letter}) {long_name}, {mode_pretty} [{unit}]", fontsize=13)
        fig.colorbar(im, ax=ax, **cbar_kwargs)
        if i >= (n_row - 1) * n_col and not transpose:
            ax.set_xlabel("Along jet coord.")
        if i % n_row == (n_row - 1) and transpose:
            ax.set_xlabel("Along jet coord.")
        if i % n_col == 0 and not transpose:
            ax.set_ylabel(r"Normal distance $[1000\,\mathrm{km}]$")
        if i < n_row and transpose:
            ax.set_ylabel(r"Normal distance $[1000\,\mathrm{km}]$")
    return fig
