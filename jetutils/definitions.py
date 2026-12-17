"""
This file contains commonly used definitions of paths and compute options, gotten from the file `$HOME/.jetutils.ini` if it exists, otherwise guessed.

It also contains all the constants to do physics, the common timeranges, the full names of jet variables as well as their units, default values and LaTeX symbols.

Finally, it contains a few functions that are useful all over.
"""
import configparser
import datetime
import os
import pickle as pkl
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from importlib import resources as impresources
from itertools import groupby, product
from multiprocessing import Pool
from pathlib import Path
from typing import Any, ClassVar, Optional

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from dask.diagnostics import ProgressBar  # to use without a specified dask client
from dask.distributed import progress  # to use with a specified dask client
from polars import Expr
from tqdm import tqdm

if "DATADIR" not in globals():
    np.set_printoptions(precision=5, suppress=True)

    # Try to find a .jetutils.ini
    config = configparser.ConfigParser()
    path_default_config = impresources.files("jetutils").joinpath("config.ini")
    path_override_config = Path.home().joinpath(".jetutils.ini")
    config.read([path_default_config, path_override_config])

    # if path_override_config.is_file():
    #     print("Found config override file at ", path_override_config)
    # else:
    #     print("No config override found at ", path_override_config, "Guessing everything")

    # For what's not found, guesses and prints the guesses
    DATADIR = config.get("PATHS", "DATADIR")
    FIGURES = config.get("PATHS", "FIGURES")
    RESULTS = config.get("PATHS", "RESULTS")
    N_WORKERS = config.get("COMPUTE", "N_WORKERS")
    MEMORY_LIMIT = config.get("COMPUTE", "MEMORY_LIMIT")

    if DATADIR == "guess":
        DATADIR = Path.cwd().joinpath("data")
        # print("Guessed DATADIR : ", DATADIR)
    if FIGURES == "guess":
        FIGURES = Path.cwd().joinpath("Figures")
        # print("Guessed FIGURES : ", FIGURES)
    if RESULTS == "guess":
        RESULTS = Path.cwd().joinpath("Results")
        # print("Guessed RESULTS : ", RESULTS)
    if N_WORKERS == "guess":
        if "SLURM_NTASKS" not in os.environ and "SLURM_CPUS_ON_NODE" not in os.environ:
            N_WORKERS = os.cpu_count()
        else:
            guess_1 = os.environ.get("SLURM_NTASKS", 1)
            guess_2 = os.environ.get("SLURM_CPUS_ON_NODE", 1)
            N_WORKERS = max(guess_1, guess_2)
        # print("Guessed N_WORKERS : ", N_WORKERS)
    N_WORKERS = int(N_WORKERS)
    if MEMORY_LIMIT == "guess":
        MEMORY_LIMIT = os.environ.get("SLURM_MEM_PER_CPU", None)
        if MEMORY_LIMIT is None:
            MEMORY_LIMIT = os.environ.get("SLURM_MEM_PER_NODE", 16000)
            MEMORY_LIMIT = int(MEMORY_LIMIT) // N_WORKERS
        MEMORY_LIMIT = f"{int(MEMORY_LIMIT) / 1000}GiB"
        # print("Guessed MEMORY_LIMIT per worker : ", MEMORY_LIMIT)

    COMPUTE_KWARGS = {
        "processes": True,
        "threads_per_worker": 1,
        "n_workers": N_WORKERS,
        "memory_limit": MEMORY_LIMIT,
    }

    CLIMSTOR = "/mnt/climstor/ecmwf/era5/raw"
    DEFAULT_VARNAME = "__xarray_dataarray_variable__"

    DATERANGE = pd.date_range("19590101", "20221231")
    TIMERANGE = pd.date_range("19590101", "20230101", freq="6h", inclusive="left")
    LEAPYEAR = pd.date_range("19600101", "19601231")
    JJADOYS = LEAPYEAR[np.isin(LEAPYEAR.month, [6, 7, 8])].dayofyear
    JJASDOYS = LEAPYEAR[np.isin(LEAPYEAR.month, [6, 7, 8, 9])].dayofyear
    YEARS = np.unique(DATERANGE.year)
    DATERANGE_SUMMER = DATERANGE[np.isin(DATERANGE.month, [6, 7, 8])]

    SMALLNAME = {
        "Geopotential": "z",
        "Wind": "s",
        "Temperature": "t",
        "Precipitation": "tp",
    }

    SHORTHAND = {
        "subtropical": "STJ",
        "polar": "EDJ",
    }

    PRETTIER_VARNAME = {
        "mean_lon": "Avg. longitude",
        "mean_lat": "Avg. latitude",
        "lat_over_europe": "Avg. lat. over Europe",
        "mean_lev": "Avg. p. level",
        "mean_s": "Avg. speed",
        "mean_P": "Avg. p. level",
        "mean_theta": r"Avg. $\theta$ level",
        "lon_star": "Lon. of max. speed",
        "lat_star": "Lat. of max. speed",
        "s_star": "Max. speed",
        "lon_ext": "Extent in lon.",
        "lat_ext": "Extent in lat.",
        "tilt": "Tilt",
        "waviness1": "Linear waviness",
        "waviness2": "Flat waviness",
        "wavinessR16": "R16 waviness",
        "wavinessDC16": "DC16 waviness",
        "wavinessFV15": "FV15 waviness",
        "width": "Width",
        "int": "Integrated speed",
        "int_low": "Intd. speed low level",
        "int_over_europe": "Intd. speed over Eur.",
        "persistence": "Lifetime",
        "njets": r"\# Jets",
        "int_ratio": "Ratio low / high ints",
        "com_speed": "COM speed",
        "double_jet_index": "Double jet index",
        "ratio": "Baroclinicity proxy",
        "mean_lat:var": "Latitude var.",
        "mean_s:var": "Speed var.",
        "mean_lat_var": "Roll. lat. var.",
        "mean_s_var": "Roll. speed var.",
        "slowness": "Slowness",
        "slowness_catd": "Slowness",
        "slowness_sum": "Persistence",
        "pers": "Persistence",
        "pers_catd": "Persistence",
        #
        "t2m": "2m temp.",
        "t": "T",
        "eady": "eady g.r. (u,v)" ,
        "eady_s": "eady g.r. (U)",
        "tp": "6H-prec.",
        "PV": "PV",
        "EMFconv": "EMF conv.",
        "u": "$u$",
        "usq": "$u**2$",
        "v": "$v$",
        "vsq": "$v**2$",
        "s": "$U$",
        "vort": r"$\zeta",
        "zeta": r"$\zeta$",
        "theta": r"$\theta$@$2\,\mathrm{PVU}$",
        "theta2PVU": r"$\theta$@2PVU",
        "theta300": r"$\theta$@$300\,\mathrm{hPa}$",
        "z": "$z$",
        "t_low": r"Air Temp. at $1000\,\mathrm{hPa}$",
        "DTCOND": r"Latent T. tend.",
        "PTTEND": r"T. tend. from physics",
        "AAVO": "AWB",
        "CAVO": "CWB",
        "APVO": "AWB",
        "CPVO": "CWB",
        "DPVO": "DWB",
        "SAPVS": "Strato. AWB",
        "SCPVS": "Strato. CWB",
        "TAPVS": "Tropo. AWB",
        "TCPVS": "Tropo. CWB",
        "F1": "$F_1$",
        "F2": "$F_2$",
        "F3": "$F_3$",
        "hor": "EMF conv.",
        "vert": "Vert. eddy forcing",
        "vert_extra": "Vert. eddy forcing, extra",
        "regime": "Weather regime",
    }
    
    UNITS = {
        "mean_lon": r"$~^{\circ} \mathrm{E}$",
        "mean_lat": r"$~^{\circ} \mathrm{N}$",
        "mean_lev": r"$\mathrm{hPa}$",
        "mean_s": r"$\mathrm{m} \cdot \mathrm{s}^{-1}$",
        "lon_star": r"$~^{\circ} \mathrm{E}$",
        "lat_star": r"$~^{\circ} \mathrm{N}$",
        "lat_over_europe": r"$~^{\circ} \mathrm{N}$",
        "s_star": r"$\mathrm{m} \cdot \mathrm{s}^{-1}$",
        "lon_ext": r"$~^{\circ} \mathrm{E}$",
        "lat_ext": r"$~^{\circ} \mathrm{N}$",
        "tilt": r"$~^{\circ}$",
        "waviness1": r"$~^{\circ} \mathrm{N} / ~^{\circ} \mathrm{E}$",
        "waviness2": r"$~^{\circ} \mathrm{N}$",
        "wavinessR16": r"$~^{\circ} \mathrm{N} / ~^{\circ} \mathrm{E}$",
        "width": r"$\mathrm{m}$",
        "int": r"$\mathrm{m}^2 \cdot \mathrm{s}^{-1}$",
        "int_low": r"$\mathrm{m}^2 \cdot \mathrm{s}^{-1}$",
        "int_over_europe": r"$\mathrm{m}^2 \cdot \mathrm{s}^{-1}$",
        "persistence": r"$\mathrm{day}$",
        "com_speed": r"$\mathrm{m} \cdot \mathrm{s}^{-1}$",
        "mean_lat:var": r"$~^{\circ} \mathrm{E} ^2$",
        "mean_s:var": r"$\mathrm{m^2\cdot s^{-2}}$",
        "mean_lat_var": r"$~^{\circ} \mathrm{E} ^2$",
        "mean_s_var": r"$\mathrm{m^2\cdot s^{-2}}$",
        "slowness": r"$\mathrm{s}\cdot \mathrm{m}^{-1}$",
        "slowness_sum": r"$\mathrm{s}\cdot \mathrm{m}^{-1}$",
        "slowness_catd": r"$\mathrm{s}\cdot \mathrm{m}^{-1}$",
        "pers": r"$\mathrm{s}\cdot \mathrm{m}^{-1}$",
        "pers_catd": r"$\mathrm{s}\cdot \mathrm{m}^{-1}$",
        #
        "theta": r"$\mathrm{K}$",
        "PV": r"$\mathrm{PVU}$",
        "zeta": r"$\mathrm{AVU}$",
        "vort": r"$\mathrm{AVU}$",
        "t2m": r"$\mathrm{K}$",
        "t": r"$\mathrm{K}$",
        "t_up": r"$\mathrm{K}$",
        "t_low": r"$\mathrm{K}$",
        "tp": r"$\mathrm{mm}$",
        "EKE": r"$\mathrm{m}^{2}\mathrm{s}^{-2}$",
        "EMF": r"$\mathrm{m}^{2}\mathrm{s}^{-2}$",
        "EMFconv": r"$\mathrm{m}\mathrm{s}^{-2}$",
        "F": r"$\mathrm{m}^2\mathrm{s}^{-2}$",
        "hor": r"$\mathrm{m}\mathrm{s}^{-2}$",
        "vert": r"$\mathrm{m}\mathrm{s}^{-2}$",
        "vert_extra": r"$\mathrm{m}\mathrm{s}^{-2}$",
        "eady": r"$\mathrm{d}^{-1}$",
        "eady_s": r"$\mathrm{d}^{-1}$",
        "u": r"$\mathrm{m}\mathrm{s}^{-1}$",
        "usq": r"$\mathrm{m}^{2}\mathrm{s}^{-2}$",
        "v": r"$\mathrm{m}\mathrm{s}^{-1}$",
        "vsq": r"$\mathrm{m}^{2}\mathrm{s}^{-2}$",
        "s": r"$\mathrm{m}\mathrm{s}^{-1}$",
        "z": r"$\mathrm{m}$",
        "DTCOND": r"$\mathrm{K}\mathrm{d}^{-1}$",
        "PTTEND": r"$\mathrm{K}\mathrm{d}^{-1}$",
        "APVO": r"\%",
        "CPVO": r"\%",
        "DPVO": r"\%",
        "AAVO": r"\%",
        "CAVO": r"\%",
    }

    DEFAULT_VALUES = {
        "mean_lon": 0,
        "mean_lat": 45,
        "mean_lev": 250,
        "mean_theta": 300,
        "mean_s": 0,
        "lon_star": 0,
        "lat_star": 45,
        "s_star": 0,
        "lon_ext": 0,
        "lat_ext": 0,
        "tilt": 0,
        "waviness1": 0,
        "waviness2": 0,
        "wavinessR16": 0,
        "wavinessDC16": 0,
        "wavinessFV15": 0,
        "width": 0,
        "int": 0,
        "int_low": 0,
        "int_over_europe": 0,
        "persistence": 1,
        "njets": 0,
        "com_speed": 0,
        "double_jet_index": 0,
        "is_polar": True,
        "n_jets": 0,
        "flag": 0,
        "ratio": 0.3,
        "pers": 0.0,
    }
    
    FACTORS = {
        "int": 1e8,
        "int_over_europe": 1e8,
        "width": 1e5,
        "waviness1": 1e-2,
        "waviness2": 1e-2,
        "wavinessDC16": 1e-2,
        "wavinessFV15": 1e-2,
        "slowness": 1e-2,
        "slowness_catd": 1e-2,
    }
    
    FACTORS_UNITS = {
        "DTCOND": 86400,
        "PTTEND": 86400,
        "zeta": 1e5,
        "eady": 86400, # 1/s -> 1/d
        "eady_s": 86400, # 1/s -> 1/d
        # "PV": 1e6,
        "tp": 1000, # m/6h -> mm/6d
        "z": 1 / 9.8,
        "blocking_vm": 100,
        "AAVO": 100,
        "CAVO": 100,
        "APVO": 100,
        "CPVO": 100,
        "DPVO": 100,
        "SAPVS": 100,
        "SCPVS": 100,
        "TAPVS": 100,
        "TCPVS": 100,
    }

    for var, plev in product(["u", "usq", "v", "vsq", "s", "t", "EMF", "EMFconv", "zeta", "vort", "z", "PTTEND", "DTCOND", "AAVO", "CAVO"], [200, 225, 250, 300, 350, 500, 850]):
        key = f"{var}{plev}"
        PRETTIER_VARNAME[key] = f"{PRETTIER_VARNAME.get(var, var)}@${plev}" + r"\,\mathrm{hPa}$"
        UNITS[key] = UNITS.get(var, "")
        FACTORS_UNITS[key] = FACTORS_UNITS.get(var, 1)
        
    for var, thetalev in product(["PV", "APVO", "CPVO", "DPVO", "SAPVS", "SCPVS", "TAPVS", "TCPVS"], [320, 330, 340, 350]):
        key = f"{var}{thetalev}"
        PRETTIER_VARNAME[key] = f"{PRETTIER_VARNAME.get(var, var)}@${thetalev}" + r"\,\mathrm{K}$"
        UNITS[key] = UNITS.get(var, "")
        FACTORS_UNITS[key] = FACTORS_UNITS.get(var, 1)
        
    for var, thetalev, days in product(["EKE", "EMFconv"], [320, 330, 340, 350], [10, 20, 30]):
        key = f"{var}{thetalev}_{days}days"
        PRETTIER_VARNAME[key] = f"{PRETTIER_VARNAME.get(var, var)}@${thetalev}" + r"\,\mathrm{K}$" + f", {days}d"
        UNITS[key] = UNITS.get(var, "")
        FACTORS_UNITS[key] = FACTORS_UNITS.get(var, 1)
        
    for var, plev, days in product(["EKE", "hor", "vert"], [850, 300, 250, 225, 200], [5, 10, 20, 30]):
        key = f"{var}{plev}_{days}days"
        PRETTIER_VARNAME[key] = f"{PRETTIER_VARNAME.get(var, var)}@${plev}" + r"\,\mathrm{hPa}$" + f", {days}d"
        UNITS[key] = UNITS.get(var, "")
        FACTORS_UNITS[key] = FACTORS_UNITS.get(var, 1)
    
    for var in ["PV", "APVO", "DPVO", "CPVO", "SAPVS", "SCPVS", "TAPVS", "TCPVS"]:
        key = f"{var}any"
        PRETTIER_VARNAME[key] = f"{PRETTIER_VARNAME.get(var, var)}@320 to " + r"$350\,\mathrm{K}$"
        UNITS[key] = UNITS.get(var, "")
        FACTORS_UNITS[key] = FACTORS_UNITS.get(var, 1)
        
    LATEXY_VARNAME = {
        "mean_lon": r"$\overline{\lambda}$",
        "mean_lat": r"$\overline{\phi}$",
        "mean_lev": r"$\overline{p}$",
        "mean_s": r"$\overline{U}$",
        "lon_star": r"$\lambda_{s^*}$",
        "lat_star": r"$\phi_{s^*}$",
        "s_star": r"$s^*$",
        "lon_ext": r"$\Delta \lambda$",
        "lat_ext": r"$\Delta \phi$",
        "tilt": r"$\overline{\frac{\mathrm{d}\phi}{\mathrm{d}\lambda}}$",
        "waviness1": r"$s_1$",
        "waviness2": r"$s_2$",
        "wavinessR16": r"$s_3$",
        "wavinessDC16": r"$s_4$",
        "wavinessFV15": r"$s_5$",
        "width": "$w$",
        "int": r"$\int s \mathrm{d}\lambda$",
        "int_low": r"$\int_{700\text{ hPa}} s \mathrm{d}\lambda$",
        "int_over_europe": r"$\int_{\mathrm{Eur.}} s \mathrm{d}\lambda$",
        "persistence": r"$\Delta t$",
        "ratio": r"$\frac{s^*}{s_{500}}$",
    }

    SEASONS = {
        "DJF": [1, 2, 12],
        "MAM": [3, 4, 5],
        "JJA": [6, 7, 8],
        "SON": [9, 10, 11],
    }

    MONTH_NAMES = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    
    DUNCANS_REGIONS_NAMES = [
        "Iberian",
        "West.",
        "South.",
        "North.",
        "East.",
        "N-E.",
    ]
    
    GRAMS_WR_NAMES = ["No", "AT", "ZO", "ScTr", "AR", "EuBL", "ScBL", "GL"]

    RADIUS = 6.371e6  # m
    OMEGA = 7.2921e-5  # rad.s-1
    KAPPA = 0.2854
    R_SPECIFIC_AIR = 287.0500676
    C_P_AIR = 1005 # J/kg/K


def degcos(x: float | np.ndarray) -> float:
    """
    Cosine of an angle expressed in degrees

    Parameters
    ----------
    x : float
        Angle in degrees

    Returns
    -------
    float
        Cosine result
    """
    return np.cos(np.radians(x))


def degsin(x: float) -> float:
    """
    Sine of an angle expressed in degrees

    Parameters
    ----------
    x : float
        Angle in degrees

    Returns
    -------
    float
        Sine results
    """
    return np.sin(np.radians(x))


def maybe_circular_mean(x: float) -> float:
    """
    Circular mean of a number already converted to radians

    Parameters
    ----------
    x : float
        Angle in degrees

    Returns
    -------
    float
        Circular mean
    """
    dx = np.unique(x)
    dx = dx[1] - dx[0]
    if np.all(np.abs(np.diff(x)) < 2 * dx):
        return np.mean(x)
    return np.atan2(np.mean(np.sin(x)), np.mean(np.cos(x)))


def to_expr(expr: Expr | str, maybe_signed: bool = False) -> Expr:
    """
    Make sure it's an `Expr`.

    Parameters
    ----------
    expr : Expr | str
        Either already an `Expr`, or a `str` to be turned into one.

    Returns
    -------
    Expr
        Same as input or `pl.col(expr)`
    """
    if isinstance(expr, str):
        if maybe_signed and expr[0] == "-":
            expr = - pl.col(expr[1:])
        else:
            expr = pl.col(expr)
    return expr


def save_pickle(to_save: Any, filename: str | Path) -> None:
    """
    Save a pickleable object to file

    Parameters
    ----------
    to_save : Any
        Pickleable
    filename : str | Path
        path, it's better if it ends in `.pkl`
    """
    with open(filename, "wb") as handle:
        pkl.dump(to_save, handle)


def load_pickle(filename: str | Path) -> Any:
    """
    Save a pickleable object to file

    Parameters
    ----------
    filename : str | Path
        path, it's better if it ends in `.pkl`
        
    Returns
    -------
    Any
        Pickled object
    """
    with open(filename, "rb") as handle:
        to_ret = pkl.load(handle)
    return to_ret





def to_zero_one(X: np.ndarray | pl.DataFrame):
    """
    Normalizes an arbitrary polars DataFrame or numpy Array to the range [0, 1] along one axis. The 0 axis if numpy, the columns if polars. Returns the original minimum and maximum to be able to revert.

    Parameters
    ----------
    X : np.ndarray | pl.DataFrame
        Input array

    Returns
    -------
    X : same as input
        Input normalised to the range [0, 1]
    
    Xmin : same as input, with one fewer dimension
        Original minimum of the data, used to revert this function
        
    Xmax : same as input, with one fewer dimension
        Original maximum of the data, used to revert this function
    """    
    def expr(col):
        return (pl.col(col) - pl.col(col).min()) / (
            pl.col(col).max() - pl.col(col).min()
        )

    if isinstance(X, pl.DataFrame):
        Xmin = X.min()
        Xmax = X.max()
        X = X.with_columns(expr(col) for col in X.columns)
        return X, Xmin, Xmax
    Xmin = np.nanmin(X, axis=0)
    Xmax = np.nanmax(X, axis=0)
    try:
        X = (X - Xmin[None, :]) / (Xmax - Xmin)[None, :]
    except IndexError:
        X = (X - Xmin) / (Xmax - Xmin)
    return X, Xmin, Xmax


def revert_zero_one(X, Xmin, Xmax):
    """
    Reverts the function to_zero_one().
    """
    def expr(col):
        return Xmin[0, col] + (Xmax[0, col] - Xmin[0, col]) * pl.col(col)

    if isinstance(X, pl.DataFrame):
        X = X.with_columns(expr(col).alias(col) for col in X.columns)
        return X
    try:
        X = Xmin[None, :] + (Xmax - Xmin)[None, :] * X
    except IndexError:
        X = Xmin + (Xmax - Xmin) * X
    return X


def normalize(X):
    """
    Normalizes an arbitrary polars DataFrame or numpy Array to a standard normal along one axis. The 0 axis if numpy, the columns if polars. Returns the original minimum and maximum to be able to revert.

    Parameters
    ----------
    X : np.ndarray | pl.DataFrame
        Input array

    Returns
    -------
    X : same as input
        Input normalised to a standard normal
    
    meanX : same as input, with one fewer dimension
        Original minimum of the data, used to revert this function
        
    stdX : same as input, with one fewer dimension
        Original maximum of the data, used to revert this function
    """    
    def expr(col):
        return (pl.col(col) - pl.col(col).mean()) / pl.col(col).std()

    if isinstance(X, pl.DataFrame):
        meanX = X.mean()
        stdX = X.std()
        X = X.with_columns(expr(col) for col in X.columns)
        return X, meanX, stdX
    meanX = X.mean(axis=0)
    stdX = X.std(axis=0)
    try:
        X = (X - meanX[None, :]) / stdX[None, :]
    except IndexError:
        X = (X - meanX) / stdX
    return X, meanX, stdX


def revert_normalize(X, meanX, stdX):
    """
    Reverts the function normalize().
    """
    def expr(col):
        return meanX[0, col] + stdX[0, col] * pl.col(col)

    if isinstance(X, pl.DataFrame):
        X = X.with_columns(expr(col).alias(col) for col in X.columns)
        return X
    try:
        X = X * stdX[None, :] + meanX[None, :]
    except IndexError:
        X = X * stdX + meanX
    return X


def _dimvals(da: xr.DataArray | xr.Dataset, dim: str):
    if dim != "time":
        return da[dim].values
    return da[dim].values.astype("datetime64[ms]")


def _indexer_from_da(da: xr.DataArray | xr.Dataset):
    if isinstance(da, xr.DataArray):
        dims = list(da.dims)
    else:
        dims = []
        for var in da.data_vars:
            these_dims = list(da[var].dims)
            if len(these_dims) > len(dims):
                dims = these_dims
    if len(dims) == 0:
        return pl.DataFrame()
    indexer = pl.Series(dims[0], _dimvals(da, dims[0])).to_frame()
    for dim in dims[1:]:
        indexer_ = pl.Series(dim, _dimvals(da, dim)).to_frame()
        indexer = indexer.join(indexer_, how="cross")
    return indexer


def _da_to_polars(da: xr.DataArray):
    df = _indexer_from_da(da)
    value_name = "values" if da.name is None else da.name
    df = df.with_columns(**{value_name: da.values.ravel()})
    return df


def xarray_to_polars(ds: xr.DataArray | xr.Dataset):
    if isinstance(ds, xr.DataArray):
        return _da_to_polars(ds)
    indexer = _indexer_from_da(ds)
    for var in ds.data_vars:
        indexer = indexer.with_columns(**{var: ds[var].values.ravel()})
    return indexer


def polars_to_xarray(df: pl.DataFrame, index_columns: Sequence[str]):
    """
    Turns a polars DataFrame into a xarray DataArray if possible, a Dataset otherwise. Which columns of `df` will be dimensions of the xarray output cannot be inferred from `df` and have to be passed as `index_columns`.
    
    Parameters
    ----------
    df : pl.DataFrame
        Input array
        
    index_columns : list[str]
        Which columns of `df` to use as dimensions for the xarray object
        
    Returns
    -------
    da : xr.DataArray or xr.Dataset
        Data transformed in to a xarray object. If `df` had only index columns and one other column (inferred to be the data), `da` will be turned into a DataArray. If there are several other columns, then it stays a Dataset.
    """
    ds = xr.Dataset.from_dataframe(df.to_pandas().set_index(index_columns))
    data_vars = list(ds.data_vars)
    if len(data_vars) == 1:
        ds = ds[data_vars[0]]
    return ds

default_index_columns = (
    "number",
    "member",
    "forecast_init",
    "time",
    "cluster",
    "jet ID",
    "jet",
    "spell",
    "relative_index",
    "relative_time",
    "sample_index",
    "inside_index",
)

def get_index_columns(
    df,
    potentials: list[str] | tuple[str] | None = None,
) -> list[str]:
    """
    Finds columns in `df` that represent an index imformation more than a data information in the context of this package.

    Parameters
    ----------
    df : pl.DataFrame
        Any DataFrame
    potentials : tuple, optional
        Potential names of column indices, by default ( "member", "time", "cluster", "jet ID", "spell", "relative_index", "relative_time", "sample_index", "inside_index", )

    Returns
    -------
    list
        list of columns in `potentials` that are columns in `df`.
    """
    if potentials is None:
        potentials: tuple[str] = default_index_columns
    index_columns: list[str] = [ic for ic in potentials if ic in df.collect_schema().names()]
    return index_columns


def extract_season_from_df(
    df: pl.DataFrame,
    season: list | str | tuple | int | None = None,
) -> pl.DataFrame:
    """
    Subsets a DataFrame containing a `"time"` column to a given season.
    """
    if season is None:
        return df
    if isinstance(season, str):
        season = SEASONS[season]
    if isinstance(season, int):
        season = [season]
    return df.filter(pl.col("time").dt.month().is_in(season))


def weighted_mean_pl(col: Expr | str, by: Expr | str | None = None):
    col = to_expr(col)
    if by is None:
        return col.mean()
    by = to_expr(by)
    return ((col * by).sum() / by.sum())


def circular_mean(col: Expr | str, weights: Expr | str | None = None):
    col = to_expr(col)
    col = col.radians()
    mean_sin = weighted_mean_pl(col.sin(), weights)
    mean_cos = weighted_mean_pl(col.cos(), weights)
    return pl.arctan2(mean_sin, mean_cos).degrees().alias(col.meta.output_name())


def case_insensitive_equal(str1: str, str2: str) -> bool:
    """
    Returns whether two strings are equal if all letters are lowercased.
    
    Examples
    --------
    >>> case_insensitive_equal("AbC", "aBc")
    True
    """
    return str1.casefold() == str2.casefold()


def infer_direction(to_plot: Any) -> int:
    """
    Infers the direction of an arbitrary array.

    Parameters
    ----------
    to_plot : Any
        Array or list of arrays

    Returns
    -------
    int
        -1 if the data is mostly negative, +1 if it is mostly positive and 0 if the data is symmetric
    """
    max_: float = max([np.nanmax(tplt) for tplt in to_plot])
    min_: float = min([np.nanmin(tplt) for tplt in to_plot])
    try:
        max_ = max_.item()
        min_ = min_.item()
    except AttributeError:
        pass
    sym: bool = np.sign(max_) == -np.sign(min_)
    sym = sym and np.abs(np.log10(np.abs(max_)) - np.log10(np.abs(min_))) <= 2
    if sym:
        return 0
    return 1 if np.abs(max_) > np.abs(min_) else -1


def labels_to_mask(labels: xr.DataArray | np.ndarray, as_da: bool = False) -> np.ndarray:
    """
    Turns an array of labels into a mask

    Parameters
    ----------
    labels : xr.DataArray | np.ndarray
        Array of labels.
    as_da : bool, optional
        If `labels` is a DataArray and `as_da` is True, then turns the output into a DataArray, by default False

    Returns
    -------
    xr.DataArray | np.ndarray of shape (*labels.shape, n_unique_labels)
        Boolean mask, of the same shape as labels plus one dimension / axis at position 0. If turned into a DataArray, that new dimension is named "cluster".
        
    Examples
    --------
    >>> labels_to_mask([1, 3, 2, 1])
    array([[True, False, False],
       [False, False, True],
       [False, True, False],
       [True, False, False]])
    """
    if isinstance(labels, np.ndarray):
        as_da = False
    else:
        coords = labels.coords.copy()
        labels = labels.values
    unique_labels = np.unique(labels)
    mask = labels[..., None] == unique_labels[None, :]
    if not as_da:
        return mask
    coords = coords.assign({"cluster": unique_labels})
    mask = xr.DataArray(mask, coords=coords)
    return mask


def get_region(da: xr.DataArray | xr.Dataset) -> tuple:
    """
    Extracts the lon-lat region spanned by an xarray object containing the `"lon"` and `"lat"` dimensions.

    Parameters
    ----------
    da : xr.DataArray | xr.Dataset
        Xarray object

    Returns
    -------
    minlon: float
        minimum longitude
    
    maxlon: float
        maximum longitude
        
    minlat: float
        minimum latitude
        
    maxlat: float
        maximum latitude
    """
    lon = np.sort(da.lon.values)
    minlon: float = lon[0].item()
    maxlon: float = lon[-1].item()
    dlon = np.abs(lon[1] - lon[0]).item()
    if np.all(np.diff(lon) < 2 * dlon):
        return (
            minlon,
            maxlon,
            da.lat.min().item(),
            da.lat.max().item(),
        )
    lon = np.roll(lon, - np.diff(lon).argmax() - 1)
    return (
        lon[0].item(),
        lon[-1].item(),
        da.lat.min().item(),
        da.lat.max().item(),
    )


def slice_1d(da: xr.DataArray | xr.Dataset, indexers: dict, dim: str = "points"):
    """
    Gets a *(N - n + 1)* dimensional slice from a *N* dimensional Xarray object using Xarray's advanced indexing, by passing *n* indexers in a dict.

    Parameters
    ----------
    da : xr.DataArray | xr.Dataset
        Xarray object
    indexers : dict
        Dictionnary whose keys must be dimensions of `da` and values are arrays of values along this dimension, and of the correct `dtype`. Each array must be of the same length. Indexers is to be interpreted as the coordinates of points onto which we wish to interpolate `da`. 
    dim : str, optional
        Name of the newly created dimension in the output, that will be of the same length as all of the (equally sized) arrays in `indexers`. By default "points".

    Returns
    -------
    da_slice : same as `da`
        Input DataArray interpolated on the points specified by `indexers`. It retains all the dimension that are in `da` but not as keys of `indexers`. It has lost all the dimensions named in `indexers` and gained a new dimension named `dim` and of the same length as all the arrays in `indexers`.
        
    References
    ----------
    https://docs.xarray.dev/en/latest/user-guide/indexing.html#more-advanced-indexing
    """
    return da.interp(
        {key: xr.DataArray(indexer, dims=dim) for key, indexer in indexers.items()},
        method="linear",
        kwargs=dict(fill_value=None),
    )


def first_elements(arr: np.ndarray, n_elements: int, sort: bool = False) -> np.ndarray:
    """
    Get the smallest `n_elements` of `arr`, along the last axis.

    Parameters
    ----------
    arr : np.ndarray
        Any array
    n_elements : int
        Number of elements to return along each axis
    sort : bool, optional
        Sort the output, only valid for 1D `arr`, by default False

    Returns
    -------
    np.ndarray

    Raises
    ------
    RuntimeWarning
        If `sort=True` and `arr.ndim > 1` because it's ambiguous.
    """
    ndim = arr.ndim
    if ndim > 1 and sort:
        print("sorting output not supported for arrays with ndim > 1")
        sort = False
        raise RuntimeWarning
    idxs = np.argpartition(arr.ravel(), n_elements)[:n_elements]
    if ndim > 1:
        return np.unravel_index(idxs, arr.shape)
    if sort:
        return idxs[np.argsort(arr[idxs])]
    return idxs


def last_elements(arr: np.ndarray, n_elements: int, sort: bool = False) -> np.ndarray:
    """
    Get the largest `n_elements` of `arr`, along the last axis.

    Parameters
    ----------
    arr : np.ndarray
        Any array
    n_elements : int
        Number of elements to return along each axis
    sort : bool, optional
        Sort the output, only valid for 1D `arr`, by default False

    Returns
    -------
    np.ndarray

    Raises
    ------
    RuntimeWarning
        If `sort=True` and `arr.ndim > 1` because it's ambiguous.
    """
    arr = np.nan_to_num(arr, posinf=0)
    ndim = arr.ndim
    if ndim > 1 and sort:
        print("sorting output not supported for arrays with ndim > 1")
        sort = False
        raise RuntimeWarning
    idxs = np.argpartition(arr.ravel(), -n_elements)[-n_elements:]
    if ndim > 1:
        return np.unravel_index(idxs, arr.shape)
    if sort:
        return idxs[np.argsort(arr[idxs])]
    return idxs


def iterate_over_year_maybe_member(
    df: pl.DataFrame | None = None,
    da: xr.DataArray | xr.Dataset | None = None,
    several_years: int = 1,
    several_members: int = 1,
):
    """
    Constructs iterators over time and member, for up to a polars DataFrame and a xarray DataArray that have the same indices.
    """
    if df is None and da is None:
        return 0
    if da is None and df is not None:
        years = df["time"].dt.year().unique(maintain_order=True).to_numpy()
        try:
            year_lists = np.array_split(years, len(years) // several_years)
        except ValueError:
            year_lists = [years]
        indexer_polars = (
            pl.col("time").dt.year().is_in(year_list) for year_list in year_lists
        )
        if "member" not in df.columns:
            return zip(indexer_polars)
        members = df["member"].unique(maintain_order=True).to_numpy()
        member_lists = np.array_split(members, len(members) // several_members)
        indexer_polars_2 = (
            pl.col("member").is_in(member_list) for member_list in member_lists
        )
        indexer_polars = product(indexer_polars, indexer_polars_2)
        return indexer_polars
    elif da is not None and df is None:
        years = np.unique(da["time"].dt.year.values)
        try:
            year_lists = np.array_split(years, len(years) // several_years)
        except ValueError:
            # ValueError when too few years. Then a one list should suffice
            year_lists = [years]
        indexer_xarray = (
            {"time": np.isin(da["time"].dt.year.values, year_list)}
            for year_list in year_lists
        )
        if "member" not in da.dims:
            return indexer_xarray
        members = np.unique(da["member"].values)
        member_lists = np.array_split(members, len(members) // several_members)
        indexer_xarray_2 = (
            {"member": np.isin(da["member"].values, member_list)}
            for member_list in member_lists
        )
        indexer_xarray = product(indexer_xarray, indexer_xarray_2)
        indexer_xarray = (indexer[0] | indexer[1] for indexer in indexer_xarray)
        return indexer_xarray
    years = df["time"].dt.year().unique(maintain_order=True).to_numpy()
    years_ = np.unique(da["time"].dt.year.values)
    years = np.intersect1d(years, years_)
    year_lists = np.array_split(years, len(years) // several_years)
    indexer_polars = (
        pl.col("time").dt.year().is_in(year_list) for year_list in year_lists
    )
    indexer_xarray = (
        {"time": np.isin(da["time"].dt.year.values, year_list)}
        for year_list in year_lists
    )
    if "member" not in df.columns:
        return zip(zip(indexer_polars), indexer_xarray)
    """
        weird inner zip: don't worry lol. I want to always be able call::
        
            for idx in indexer: df.filter(*idx)
            
        so I need to put it in zip by itself if it's not out of product, so it's always a tuple.
    """
    members = df["member"].unique(maintain_order=True).to_numpy()
    member_lists = np.array_split(members, len(members) // several_members)
    indexer_polars_2 = (
        pl.col("member").is_in(member_list) for member_list in member_lists
    )
    indexer_polars = product(indexer_polars, indexer_polars_2)
    indexer_xarray_2 = (
        {"member": np.isin(da["member"].values, member_list)}
        for member_list in member_lists
    )
    indexer_xarray = product(indexer_xarray, indexer_xarray_2)
    indexer_xarray = (indexer[0] | indexer[1] for indexer in indexer_xarray)
    return zip(indexer_polars, indexer_xarray)


def get_full_time(df):
    dt = df["time"].unique().diff().mode()[0]
    doys = df["time"].dt.ordinal_day().unique()
    time_unit = df["time"].dtype.time_unit
    t1 = datetime.datetime(df["time"].dt.year().min(), 1, 1, hour=df["time"].dt.hour().min())
    t2 = datetime.datetime(df["time"].dt.year().max() + 1, 1, 1, hour=df["time"].dt.hour().min())
    full_time = pl.datetime_range(t1, t2, interval=dt, eager=True, closed="left", time_unit=time_unit).rename("time").to_frame()
    return full_time.filter(pl.col("time").dt.ordinal_day().is_in(doys.implode()))


def _get_col_unique_vals(df, col):
    if col != ["time"]:
        return df[col].unique(col).sort(col)
    return get_full_time(df)
    

def squarify(df: pl.DataFrame, index_columns: Sequence[str | list[str]] | None = None) -> pl.DataFrame:
    if index_columns is None:
        index_columns = get_index_columns(df)
    newcols = []
    for col in index_columns:
        if not isinstance(col, list | tuple):
            newcols.append([col])
        else:
            newcols.append(col)
    index_columns = newcols
    indexer = _get_col_unique_vals(df, index_columns[0])
    for index_column in index_columns[1:]:
        indexer = indexer.join(_get_col_unique_vals(df, index_column), how="cross")
    index_columns_unwrapped = []
    for col in index_columns:
        index_columns_unwrapped.extend(col)
    return indexer.join(df.unique(index_columns_unwrapped), on=index_columns_unwrapped, how="left").sort(index_columns_unwrapped)


def gb_index(
    df: pl.DataFrame,
    group_by: list | tuple,
    name: str = "index",
    dtype: pl.DataType = pl.UInt32(),
):
    if not group_by:
        return df.with_row_index(name=name)
    index_ = {name: pl.int_ranges(pl.col(name), dtype=dtype)}
    count = df.group_by(group_by).len().rename({"len": name}).sort(group_by)
    count = {name: count.with_columns(**index_)[name].explode()}
    return df.sort(group_by).with_columns(**count)


def explode_rle(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        index=(pl.int_ranges(pl.col("start"), pl.col("start") + pl.col("len"))).cast(
            pl.List(pl.UInt32)
        )
    ).explode("index")


def do_rle(
    df: pl.DataFrame, group_by: Sequence[str] | Sequence[pl.Expr] | str | pl.Expr
) -> pl.DataFrame:
    if isinstance(group_by, pl.Expr | str):
        group_by = [group_by]
    conditional = (
        df.group_by(group_by, maintain_order=True)
        .agg(
            pl.col("condition").rle().alias("rle"),
        )
        .explode("rle")
        .unnest("rle")
        .group_by(group_by, maintain_order=True)
        .agg(
            start=pl.lit(pl.Series([0], dtype=pl.UInt32())).append(
                pl.col("len").cum_sum().slice(0, pl.col("len").len() - 1)
            ),
            len=pl.col("len"),
            value=pl.col("value"),
        )
        .explode(["len", "start", "value"])
    )
    return conditional


def do_rle_fill_hole(
    df: pl.DataFrame,
    condition_expr: pl.Expr,
    group_by: Sequence[str] | Sequence[pl.Expr] | str | pl.Expr | None = None,
    hole_size: int | datetime.timedelta = 4,
    unwrap: bool = False,
) -> pl.DataFrame:
    """
    Wraps around polars' `pl.Expr.rle()` to find runs of identical values, potentially interrupted by a different value, as long as this interruption is shorter than `hole_size`. 
    
    It can do it for the whose DataFrame or in groups specified by `group_by`.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame
    condition_expr : pl.Expr
        Expression that evaluates to True or False from one or several columns of `df`
    group_by : Sequence[str] | Sequence[pl.Expr] | str | pl.Expr, optional
        Columns to group by, by default None
    hole_size : int | datetime.timedelta, optional
        Maximum authorized size of holes than can be in a run without interrupting it, by default 4
    unwrap : bool, optional
        If False, returns the whole data as a modified run length encoded DataFrame. If True, returns the True runs exploded. By default False

    Returns
    -------
    pl.DataFrame
        Modified-run-length-encoded input, or exploded True runs. 

    Raises
    ------
    ValueError
        If `hole_size` is specified as a `datetime.timedelta` but there is no `"time"`, or `"time"` is in `group_by`.
    """
    if isinstance(group_by, str | pl.Expr):
        group_by: list = [group_by]
    to_drop: list[str] = []
    if not group_by:
        group_by: list = []
        group_by.extend(get_index_columns(df, ["member", "cluster"]))

    if len(group_by) == 0:
        df = df.with_columns(dummy=1)
        group_by.append("dummy")
        to_drop.append("dummy")
    df = df.with_columns(
        index=pl.int_range(0, pl.col(group_by[0]).len()).cast(pl.UInt32).over(group_by)
    )
    df1: pl.DataFrame = df.with_columns(condition=condition_expr.not_().over(group_by))
    df = df.with_columns(condition=condition_expr.over(group_by))
    
    if "time" in df.columns or "time" in group_by:
        times = df["time"].unique().bottom_k(2).sort()
        dt = times[1] - times[0]
        no_time_jump_expr = (pl.col("time").diff() <= dt).fill_null(True)
        df = df.with_columns(condition=pl.col("condition") & no_time_jump_expr.over(group_by))
        df1 = df1.with_columns(condition=pl.col("condition") & no_time_jump_expr.over(group_by))
        
    if isinstance(hole_size, datetime.timedelta):
        if "time" not in df.columns or (group_by is not None and "time" in group_by):
            raise ValueError
        hole_size = int(hole_size / dt)

    holes_to_fill = do_rle(df1, group_by=group_by)
    holes_to_fill = holes_to_fill.filter(
        pl.col("len") <= hole_size, pl.col("value"), pl.col("start") > 0
    )
    holes_to_fill = (
        explode_rle(holes_to_fill)
        .with_columns(condition=pl.lit(True))
        .drop("len", "start", "value")
    )
    df = df.join(holes_to_fill, on=[*group_by, "index"], how="left")
    df = df.with_columns(
        condition=pl.when(pl.col("condition_right").is_not_null())
        .then(pl.col("condition_right"))
        .otherwise(pl.col("condition"))
    ).drop("condition_right", "index")
    df = do_rle(df, group_by=group_by)

    if not unwrap:
        return df.drop(*to_drop)

    df = df.filter("value")
    to_drop.extend(["len", "start", "value"])
    df = explode_rle(df)
    return df.drop(to_drop)


# Obsolete
def get_runs(mask, cyclic: bool = True): 
    """
    Obsolete basic implementaion of the Run Length Encoding algorithm using `itertools.groupby`. 
    
    With the `cyclic` argument on, runs are allowed to wrap around the end of the list to its start. For instance, list `[True, True, False, ..., False, True, True]` will have a `True` run going from indices `-2` to `1` included if `cyclic=True`.
    """
    start = 0
    runs = []
    if cyclic:
        for key, run in groupby(np.tile(mask, 2)):
            if start >= len(mask):
                break
            length = sum(1 for _ in run)
            runs.append((key, start, start + length - 1))
            start += length
        return runs
    for key, run in groupby(mask):
        length = sum(1 for _ in run)
        runs.append((key, start, start + length - 1))
        start += length
    return runs


# Obsolete
def get_runs_fill_holes(mask, cyclic: bool = True, hole_size: int = 8):
    """
    Obsolete algorithm to get potentially interrupted runs of `True` values. The runs can be uninterrupted like the basic algorithm, or interrupted by `False` values if the run of `False` values within the run of `True` values is shorter than `hole_size`.
    
    The algorithm first performs RLE using `get_runs`, then fills the short `False` runs with `True` and applies `get_runs` a second time on the modified input.
    """
    runs = get_runs(mask, cyclic=cyclic)
    for run in runs:
        key, start, end = run
        leng = end - start + 1
        if key or leng > hole_size:  # I want negative short spans
            continue
        if start == 0 and (not mask[-1] or not cyclic):
            continue
        if end == len(mask) - 1 and (not mask[0] or not cyclic):
            continue
        end_ = min(len(mask), end + 1)
        mask[start:end_] = ~mask[start:end_]
    runs = get_runs(mask, cyclic=cyclic)
    indices = []
    for run in runs:
        key, start, end = run
        leng = end - start + 1
        if leng > 10 and key:
            indices.append(np.arange(start, end + 1) % len(mask))
    if len(indices) == 0:
        _, start, end = max(runs, key=lambda x: (x[2] - x[1]) * int(x[0]))
        indices.append(np.arange(start, end + 1) % len(mask))
    return indices


def compute(obj, progress_flag: bool = False, **kwargs):
    """
    Computes a Dask object. If a dask client named `client` exists in the globals, uses it.

    Parameters
    ----------
    obj : Any
        Dask object to force compute
    progress_flag : bool, optional
        Whether to show a progress bar, by default False
    kwargs
        Keyword arguments passed to `obj.compute()` if no client exists

    Returns
    -------
    obj : Any
        Computed object. 
    """
    kwargs = COMPUTE_KWARGS | kwargs
    try:
        client  # in globals # type: ignore # noqa: F821
    except NameError:
        try:
            if progress_flag:
                with ProgressBar():
                    return obj.compute(**kwargs)
            else:
                return obj.compute(**kwargs)
        except AttributeError:
            return obj
    try:
        if progress_flag:
            obj = client.gather(client.persist(obj))  # type: ignore # noqa: F821
            progress(obj, notebook=False)
            return obj
        else:
            return client.compute(obj)  # type: ignore # noqa: F821
    except AttributeError:
        return obj

def map_maybe_parallel(
    iterator: Iterable,
    func: Callable,
    len_: int,
    processes: int = N_WORKERS,
    chunksize: int | None = None,
    progress: bool = True,
    pool_kwargs: dict | None = None,
    ctx=None,
) -> list:
    """
    Maps a function on the components of an Iterable. Can be parallel if processes is greater than one. In this case the other arguments are used to create a `multiprocessing.Pool`. In most cases, I recommend using `ctx = get_context("spawn")` instead of the default (on linux) `fork`.

    Parameters
    ----------
    iterator : Iterable
        Data
    func : Callable
        Function to apply to each element of `iterator`
    len_ : int
        len of the `iterator`, so we can display a progress bar.
    processes : int, optional
        Number of parallel processes, will not create a `Pool` if 1, by default N_WORKERS
    chunksize : int, optional
        How many elements to send to a worker at once, by default 100
    progress : bool, optional
        Show a progress bar using `tqdm`, by default True
    pool_kwargs : dict | None, optional
        Keyword arguments passed to `multiprocessing.Pool`, by default None
    ctx : optional
        Multiporcessing context, created using `multiprocessing.get_context()`, by default None, will be `spawn` on windowd and mac, and `fork` on linux at time of writing, but it should change in python 3.15.

    Returns
    -------
    list
        result of the map coerced into a list.
    """
    processes = min(processes, len_)
    if processes == 1 and progress:
        return list(tqdm(map(func, iterator), total=len_))
    if processes == 1:
        return list(map(func, iterator))
    if pool_kwargs is None:
        pool_kwargs = {}
    if chunksize is None:
        chunksize = min(int(len_ // processes), 200)
    pool_func = Pool if ctx is None else ctx.Pool
    if not progress:
        with pool_func(processes=processes, **pool_kwargs) as pool:
            to_ret = pool.imap(func, iterator, chunksize=chunksize)
            return list(to_ret)
    with pool_func(processes=processes, **pool_kwargs) as pool:
        to_ret = tqdm(
            pool.imap(func, iterator, chunksize=chunksize),
            total=len_,
        )
        return list(to_ret)


class TimerError(Exception): 
    """A custom exception used to report errors in use of Timer class"""


@dataclass
class Timer:
    """
    This is stolen from a gist somewhere I don't remember. Nice context manager timer.
    
    Raises
    ------
    TimerError
    
    Examples
    --------
    >>> with Timer():
    ...    do_something_long()
    "elapsed time: 5.3s"
    ```
    """
    timers: ClassVar[dict[str, float]] = {}
    name: Optional[str] = None
    text: str = "Elapsed time: {:0.4f} seconds"
    logger: Optional[Callable[[str], None]] = print
    _start_time: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Add timer to dict of timers after initialization"""
        if self.name is not None:
            self.timers.setdefault(self.name, 0)

    def start(self) -> None:
        """Start a new timer"""
        if self._start_time is not None:
            raise TimerError("Timer is running. Use .stop() to stop it")

        self._start_time = time.perf_counter()

    def stop(self) -> float:
        """Stop the timer, and report the elapsed time"""
        if self._start_time is None:
            raise TimerError("Timer is not running. Use .start() to start it")

        # Calculate elapsed time
        elapsed_time = time.perf_counter() - self._start_time
        self._start_time = None

        # Report elapsed time
        if self.logger:
            self.logger(self.text.format(elapsed_time))
        if self.name:
            self.timers[self.name] += elapsed_time

        return elapsed_time

    def __enter__(self):
        """Start a new timer as a context manager"""
        self.start()
        return self

    def __exit__(self, *exc_info):
        """Stop the context manager timer"""
        self.stop()
