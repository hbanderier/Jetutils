from pathlib import Path

import numpy as np
import xarray as xr
from skyborn.windspharm import VectorWind
from tqdm import trange

from jetutils.data import standardize
from jetutils.definitions import DATADIR, RADIUS, degcos

RUNS = ["ctrl", "dobl"]
MY_PATH = Path(f"{DATADIR}/to_ubelix")

# client = Client(n_workers=10, threads_per_worker=2, memory_limit='8GB')

for run in RUNS:
    HENRIK_PATH = Path(DATADIR).joinpath(
        f"../auestad/cesm/compressed/f.e20.F2000Nuopc.f09_f09_mg17.{run}/atm/hist"
    )
    opath = MY_PATH.joinpath(f"{run}/streamf/6H")
    opath.mkdir(parents=True, exist_ok=True)

    for year in trange(1, 53):
        yearstr = str(year).zfill(4)
        ofile = opath.joinpath(f"{1968 + year}.nc")
        if ofile.is_file():
            continue
        ds = xr.open_mfdataset(
            HENRIK_PATH.joinpath(
                f"f.e20.F2000Nuopc.f09_f09_mg17.{run}.cam.h1.{yearstr}*.nc"
            ).as_posix(),
            combine="nested",
            concat_dim="time",
        )
        ds = standardize(ds)

        factor = 2 * np.pi * RADIUS * degcos(ds.lat) / 9.81

        # ds["lev"] = ds["lev"] / 100
        year_filter = ds.time.dt.year == year + 1968
        to_concat = []
        for month in range(1, 13):
            month_filter = ds.time.dt.month == month
            ds_ = (
                ds.sel(time=year_filter & month_filter)[["u", "v"]]
                .load()
                .sortby("time")
            )
            ds_ = ds_.transpose("lat", "lon", ...).isel(lat=slice(None, None, -1))
            da_stream = (
                VectorWind(ds_["u"], ds_["v"])
                .divergentcomponent()[1]
                .astype(np.float32)
            )
            da_stream = (
                ds_["v"]
                .rename("stream")
                .copy(data=da_stream)
                .isel(lat=slice(None, None, -1))
            )
            to_concat_2 = []
            for l in da_stream.lev.values[1:]:
                mh = (
                    da_stream
                    .sel(lev=slice(0, l), lat=slice(-20, 60))
                    .integrate("lev")
                    .assign_coords(lev=l)
                ) * factor
                to_concat_2.append(mh)
            da_stream = xr.concat(to_concat_2, dim="lev").transpose("time", "lev", "lat", "lon")
            da_stream["lev"] = da_stream["lev"] / 100
            to_concat.append(da_stream)
        xr.concat(to_concat, dim="time").sortby("time").to_netcdf(ofile)