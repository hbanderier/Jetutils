from pathlib import Path

import numpy as np
import xarray as xr
from skyborn.windspharm import VectorWind
from tqdm import trange

from jetutils.data import standardize
from jetutils.definitions import DATADIR

RUNS = ["ctrl", "dobl"]
MY_PATH = Path(f"{DATADIR}/to_ubelix")

# client = Client(n_workers=10, threads_per_worker=2, memory_limit='8GB')

for run in RUNS:
    HENRIK_PATH = Path(DATADIR).joinpath(f"../auestad/cesm/compressed/f.e20.F2000Nuopc.f09_f09_mg17.{run}/atm/hist")
    opath = MY_PATH.joinpath(f"{run}/streamf/6H")
    opath.mkdir(parents=True, exist_ok=True)

    for year in trange(1, 53):
        yearstr = str(year).zfill(4)
        ofile = opath.joinpath(f"{1968 + year}.nc")
        if ofile.is_file():
            continue
        ds = xr.open_mfdataset(HENRIK_PATH.joinpath(f"f.e20.F2000Nuopc.f09_f09_mg17.{run}.cam.h1.{yearstr}*.nc").as_posix(), combine="nested", concat_dim="time")
        ds = standardize(ds)
        ds["lev"] = ds["lev"] / 100
        to_concat = []
        for month in range(1, 13):
            
            ds_ = ds.sel(time=ds.time.dt.month == month)[["u", "v"]].load()
            da_stream = ds_["v"].rename("stream").copy(data=VectorWind(ds_["u"], ds_["v"]).streamfunction().astype(np.float32)).sel(lat=slice(0, 50), lev=500)
            to_concat.append(da_stream)
        xr.concat(to_concat, dim="time").to_netcdf(ofile)