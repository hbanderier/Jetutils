from calendar import monthrange
from pathlib import Path

from cdsapi import Client

DATADIR = "/scratch2/hbanderier"

first_date = (5, 1)
last_date = (8, 31)
dataset = "s2s-reforecasts"
basepath = Path(DATADIR, "s2s", "wind", "daily")
basepath.mkdir(parents=True, exist_ok=True)
client = Client()

request_base = {
    "origin": "ecmwf",
    "year": "2026",
    "month": "05",
    "day": "01",
    "time": "00:00",
    "hyear": [
        "2006",
        "2007",
        "2008",
        "2009",
        "2010",
        "2011",
        "2012",
        "2013",
        "2014",
        "2015",
        "2016",
        "2017",
        "2018",
        "2019",
        "2020",
        "2021",
        "2022",
        "2023",
        "2024",
        "2025"
    ],
    "hmonth": ["05"],
    "hday": ["01"],
    "level_type": "pressure",
    "variable": [
        "temperature",
        "u_component_of_wind",
        "v_component_of_wind"
    ],
    "forecast_type": "perturbed_forecast",
    "leadtime_hour": [
        "0",
        "24",
        "48",
        "72",
        "96",
        "120",
        "144",
        "168",
        "192",
        "216",
        "240",
        "264",
        "288",
        "312",
        "336",
        "360",
        "384",
        "408",
        "432",
        "456",
        "480",
        "504",
        "528",
        "552",
        "576",
        "600",
        "624",
        "648",
        "672",
        "696",
        "720",
        "744",
        "768",
        "792",
        "816",
        "840",
        "864",
        "888",
        "912",
        "936",
        "960",
        "984",
        "1008",
        "1032",
        "1056",
        "1080",
        "1104"
    ],
    "level_value": [
        "200_hpa",
        "300_hpa"
    ],
    "data_format": "grib",
    "area": [80, -80, 15, 40]
}
def request(month, day):
    this_request = request_base.copy()
    this_request["month"] = month
    this_request["day"] = day
    this_request["hmonth"] = [month]
    this_request["hday"] = [day]
    return this_request

for month in [5, 6, 7, 8]:
    last_day = monthrange(2025, month)[1]
    for day in range(1, last_day + 1, 2):
        ofile = basepath.joinpath(f"{str(month).zfill(2)}-{str(day).zfill(2)}.grib")
        if ofile.is_file():
            continue
        client.retrieve(dataset, request(month, day)).download(ofile)