"""Clean the satellite data, add weather observations, scale and split.

Expected input in <raw>:
    <yyyymm>_uv.csv                       satellite data, every 10 minutes
    weather/<station>/<variable>_*.csv    hourly observations from the KMA portal
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from common import read_kma_export

KEYS = ["date", "time", "station"]
WEATHER = ["precipitation", "precipitation_type", "temperature", "humidity",
           "wind_direction", "wind_speed"]
VALIDATION = [202106, 202107]
TEST = [202206]


def fill_gaps(table, columns):
    """Cubic spline over time, separately for every station."""
    table = table.sort_values(["station", "date", "time"]).reset_index(drop=True)
    filled = table.groupby("station")[columns].transform(
        lambda series: series.interpolate(method="cubic").ffill())
    table[columns] = table[columns].fillna(filled)
    return table


def load_satellite(folder):
    months = []
    for path in sorted(folder.glob("*_uv.csv")):
        month = pd.read_csv(path)
        month.columns = [name.split(".")[-1] for name in month.columns]  # 202105_uv.stn -> stn
        months.append(month)
    table = pd.concat(months, ignore_index=True).replace(-999, np.nan)
    table = table.rename(columns={"yyyymmdd": "date", "hhnn": "time", "stn": "station"})
    # Longitude, latitude and height never change within a station.
    table = table.loc[:, ~table.columns.str.startswith("Unnamed")].drop(columns=["lon", "lat", "height"])
    return fill_gaps(table, [c for c in table.columns if c not in KEYS])


def load_weather(folder):
    stations = []
    for station in sorted(folder.iterdir()):
        variables = []
        for name in WEATHER:
            files = sorted(station.glob(f"{name}_[0-9]*.csv"))
            variable = pd.concat([read_kma_export(path) for path in files])
            variables.append(variable.set_index(["date", "hour"])["value"].rename(name))
        stations.append(pd.concat(variables, axis=1).assign(station=int(station.name)))
    return pd.concat(stations).reset_index().rename(columns={"hour": "time"})


def merge_weather(satellite, weather):
    """Hourly observations are interpolated to the 10-minute satellite steps."""
    merged = satellite.merge(weather, how="left", on=KEYS)
    return fill_gaps(merged, WEATHER)


def scale(table):
    """Min-max scaling of everything except the keys and the land type."""
    columns = [c for c in table.columns if c not in [*KEYS, "landtype"]]
    uv_range = {"min": float(table["uv"].min()), "max": float(table["uv"].max())}
    scaled = table.astype({c: float for c in columns})
    scaled[columns] = MinMaxScaler().fit_transform(scaled[columns])
    return scaled, uv_range


def split(table):
    table = table.sort_values(KEYS).reset_index(drop=True)
    month = table["date"] // 100
    validation, test = month.isin(VALIDATION), month.isin(TEST)
    return {"train": table[~validation & ~test], "validation": table[validation], "test": table[test]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data/uv_index/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/uv_index"))
    args = parser.parse_args()

    table = merge_weather(load_satellite(args.raw), load_weather(args.raw / "weather"))
    table, uv_range = scale(table)
    for name, part in split(table).items():
        part.to_csv(args.out / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows")
    (args.out / "uv_range.json").write_text(json.dumps(uv_range))


if __name__ == "__main__":
    main()
