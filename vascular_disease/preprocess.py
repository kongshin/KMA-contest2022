"""Join hospital counts with dust, weather observations and forecasts.

Expected input in <raw>, with the area and variable names of the KMA portal:
    hospital.csv                                  date, area, sex, frequency (2012-2015)
    target.csv                                    date, area, sex (2016)
    dust/<year>/<area>/*.csv                      hourly PM10
    observations/<year>/<area>/*.csv              daily weather by station
    forecasts/<year>/<area>/*<variable>*/*.csv    forecasts, every 3 hours
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from common import read_kma_export

NAMES = json.loads(Path(__file__).with_name("raw_columns.json").read_text(encoding="utf-8"))
YEARS = range(2012, 2017)
HOURS = [800, 1100, 1400, 1700]  # when people are outside
NO_WEATHER = ["Daejeon", "Sejong"]  # no complete training rows
HELD_OUT = [201203, 201306, 201409, 201512]  # one month per season

# Ground temperature follows the mean temperature (r > 0.9). Precipitation and
# snow had the highest p-values. The daily range replaces minimum and maximum.
DROPPED = ["ground_temp", "temp_min", "temp_max", "precipitation", "snow"]
FEATURES = ["pm10", "temp_mean", "wind_speed", "dew_point", "relative_humidity",
            "vapour_pressure", "sky_state", "humidity", "temp_range"]


def to_date(text):
    return text.str[:10].str.replace("-", "").astype(int)


def remove_outliers(table):
    """Blank values more than 1.5 interquartile ranges outside the middle half."""
    low, high = table.quantile(0.25), table.quantile(0.75)
    margin = 1.5 * (high - low)
    return table.where((table >= low - margin) & (table <= high + margin))


def daily_observations(paths):
    """Average all stations of one area and year."""
    stations = []
    for path in paths:
        table = pd.read_csv(path, encoding="cp949").rename(columns=NAMES["observations"])
        table = table[list(NAMES["observations"].values())]
        table["date"] = to_date(table["date"])
        stations.append(remove_outliers(table.set_index("date")))
    return pd.concat(stations).interpolate().groupby("date").mean()


def daily_dust(paths):
    hourly = pd.concat([pd.read_csv(path, encoding="cp949") for path in paths]).rename(columns=NAMES["dust"])
    daily = hourly.groupby(to_date(hourly["time"]))[["pm10"]].mean().rename_axis("date")
    return daily.iloc[:-1]  # each file ends with the first hour of the next year


def daily_forecast(paths):
    """Average the locations of one area, then the daytime hours of each day."""
    locations = [read_kma_export(path) for path in paths]
    hourly = locations[0][["date", "hour"]].copy()
    hourly["value"] = pd.concat([table["value"] for table in locations], axis=1).mean(axis=1)
    return hourly[hourly["hour"].isin(HOURS)].groupby("date")["value"].mean()


def load_weather(raw):
    parts = []
    for year in YEARS:
        for korean, area in NAMES["areas"].items():
            columns = []
            for source, function in [("dust", daily_dust), ("observations", daily_observations)]:
                paths = sorted((raw / source / str(year) / korean).glob("*.csv"))
                if paths:
                    columns.append(function(paths))
            for name, english in NAMES["forecasts"].items():
                paths = sorted((raw / "forecasts" / str(year) / korean).glob(f"*{name}*/*.csv"))
                if paths:
                    columns.append(daily_forecast(paths).rename(english))
            if columns:
                parts.append(pd.concat(columns, axis=1).assign(area=area).reset_index())
    return pd.concat(parts, ignore_index=True)


def fill_sky_state(target, history):
    """Replace missing 2016 sky states by the 2012-2015 mean of the same day."""
    keys = ["area", "sex", "day"]
    mean = history.assign(day=history["date"] % 10000).groupby(keys)["sky_state"].mean()
    days = pd.MultiIndex.from_frame(target.assign(day=target["date"] % 10000)[keys])
    return target.assign(sky_state=target["sky_state"].fillna(
        pd.Series(mean.reindex(days).to_numpy(), index=target.index)))


def build_features(history, target):
    """Clean both periods, derive the daily range and scale the features."""
    target = target[~target["area"].isin(NO_WEATHER)].sort_values(["area", "date", "sex"])
    target = fill_sky_state(target, history)
    numeric = target.columns.difference(["date", "area", "sex", "frequency"])
    target[numeric] = target[numeric].interpolate()

    table = pd.concat([history.dropna(), target], ignore_index=True)
    table["temp_range"] = table["temp_max"] - table["temp_min"]
    table = table.drop(columns=DROPPED)
    table[FEATURES] = MinMaxScaler().fit_transform(table[FEATURES])
    return table.sort_values(["date", "sex", "area"]).reset_index(drop=True)


def split(table):
    month = table["date"] // 100
    test, held_out = month >= 201601, month.isin(HELD_OUT)
    return {"train": table[~test & ~held_out], "validation": table[held_out],
            "test": table[test].drop(columns="frequency")}


def seasonal_mean(hospital):
    """2016 counts for the areas without weather: the mean of the same day in 2012-2015."""
    known = hospital[hospital["area"].isin(NO_WEATHER)]
    mean = known.groupby([known["date"] % 10000, "area", "sex"])["frequency"].mean().round().reset_index()
    return mean.assign(date=20160000 + mean["date"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data/vascular_disease/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/vascular_disease"))
    args = parser.parse_args()

    hospital, target = pd.read_csv(args.raw / "hospital.csv"), pd.read_csv(args.raw / "target.csv")
    for table in (hospital, target):
        table["area"] = table["area"].replace(NAMES["areas"])
    seasonal_mean(hospital).to_csv(args.out / "seasonal_mean.csv", index=False)

    weather = load_weather(args.raw)
    table = build_features(hospital.merge(weather, how="left", on=["date", "area"]),
                           target.merge(weather, how="left", on=["date", "area"]))
    for name, part in split(table).items():
        part.to_csv(args.out / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows")


if __name__ == "__main__":
    main()
