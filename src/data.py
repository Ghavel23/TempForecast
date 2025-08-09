from pathlib import Path
import pandas as pd

def load_local_csv(csv_path="data/temperature_daily.csv"):
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date").dropna()
    df = df.set_index("date")
    df = df.asfreq("D")
    return df

def load_meteostat(city="Berlin", start="2015-01-01"):
    # Free source, no key required
    from meteostat import Daily, Point
    import pandas as pd
    cities = {
        "TelAviv": (32.0853, 34.7818),
        "Jerusalem": (31.7683, 35.2137),
        "Haifa": (32.7940, 34.9896),
    }
    lat, lon = cities.get(city, cities["TelAviv"])
    location = Point(lat, lon)
    df = Daily(location, pd.Timestamp(start), pd.Timestamp.today()).fetch()
    # Use average daily temperature column (tavg in °C)
    df = df[["tavg"]].rename(columns={"tavg": "temp"}).dropna()
    df.index.name = "date"
    df = df.asfreq("D")
    return df

def get_data(prefer_local=True, city="Berlin", start="2015-01-01"):
    local = Path("data/temperature_daily.csv")
    if prefer_local and local.exists():
        return load_local_csv(local)
    df = load_meteostat(city=city, start=start)
    Path("data").mkdir(exist_ok=True)
    df.reset_index().to_csv(local, index=False)
    return df
