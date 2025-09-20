import polars as pl
import requests
from pathlib import Path
from src.paths import RAW_DATA_DIR
from datetime import datetime, timedelta
import numpy as np


def download_one_file_of_raw_data(
    year: int, month: int, base_dir: Path = RAW_DATA_DIR
) -> Path:
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{year}-{month:02d}.parquet"
    path = base_dir / f"rides_{year}-{month:02d}.parquet"

    path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, timeout=30)
    try:
        response.raise_for_status()  # cleaner than manual status_code check
    except requests.HTTPError as e:
        raise requests.HTTPError(f"Failed to download {url}") from e

    path.write_bytes(response.content)
    return path.resolve()


def validate_raw_data(data: pl.DataFrame, year: int, month: int) -> pl.DataFrame:
    # compute start of this month
    this_month_start = datetime(year, month, 1)

    # compute start of next month
    if month < 12:
        next_month_start = datetime(year, month + 1, 1)
    else:
        next_month_start = datetime(year + 1, 1, 1)

    # filter data between start of this month and start of next month
    data = data.filter(
        (pl.col("pickup_datetime") >= this_month_start)
        & (pl.col("pickup_datetime") < next_month_start)
    )

    return data


def load_raw_data(year: int, months: list[int] | None = None) -> pl.DataFrame:
    if months is None:
        months = list(range(1, 13))
    elif isinstance(months, int):
        months = [months]

    dfs = []

    for month in months:
        local_file = RAW_DATA_DIR / f"rides_{year}-{month:02d}.parquet"

        if not local_file.exists():
            try:
                print(f"Downloading file {local_file}")
                download_one_file_of_raw_data(year, month)
            except Exception:
                print(f"File not available: {local_file}")
                continue  # skip to next month

        df = pl.read_parquet(local_file)

        # select and rename columns
        df = df.select(["tpep_dropoff_datetime", "PULocationID"]).rename(
            {
                "tpep_dropoff_datetime": "pickup_datetime",
                "PULocationID": "pickup_location_id",
            }
        )
        df = validate_raw_data(df, year, month)

        dfs.append(df)

    if dfs:
        data = pl.concat(dfs)
        # ensure final column order
        data = data.select(["pickup_datetime", "pickup_location_id"])
    else:
        data = pl.DataFrame(schema=["pickup_datetime", "pickup_location_id"])

    return data



def add_missing_slots(agg_rides: pl.DataFrame) -> pl.DataFrame:
    # get unique locations
    location_ids = agg_rides.select(pl.col("pickup_location_id").unique()).to_series().to_list()

    # determine time range
    start = agg_rides.select(pl.col("pickup_hour").min()).item()
    end = agg_rides.select(pl.col("pickup_hour").max()).item()

    # generate hourly range
    hours = []
    current = start
    while current <= end:
        hours.append(current)
        current += timedelta(hours=1)

    # make sure datetime precision matches agg_rides
    hours_df = pl.DataFrame({
        "pickup_hour": pl.Series("pickup_hour", hours, dtype=agg_rides["pickup_hour"].dtype)
    })
    locations_df = pl.DataFrame({"pickup_location_id": location_ids})

    # Cartesian product
    full_grid = locations_df.join(hours_df, how="cross")

    # left join with actual rides
    output = full_grid.join(
        agg_rides,
        on=["pickup_hour", "pickup_location_id"],
        how="left"
    ).fill_null(0)

    return output

def transform_raw_data_into_ts_data(data: pl.DataFrame) -> pl.DataFrame:
    # truncate pickup_datetime to hourly
    data = data.with_columns(
        pl.col("pickup_datetime").dt.truncate("1h").alias("pickup_hour")
    )

    # aggregate rides per hour per location
    agg = data.group_by(["pickup_hour", "pickup_location_id"]).agg(
        pl.count().alias("rides")
    )
    print(data.shape)
    print(agg.shape)

    # fill missing hourly slots for all locations
    return add_missing_slots(agg)


def get_cutoff_indices(data: pl.DataFrame, n_features: int, step_size: int) -> list:
    stop_position = len(data) - 1

    # generate start indices
    start_indices = range(0, stop_position - n_features, step_size)

    # compute tuples in a list comprehension
    indices = [
        (start, start + n_features, start + n_features + 1)
        for start in start_indices
        if start + n_features + 1 <= stop_position
    ]

    return indices



def transform_ts_data_into_features_and_target(
        ts_data: pl.DataFrame,
        input_seq_len: int,
        step_size: int
) -> tuple[pl.DataFrame, pl.Series]:
    assert set(ts_data.columns) == {'pickup_hour', 'rides', 'pickup_location_id'}

    location_ids = ts_data['pickup_location_id'].unique()
    features = []
    targets = []

    for location_id in location_ids:
        ts_data_one_location = ts_data.filter(
            pl.col('pickup_location_id') == location_id
        )[["pickup_hour", "rides"]]

        indices = get_cutoff_indices(
            ts_data_one_location,
            input_seq_len,
            step_size
        )

        rides_array = ts_data_one_location['rides'].to_numpy()
        pickup_hours_array = ts_data_one_location['pickup_hour'].to_numpy()

        n_examples = len(indices)
        x = np.empty((n_examples, input_seq_len), dtype=np.float32)
        y = np.empty((n_examples,), dtype=np.float32)
        pickup_hours = np.empty((n_examples,), dtype="datetime64[us]")  # <-- ensure datetime

        for i, idx in enumerate(indices):
            x[i, :] = rides_array[idx[0]:idx[1]]
            y[i] = rides_array[idx[1]]
            pickup_hours[i] = pickup_hours_array[idx[1]]  # stored as np.datetime64

        features_one_location = pl.DataFrame(
            x,
            schema=[f"rides_previous_{i+1}_hour" for i in reversed(range(input_seq_len))]
        ).with_columns([
            pl.Series("pickup_hour", pickup_hours).cast(pl.Datetime("us")),
            pl.Series("pickup_location_id", [location_id] * n_examples)
        ])

        targets_one_location = pl.Series("target_rides_next_hour", y, dtype=pl.Float32)

        features.append(features_one_location)
        targets.append(targets_one_location)

    features = pl.concat(features)
    targets = pl.concat(targets)

    return features, targets
