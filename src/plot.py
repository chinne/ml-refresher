from datetime import timedelta
import polars as pl
import plotly.express as px

def plot_one_sample(
    features: pl.DataFrame,
    targets: pl.DataFrame,
    example_id: int,
    predictions: pl.DataFrame | None = None
):
    # get the row as Series
    features_ = features[example_id, :]
    target_ = targets[example_id, :]

    if features_.is_empty() or target_.is_empty():
        raise ValueError(f"No data found for example_id={example_id}")

    ts_columns = [c for c in features.columns if c.startswith("rides_previous_")]

    # collect past values
    ts_values = [features_.select(c).item() for c in ts_columns]
    ts_values.append(target_.select("target_rides_next_hour").item())

    # build datetime range manually (hourly)
    pickup_hour = features_.select("pickup_hour").item()
    start = pickup_hour - timedelta(hours=len(ts_columns))
    end = pickup_hour

    ts_dates = []
    current = start
    while current <= end:
        ts_dates.append(current)
        current += timedelta(hours=1)

    ts_df = pl.DataFrame({
        "timestamp": ts_dates,
        "rides": ts_values
    })

    # use location_id from features
    location_id = features_.select("pickup_location_id").item()
    title = f"pickup_hour={pickup_hour}, location_id={location_id}"

    fig = px.line(
        ts_df,
        x="timestamp",
        y="rides",
        markers=True,
        title=title,
        template="plotly_dark"
    )

    fig.add_scatter(
        x=[ts_dates[-1]],
        y=[target_.select("target_rides_next_hour").item()],
        mode='markers',
        marker=dict(size=10, color='green'),
        name='actual_value'
    )

    return fig