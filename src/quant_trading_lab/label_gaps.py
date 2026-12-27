import numpy as np
import pandas as pd


def label_gaps(ts_utc: pd.Series) -> pd.Series:
    """Label the gap before each H1 bar: ok | weekend | duplicate | suspicious.

    ts_utc: sorted, timezone-aware UTC bar-open times. First row is None.
    """
    curr = ts_utc.dt.tz_convert("America/New_York")
    prev = curr.shift(1)
    delta = ts_utc.diff()  # real elapsed time

    is_duplicate = delta == pd.Timedelta(0)
    is_ok = delta == pd.Timedelta(hours=1)
    is_weekend = (
        (prev.dt.day_of_week == 4) & (prev.dt.hour == 16)      # Friday 16:00 NY
        & (curr.dt.day_of_week == 6) & (curr.dt.hour == 17)    # Sunday 17:00 NY
        & (delta < pd.Timedelta(hours=73))                   # same weekend
    )

    labels = np.select(
        [is_duplicate, is_ok, is_weekend],
        ["duplicate", "ok", "weekend"],
        default="suspicious",
    )
    out = pd.Series(labels, index=ts_utc.index, dtype=object)
    out.iloc[0] = None
    return out