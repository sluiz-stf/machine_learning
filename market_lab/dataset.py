import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def simulate(interval="business", seed=42, size=1000):
    """Two fictional instruments with different calendars and volatility."""
    if interval not in ("business", "continuous"):
        raise ValueError("Unknown calendar")
    daily = interval == "business"
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=size, freq="B" if daily else "h")
    scale = 0.012 if daily else 0.022
    volatility = scale * (1 + 0.3 * np.sin(np.arange(size) / 39))
    change = rng.normal(size=size) * volatility
    close = 100 * np.exp(change.cumsum())
    opening = np.r_[100, close[:-1]]
    if daily:
        opening *= np.exp(rng.normal(0, 0.003, size))
    high = np.maximum(opening, close) * np.exp(
        abs(rng.normal(size=size)) * volatility / 2
    )
    low = np.minimum(opening, close) * np.exp(
        -abs(rng.normal(size=size)) * volatility / 2
    )
    return pd.DataFrame(
        dict(
            open=opening,
            high=high,
            low=low,
            close=close,
            volume=rng.integers(1000, 100000, size=size),
        ),
        index=dates,
    )


def prepare(df):
    if (
        not isinstance(df.index, pd.DatetimeIndex)
        or not df.index.is_monotonic_increasing
        or not df.index.is_unique
    ):
        raise ValueError("Timestamps must be unique and increasing")
    if not set(COLUMNS).issubset(df):
        raise ValueError("Expected open, high, low, close, volume")
    bars = df[COLUMNS].astype(float)
    if (
        not np.isfinite(bars).all().all()
        or (bars.volume < 0).any()
        or (bars.low <= 0).any()
        or (bars.high < bars[["open", "close"]].max(axis=1)).any()
        or (bars.low > bars[["open", "close"]].min(axis=1)).any()
    ):
        raise ValueError("Invalid OHLCV values")
    c = bars.close
    r = np.log(c).diff()
    x = pd.DataFrame(
        {
            "return": r,
            "momentum": c.pct_change(5),
            "range": (bars.high - bars.low) / c,
            "body": (c - bars.open) / bars.open,
            "volatility": r.rolling(20).std(),
            "volume_change": np.log1p(bars.volume).diff(),
        }
    )
    for length in (20, 50, 200):
        x[f"sma_{length}"] = c / c.rolling(length).mean() - 1
    x = x.dropna().iloc[:-1]
    if len(x) < 200:
        raise ValueError("At least 400 bars required")
    y = pd.DataFrame(
        {
            "up": (c.shift(-1) > c).astype(int),
            "next_high": bars.high.shift(-1),
            "high_change": bars.high.shift(-1) / c - 1,
            "high": bars.high,
            "close": c,
            "target_time": bars.index.to_series().shift(-1),
        }
    ).loc[x.index]
    return x, y
