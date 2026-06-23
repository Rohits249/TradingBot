import numpy as np
import pandas as pd

from tradingbot.strategy.indicators import ema, session_vwap, volume_sma, with_indicators


def _bars(n=30):
    idx = pd.date_range("2024-06-03 09:30", periods=n, freq="5min", tz="America/New_York")
    close = pd.Series(np.linspace(10, 12, n), index=idx)
    df = pd.DataFrame(
        {
            "open": close - 0.05,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": pd.Series(np.full(n, 1000.0), index=idx),
        }
    )
    return df


def test_ema_matches_recursion():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = ema(s, 3)
    # alpha = 2/(3+1) = 0.5; ema_0=1, ema_1=1.5, ema_2=2.25, ema_3=3.125
    assert result.iloc[0] == 1.0
    assert result.iloc[1] == 1.5
    assert abs(result.iloc[3] - 3.125) < 1e-9


def test_volume_sma_min_periods():
    v = pd.Series([1.0] * 49 + [10.0])
    assert pd.isna(volume_sma(v, 50).iloc[48])
    assert volume_sma(v, 50).iloc[49] == (49 + 10) / 50


def test_session_vwap_resets_daily():
    df1 = _bars(10)
    df2 = _bars(10)
    df2.index = df2.index + pd.Timedelta(days=1)
    df = pd.concat([df1, df2])
    vwap = session_vwap(df)
    # First bar of each session should equal that bar's typical price
    tp_first_day = (df.iloc[0]["high"] + df.iloc[0]["low"] + df.iloc[0]["close"]) / 3
    tp_first_day2 = (df.iloc[10]["high"] + df.iloc[10]["low"] + df.iloc[10]["close"]) / 3
    assert abs(vwap.iloc[0] - tp_first_day) < 1e-9
    assert abs(vwap.iloc[10] - tp_first_day2) < 1e-9


def test_with_indicators_adds_columns():
    df = with_indicators(_bars(60))
    for col in ("ema_fast", "ema_slow", "vol_ma", "vwap"):
        assert col in df.columns
