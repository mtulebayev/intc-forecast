"""
Признаки для прогноза доходности СЛЕДУЮЩЕГО дня.

Правило: признак в строке t использует только данные, известные
на закрытии дня t. Таргет — лог-доходность с t на t+1.
"""
import numpy as np
import pandas as pd


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Adj Close"]
    ret = np.log(close).diff()                       # доходность за день t

    f = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 5, 10):
        f[f"ret_lag{lag}"] = ret.shift(lag - 1)      # lag1 = доходность сегодняшнего дня
    f["ret_5d"] = ret.rolling(5).sum()
    f["ret_20d"] = ret.rolling(20).sum()
    f["vol_5d"] = ret.rolling(5).std()
    f["vol_20d"] = ret.rolling(20).std()
    f["close_to_ma7"] = close / close.rolling(7).mean() - 1
    f["close_to_ma30"] = close / close.rolling(30).mean() - 1
    f["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
    f["gap_pct"] = df["Open"] / df["Close"].shift(1) - 1
    f["volume_z20"] = ((df["Volume"] - df["Volume"].rolling(20).mean())
                       / df["Volume"].rolling(20).std())
    f["rsi14"] = rsi(close, 14)
    f["dow"] = df.index.dayofweek

    f["target"] = ret.shift(-1)                      # доходность завтрашнего дня
    f["close"] = close                               # для перевода доходности в цену
    f["next_close"] = close.shift(-1)
    return f.dropna()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss)


FEATURES = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10", "ret_5d", "ret_20d",
    "vol_5d", "vol_20d", "close_to_ma7", "close_to_ma30", "range_pct", "gap_pct",
    "volume_z20", "rsi14", "dow",
]
