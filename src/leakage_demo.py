"""
Почему исходная версия проекта показывала R² = 0.998 и почему это ничего не значит.

1. Исходный сетап: Close дня t предсказывается по Open/High/Low/MA7 того же дня t
   (MA7 уже содержит сам Close), скейлер обучен на всех данных до разбиения.
2. Наивный прогноз «завтра = сегодня» на уровнях цены тоже даёт R² ≈ 0.99:
   цена сильно автокоррелирована, поэтому R² на уровнях цены не показывает
   никакой прогнозной силы.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler


def original_setup_r2(df: pd.DataFrame) -> float:
    d = df.copy()
    d["MA7"] = d["Close"].rolling(7).mean()
    d["MA30"] = d["Close"].rolling(30).mean()
    d["Daily_Return"] = d["Close"].pct_change()
    d["Volatility"] = d["High"] - d["Low"]
    d["Cumulative_Volume"] = d["Volume"].rolling(14).sum()
    d = d.dropna()
    feats = ["Open", "High", "Low", "Volume", "MA7", "MA30",
             "Daily_Return", "Volatility", "Cumulative_Volume"]
    X = MinMaxScaler().fit_transform(d[feats])           # утечка: fit на всех данных
    y = d["Close"].to_numpy()
    split = int(len(X) * 0.8)
    lr = LinearRegression().fit(X[:split], y[:split])
    return float(r2_score(y[split:], lr.predict(X[split:])))


def naive_price_r2(df: pd.DataFrame, test_share: float = 0.2) -> float:
    close = df["Close"]
    pred = close.shift(1)
    split = int(len(close) * (1 - test_share))
    return float(r2_score(close.iloc[split:], pred.iloc[split:]))


def run(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {"setup": "Исходный проект (признаки того же дня, скейлер на всех данных)",
         "r2_price_level": original_setup_r2(df)},
        {"setup": "Наивный прогноз «завтра = сегодня», без всякой модели",
         "r2_price_level": naive_price_r2(df)},
    ])
