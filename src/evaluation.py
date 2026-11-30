import numpy as np
import pandas as pd


def metrics(y_true, y_pred, close_today, next_close) -> dict:
    """
    y_true / y_pred — лог-доходности завтрашнего дня.
    R2_oos считается относительно наивного прогноза «доходность = 0»:
    > 0 значит, что модель лучше random walk.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    price_pred = np.asarray(close_today) * np.exp(y_pred)
    sse_model = np.sum((y_true - y_pred) ** 2)
    sse_naive = np.sum(y_true ** 2)
    return {
        "rmse_return": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae_price": float(np.mean(np.abs(np.asarray(next_close) - price_pred))),
        "r2_oos_vs_naive": float(1 - sse_model / sse_naive),
        "direction_acc": float(np.mean(np.sign(y_pred) == np.sign(y_true)))
        if np.any(y_pred != 0) else np.nan,
    }


def backtest(y_true, y_pred) -> pd.DataFrame:
    """Стратегия: держим акцию завтра, если прогноз > 0, иначе в кэше. Без комиссий."""
    y_true = np.asarray(y_true)
    pos = (np.asarray(y_pred) > 0).astype(float)
    return pd.DataFrame({
        "buy_and_hold": np.exp(np.cumsum(y_true)),
        "strategy": np.exp(np.cumsum(pos * y_true)),
        "position": pos,
    })


def sharpe(log_returns) -> float:
    r = np.expm1(np.asarray(log_returns))
    return float(np.sqrt(252) * r.mean() / r.std()) if r.std() > 0 else 0.0
