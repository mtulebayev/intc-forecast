"""
Полный прогон: данные → признаки → walk-forward CV → отложенный тест →
бэктест → демонстрация утечки → отчёты в reports/.

Запуск:  python -m src.pipeline
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

from src import config, data, evaluation, leakage_demo  # noqa: E402
from src.features import FEATURES, make_features  # noqa: E402
from src.models import get_models  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def walk_forward_cv(train: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window CV: каждый фолд обучается только на прошлом."""
    tscv = TimeSeriesSplit(n_splits=config.N_SPLITS)
    rows = []
    for name, model in get_models().items():
        for fold, (tr, va) in enumerate(tscv.split(train)):
            m = clone(model).fit(train.iloc[tr][FEATURES], train.iloc[tr]["target"])
            v = train.iloc[va]
            pred = m.predict(v[FEATURES])
            rows.append({"model": name, "fold": fold,
                         **evaluation.metrics(v["target"], pred, v["close"], v["next_close"])})
    cv = pd.DataFrame(rows)
    return (cv.groupby("model")
              .agg(rmse_return=("rmse_return", "mean"),
                   r2_oos_vs_naive=("r2_oos_vs_naive", "mean"),
                   r2_oos_std=("r2_oos_vs_naive", "std"),
                   direction_acc=("direction_acc", "mean"))
              .sort_values("rmse_return").reset_index())


def main():
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading data...")
    raw = data.download()
    df = make_features(raw)
    split = int(len(df) * (1 - config.TEST_SHARE))
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"    {len(df)} days | train {train.index[0].date()}..{train.index[-1].date()}"
          f" | test {test.index[0].date()}..{test.index[-1].date()}")

    print("2/5 Walk-forward CV on train...")
    cv = walk_forward_cv(train)
    print(cv.round(4).to_string(index=False))

    print("3/5 Hold-out test...")
    preds, rows = {}, []
    for name, model in get_models().items():
        m = clone(model).fit(train[FEATURES], train["target"])
        p = m.predict(test[FEATURES])
        preds[name] = p
        bt = evaluation.backtest(test["target"], p)
        rows.append({
            "model": name,
            **evaluation.metrics(test["target"], p, test["close"], test["next_close"]),
            "strategy_return": float(bt["strategy"].iloc[-1] - 1),
            "strategy_sharpe": evaluation.sharpe(bt["position"] * test["target"].to_numpy()),
        })
    hold = pd.DataFrame(rows)
    bh = float(np.exp(test["target"].sum()) - 1)
    print(hold.round(4).to_string(index=False))
    print(f"    buy & hold over test: {bh:+.1%}")

    print("4/5 Leakage demo...")
    leak = leakage_demo.run(raw)
    print(leak.round(4).to_string(index=False))

    print("5/5 Saving reports...")
    cv.to_csv(config.REPORTS / "cv_results.csv", index=False)
    hold.to_csv(config.REPORTS / "test_results.csv", index=False)
    leak.to_csv(config.REPORTS / "leakage_demo.csv", index=False)
    (config.REPORTS / "summary.json").write_text(json.dumps({
        "period": [str(df.index[0].date()), str(df.index[-1].date())],
        "test_period": [str(test.index[0].date()), str(test.index[-1].date())],
        "n_days": len(df), "buy_and_hold_test_return": bh,
    }, indent=2), encoding="utf-8")
    make_figures(test, preds, hold, leak, bh)
    print("Done. See reports/")


def make_figures(test, preds, hold, leak, bh):
    # 1. утечка: R² исходного проекта vs наивный прогноз
    plt.figure(figsize=(7, 3))
    plt.barh(["Original project\n(same-day features)", "Naive: tomorrow = today\n(no model)"],
             leak["r2_price_level"], color=["#c0392b", "#7f8c8d"])
    for i, v in enumerate(leak["r2_price_level"]):
        plt.text(v - 0.02, i, f"{v:.3f}", va="center", ha="right", color="white", weight="bold")
    plt.xlim(0, 1)
    plt.title("R² on price level looks great for both — it is meaningless")
    plt.tight_layout()
    plt.savefig(config.FIGURES / "leakage_r2.png")
    plt.close()

    # 2. метрика, которая важна: R² относительно random walk
    plt.figure(figsize=(7, 3.5))
    h = hold.set_index("model")["r2_oos_vs_naive"].drop("naive_zero")
    colors = ["#2e8b57" if v > 0 else "#c0392b" for v in h]
    plt.barh(h.index, h.values * 100, color=colors)
    plt.axvline(0, c="black", lw=1)
    plt.title("Out-of-sample R² vs naive random walk, % (test)")
    plt.xlabel("> 0 means the model beats 'tomorrow = today'")
    plt.tight_layout()
    plt.savefig(config.FIGURES / "r2_vs_naive.png")
    plt.close()

    # 3. прогноз цены на тесте (последние 120 дней) для лучшей модели
    best = hold[hold["model"] != "naive_zero"].sort_values("rmse_return").iloc[0]["model"]
    t = test.iloc[-120:]
    p = preds[best][-120:]
    plt.figure(figsize=(9, 4))
    plt.plot(t.index, t["next_close"], label="Actual next-day price", lw=2, c="black")
    plt.plot(t.index, t["close"] * np.exp(p), label=f"{best} forecast", lw=1.5)
    plt.plot(t.index, t["close"], label="Naive (today's price)", lw=1, ls="--", c="grey")
    plt.title("Next-day price: the model is almost the same as naive")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES / "price_forecast.png")
    plt.close()

    # 4. бэктест
    plt.figure(figsize=(9, 4))
    plt.plot(test.index, np.exp(np.cumsum(test["target"])), lw=2, c="black",
             label=f"Buy & hold ({bh:+.0%})")
    for name in ["ridge", "random_forest", "xgboost"]:
        bt = evaluation.backtest(test["target"], preds[name])
        plt.plot(test.index, bt["strategy"], lw=1.5,
                 label=f"{name} long/flat ({bt['strategy'].iloc[-1] - 1:+.0%})")
    plt.title("Backtest on test period (no transaction costs)")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES / "backtest.png")
    plt.close()


if __name__ == "__main__":
    main()
