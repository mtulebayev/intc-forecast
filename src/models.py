"""Модели. Скейлер живёт ВНУТРИ пайплайна, поэтому обучается только на трейне каждого фолда."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src import config


class ZeroReturn(BaseEstimator, RegressorMixin):
    """Наивный бейзлайн (random walk): завтрашняя цена = сегодняшней."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class MeanReturn(BaseEstimator, RegressorMixin):
    """Бейзлайн: средняя историческая доходность (дрейф)."""
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def get_models() -> dict:
    rs = config.RANDOM_STATE
    return {
        "naive_zero": ZeroReturn(),
        "historical_mean": MeanReturn(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=50,
            n_jobs=-1, random_state=rs),
        "xgboost": XGBRegressor(
            n_estimators=300, learning_rate=0.02, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=rs, n_jobs=-1),
    }
