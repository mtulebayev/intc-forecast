"""Загрузка дневных котировок INTC через yfinance с кешированием в CSV."""
import pandas as pd

from src import config

COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download(force: bool = False) -> pd.DataFrame:
    if config.DATA_CSV.exists() and not force:
        return load()
    import yfinance as yf

    df = yf.download(config.TICKER, start=config.START, end=config.END,
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):          # новые версии yfinance
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS]
    df.index.name = "Date"
    config.DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_CSV)
    return load()


def load() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_CSV, index_col="Date", parse_dates=True)
    df = df.loc[config.START:config.END].sort_index()
    assert df.index.is_unique, "duplicate dates"
    return df.ffill().dropna()
