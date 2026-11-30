from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "INTC.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TICKER = "INTC"
START = "2019-01-01"
END = "2025-10-01"          # фиксируем период, чтобы результаты воспроизводились

TEST_SHARE = 0.2            # последние 20% дней — отложенный тест
N_SPLITS = 5                # walk-forward фолды на трейне
RANDOM_STATE = 42
