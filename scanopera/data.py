"""Étape 1a : contrôle et nettoyage des relevés du PAM."""
import pandas as pd

from .config import PROCESSED, RAW

KEY = ["market", "commodity", "unit"]
COLUMNS = ["date", "admin1", "market", "latitude", "longitude", "category", "commodity", "unit", "price"]


def month_index(dates: pd.Series) -> pd.Series:
    """Numéro de mois absolu : deux mois consécutifs diffèrent de 1."""
    return dates.dt.year * 12 + dates.dt.month - 1


def month_label(t: int) -> str:
    return f"{t // 12}-{t % 12 + 1:02d}"


def parse_month(label: str) -> int:
    year, month = label.split("-")
    return int(year) * 12 + int(month) - 1


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Garde les prix de détail en ariary, un par série et par mois."""
    missing = set(COLUMNS + ["pricetype", "currency"]) - set(raw.columns)
    if missing:
        raise ValueError(f"Colonnes absentes du fichier : {sorted(missing)}")
    df = raw[(raw.pricetype == "Retail") & (raw.currency == "MGA") & (raw.price > 0)]
    df = df[COLUMNS].dropna().copy()
    df["date"] = pd.to_datetime(df["date"])
    df["t"] = month_index(df["date"])
    df = df.sort_values(KEY + ["t"]).drop_duplicates(KEY + ["t"], keep="last")
    return df.drop(columns="date").reset_index(drop=True)


def load() -> pd.DataFrame:
    return pd.read_csv(PROCESSED)


def main() -> None:
    raw = pd.read_csv(RAW)
    df = clean(raw)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(raw)} relevés lus, {len(df)} gardés, {df.groupby(KEY).ngroups} séries")


if __name__ == "__main__":
    main()
