from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "complaints"
SAMPLE_PATH = ROOT / "data" / "complaints_sample.parquet"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

FILL_VALUES = {
    "Sub-product": "Not specified",
    "Sub-issue": "Not specified",
    "Company public response": "No public response",
    "Tags": "None",
    "State": "Unknown",
    "ZIP code": "Unknown",
}

RESPONSE_TO_SENTIMENT = {
    "Closed with monetary relief": "positive",
    "Closed with non-monetary relief": "positive",
    "Closed with relief": "positive",
    "Closed with explanation": "neutral",
    "Closed": "neutral",
    "Closed without relief": "negative",
    "Untimely response": "negative",
}


CURRENT_TAXONOMY_START = "2017-04-24"

LABEL_LAG_DAYS = 60

PRODUCT_RENAMES = {
    "Credit reporting, credit repair services, or other personal consumer reports":
        "Credit reporting or other personal consumer reports",
    "Payday loan, title loan, or personal loan":
        "Payday loan, title loan, personal loan, or advance loan",
}
ISSUE_RENAMES = {
    "Problem with a credit reporting company's investigation into an existing problem":
        "Problem with a company's investigation into an existing problem",
    "Problem with a company's investigation into an existing issue":
        "Problem with a company's investigation into an existing problem",
}


def canonicalize(df: pd.DataFrame, card_issues: set | None = None) -> pd.DataFrame:
    df = df[df["Date received"] >= CURRENT_TAXONOMY_START].copy()
    df["Product"] = df["Product"].replace(PRODUCT_RENAMES)
    df["Issue"] = df["Issue"].replace(ISSUE_RENAMES)
    mixed = df["Product"] == "Credit card or prepaid card"
    if card_issues is None:
        card_issues = set(df.loc[df["Product"] == "Credit card", "Issue"])
    df.loc[mixed, "Product"] = df.loc[mixed, "Issue"].map(
        lambda i: "Credit card" if i in card_issues else "Prepaid card"
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Issue", "Company response to consumer"]).copy()
    df = df.fillna(FILL_VALUES)
    for col in ["Date received", "Date sent to company"]:
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def iter_raw(columns: list[str] | None = None, chunksize: int = 1_000_000):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parts = sorted(RAW_DIR.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet parts in {RAW_DIR}.")
    buffer, buffered = [], 0

    def emit(table):
        df = table.to_pandas()
        return df.mask(df.eq(""))

    for path in parts:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=chunksize, columns=columns):
            buffer.append(batch); buffered += batch.num_rows
            while buffered >= chunksize:
                table = pa.Table.from_batches(buffer)
                yield emit(table.slice(0, chunksize))
                rest = table.slice(chunksize)
                buffer, buffered = rest.to_batches(), rest.num_rows
    if buffered:
        yield emit(pa.Table.from_batches(buffer))


def credit_card_issues() -> set:
    issues = set()
    for chunk in iter_raw(["Date received", "Product", "Issue"]):
        current = chunk[chunk["Date received"] >= CURRENT_TAXONOMY_START]
        product = current["Product"].replace(PRODUCT_RENAMES)
        issues |= set(current.loc[product == "Credit card", "Issue"].replace(ISSUE_RENAMES).dropna())
    return issues


def load_full(columns: list[str]) -> pd.DataFrame:
    from pandas.api.types import union_categoricals

    needed = list(dict.fromkeys(columns + ["Date received", "Product", "Issue", "Company response to consumer"]))
    card_issues = credit_card_issues()
    parts = []
    for chunk in iter_raw(needed):
        chunk = canonicalize(clean(chunk), card_issues)
        for col in chunk.columns:
            if not pd.api.types.is_datetime64_any_dtype(chunk[col]):
                chunk[col] = chunk[col].astype("category")
        parts.append(chunk)
    out = {}
    for col in parts[0].columns:
        if isinstance(parts[0][col].dtype, pd.CategoricalDtype):
            out[col] = pd.Categorical(union_categoricals([p[col] for p in parts]))
        else:
            out[col] = pd.concat([p[col] for p in parts], ignore_index=True).to_numpy()
    return pd.DataFrame(out)


def load_sample() -> pd.DataFrame:
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"{SAMPLE_PATH} not found. Run `python pipelines/build_sample.py` first."
        )
    return clean(pd.read_parquet(SAMPLE_PATH))


def rolling_rate(df: pd.DataFrame, hit: pd.Series, keys: list[str], start: int, end: int,
                 prior_rate: float, prior_strength: float = 20) -> np.ndarray:
    day = (df["Date received"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    pos = np.asarray(hit, dtype=float)
    out = np.empty(len(df))
    for idx in df.groupby(keys, sort=False).indices.values():
        idx = idx[np.argsort(day[idx], kind="stable")]
        d = day[idx]
        cum = np.concatenate([[0.0], np.cumsum(pos[idx])])
        lo = np.searchsorted(d, d - start, "left")
        hi = np.searchsorted(d, d - end, "right")
        out[idx] = (cum[hi] - cum[lo] + prior_strength * prior_rate) / (hi - lo + prior_strength)
    return out


def final_outcomes_only(df: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    as_of = df["Date received"].max() if as_of is None else as_of
    return df[df["Date received"] <= as_of - pd.Timedelta(days=LABEL_LAG_DAYS)]


def latest_rate_table(df: pd.DataFrame, hit: pd.Series, keys: list[str], start: int, end: int,
                      prior_rate: float, name: str, prior_strength: float = 20) -> pd.DataFrame:
    assert end >= LABEL_LAG_DAYS, "window must end where outcomes are final"
    last = df["Date received"].max()
    win = (df["Date received"] > last - pd.Timedelta(days=start)) & (
        df["Date received"] <= last - pd.Timedelta(days=end))
    g = (pd.DataFrame({"hit": np.asarray(hit, dtype=float)}, index=df.index)[win.to_numpy()]
         .join(df.loc[win, keys]).groupby(keys)["hit"].agg(n="size", pos="sum"))
    g[name] = (g["pos"] + prior_strength * prior_rate) / (g["n"] + prior_strength)
    return g[[name, "n"]].reset_index()
