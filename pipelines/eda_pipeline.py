import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CURRENT_TAXONOMY_START,
    ISSUE_RENAMES,
    LABEL_LAG_DAYS,
    PRODUCT_RENAMES,
    REPORTS_DIR,
    RESPONSE_TO_SENTIMENT,
    canonicalize,
    clean,
    iter_raw,
)

EDA_DIR = REPORTS_DIR / "eda"
CHUNK = 1_000_000
US_STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
                "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR".split())
COLUMNS = ["Date received", "Product", "Sub-product", "Issue", "Company", "State",
           "Company response to consumer", "Timely response?", "Date sent to company"]


def first_pass() -> tuple[pd.Timestamp, set, int]:
    newest, card_issues, total = pd.Timestamp.min, set(), 0
    for chunk in iter_raw(["Date received", "Product", "Issue"], CHUNK):
        total += len(chunk)
        dates = pd.to_datetime(chunk["Date received"], errors="coerce")
        newest = max(newest, dates.max())
        current = chunk[dates >= CURRENT_TAXONOMY_START]
        product = current["Product"].replace(PRODUCT_RENAMES)
        card_issues |= set(current.loc[product == "Credit card", "Issue"].replace(ISSUE_RENAMES).dropna())
    return newest, card_issues, total


def aggregate(chunk: pd.DataFrame, newest: pd.Timestamp, card_issues: set) -> dict:
    df = canonicalize(clean(chunk), card_issues)
    df["month"] = df["Date received"].dt.to_period("M").dt.to_timestamp()
    df["State"] = df["State"].where(df["State"].isin(US_STATES), "Other/Unknown")
    final = df["Date received"] <= newest - pd.Timedelta(days=LABEL_LAG_DAYS)
    closed = df["Company response to consumer"].isin(RESPONSE_TO_SENTIMENT) & final
    df["complaints"] = 1
    df["outcome_known"] = closed.astype(int)
    df["untimely"] = (df["Timely response?"].eq("No") & closed).astype(int)
    df["relief"] = (df["Company response to consumer"].map(RESPONSE_TO_SENTIMENT).eq("positive") & closed).astype(int)
    df["days_to_company_sum"] = (df["Date sent to company"] - df["Date received"]).dt.days.clip(lower=0).fillna(0)
    sums = ["complaints", "outcome_known", "untimely", "relief", "days_to_company_sum"]
    return {
        "volume": df.groupby(["Product", "State", "month"])[sums].sum(),
        "companies": df.groupby(["Product", "Company"])["complaints"].sum(),
        "issues": df.groupby(["Product", "Issue"])["complaints"].sum(),
        "sub_products": df.groupby(["Product", "Sub-product"])["complaints"].sum(),
        "first": df["Date received"].min(),
    }


def run() -> dict:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    newest, card_issues, total = first_pass()
    print(f"pass 1: {total:,} rows, newest {newest.date()} ({time.time() - t0:.0f}s)", flush=True)

    parts = {k: [] for k in ["volume", "companies", "issues", "sub_products"]}
    first = pd.Timestamp.max
    for i, chunk in enumerate(iter_raw(COLUMNS, CHUNK)):
        agg = aggregate(chunk, newest, card_issues)
        for k in parts:
            parts[k].append(agg[k])
        if pd.notna(agg["first"]):
            first = min(first, agg["first"])
        print(f"pass 2: chunk {i + 1} ({time.time() - t0:.0f}s)", flush=True)

    volume = pd.concat(parts["volume"]).groupby(level=[0, 1, 2]).sum().reset_index()
    volume["days_to_company_sum"] = volume["days_to_company_sum"].astype("int64")
    volume.to_parquet(EDA_DIR / "volume.parquet", index=False)
    for name in ["companies", "issues", "sub_products"]:
        t = pd.concat(parts[name]).groupby(level=[0, 1]).sum().rename("complaints").reset_index()
        t[t["complaints"] >= 2].to_parquet(EDA_DIR / f"{name}.parquet", index=False)

    rows = int(volume["complaints"].sum())
    meta = {
        "source": "full", "total_rows": total, "rows_in_tables": rows, "scale": 1.0,
        "first_date": str(first.date()), "last_date": str(newest.date()),
        "outcome_lag_days": LABEL_LAG_DAYS,
        "products": sorted(volume["Product"].unique()),
        "states": sorted(s for s in volume["State"].unique() if s != "Other/Unknown"),
    }
    (EDA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {rows:,} complaints in the tables ({time.time() - t0:.0f}s)", flush=True)
    return meta


if __name__ == "__main__":
    print(json.dumps(run(), indent=2)[:600])
