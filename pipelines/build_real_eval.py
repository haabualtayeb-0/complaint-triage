import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, canonicalize, clean, credit_card_issues, iter_raw

SOURCE = ("https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints/"
          "resolve/main/has-text/train-00002-of-00003.parquet")
EXTERNAL_DIR = ROOT / "data" / "external"
REAL_EVAL_PATH = ROOT / "data" / "real_eval.parquet"
REAL_EVAL_START = "2022-07-01"
PER_PRODUCT = 300
SEED = 7
LABELS = ["Date received", "Product", "Sub-product", "Issue", "Sub-issue", "Company", "State",
          "Company response to consumer", "Timely response?", "Complaint ID"]


def download() -> Path:
    path = EXTERNAL_DIR / "cfpb_narratives_part2.parquet"
    if not path.exists():
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {SOURCE} ...", flush=True)
        urllib.request.urlretrieve(SOURCE, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
    return path


def build() -> pd.DataFrame:
    narratives = pd.read_parquet(download(), columns=["Date received", "Complaint ID", "Consumer complaint narrative"])
    narratives = narratives[narratives["Date received"] >= REAL_EVAL_START].dropna()
    narratives = narratives.rename(columns={"Consumer complaint narrative": "text"})
    narratives["Complaint ID"] = narratives["Complaint ID"].astype(str)
    ids = set(narratives["Complaint ID"])

    card_issues = credit_card_issues()
    found = []
    for chunk in iter_raw(LABELS):
        hit = chunk[chunk["Complaint ID"].isin(ids)]
        if len(hit):
            found.append(canonicalize(clean(hit), card_issues))
    labels = pd.concat(found, ignore_index=True)

    df = narratives[["Complaint ID", "text"]].merge(labels, on="Complaint ID")
    df = df[df["text"].str.strip().str.len() >= 20]
    print(f"{len(narratives):,} narratives from {REAL_EVAL_START}; {len(df):,} matched to data/complaints/")
    shuffled = df.sample(frac=1, random_state=SEED)
    sample = shuffled.groupby("Product", observed=True).head(PER_PRODUCT).reset_index(drop=True)
    real_share = df["Product"].value_counts(normalize=True)
    sample_share = sample["Product"].value_counts(normalize=True)
    sample["weight"] = sample["Product"].map(real_share / sample_share).astype(float)
    sample.to_parquet(REAL_EVAL_PATH, index=False)
    print(f"Saved {len(sample):,} real complaints to {REAL_EVAL_PATH}")
    print(pd.DataFrame({"in_sample": sample["Product"].value_counts(),
                        "real_share": real_share.round(3)}).to_string())
    return sample


if __name__ == "__main__":
    build()
