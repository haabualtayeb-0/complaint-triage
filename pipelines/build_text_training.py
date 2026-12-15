import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_real_eval import EXTERNAL_DIR, REAL_EVAL_START, download
from common import canonicalize, clean, credit_card_issues, iter_raw

TAXONOMY_START = "2017-04-24"
TUNE_START = "2022-04-01"
TRAIN_PATH = EXTERNAL_DIR / "text_training.parquet"
EMB_PATH = EXTERNAL_DIR / "text_training_emb.npy"
LABELS = ["Product", "Sub-product", "Issue", "Sub-issue", "Company", "Complaint ID", "Company response to consumer"]
MIN_CHARS = 20


def get_fast_encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    import issue_pipeline as ip
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(ip.EMBEDDING_MODEL, device=device)
    if device != "cpu":
        enc.half()
    return enc


def embed(texts: list[str], enc=None) -> np.ndarray:
    import issue_pipeline as ip
    enc = enc or get_fast_encoder()
    return enc.encode([ip.QUERY_PREFIX + t for t in texts], batch_size=64, normalize_embeddings=True,
                      show_progress_bar=True).astype(np.float16)


def build() -> pd.DataFrame:
    n = pd.read_parquet(download(), columns=["Date received", "Complaint ID", "Consumer complaint narrative"])
    n = n[(n["Date received"] >= TAXONOMY_START) & (n["Date received"] < REAL_EVAL_START)].dropna()
    n = n.rename(columns={"Consumer complaint narrative": "text"})
    n["Complaint ID"] = n["Complaint ID"].astype(str)
    n = n[n["text"].str.strip().str.len() >= MIN_CHARS]
    ids = set(n["Complaint ID"])

    card_issues = credit_card_issues()
    found = [canonicalize(clean(c[c["Complaint ID"].isin(ids)]), card_issues)
             for c in iter_raw(LABELS + ["Date received"])]
    labels = pd.concat(found, ignore_index=True).drop(columns=["Date received", "Company response to consumer"])
    df = n[["Complaint ID", "Date received", "text"]].merge(labels, on="Complaint ID")
    df["split"] = np.where(df["Date received"] < TUNE_START, "train", "tune")
    df = df.sort_values("Complaint ID").reset_index(drop=True)
    print(f"{len(n):,} narratives {TAXONOMY_START} to {REAL_EVAL_START}; {len(df):,} matched")
    print(df["split"].value_counts().to_string())
    print(df["Product"].value_counts().to_string())

    emb = embed(df["text"].tolist())
    np.save(EMB_PATH, emb)
    df.to_parquet(TRAIN_PATH, index=False)
    return df


if __name__ == "__main__":
    build()
