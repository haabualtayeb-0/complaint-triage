import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPORTS_DIR, ROOT

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
SENTIMENTS = ["negative", "neutral", "positive"]
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

METRICS_PATH = REPORTS_DIR / "filer_sentiment_metrics.json"
EVAL_PATH = ROOT / "data" / "real_eval.parquet"

_pipes = {}


def _pipe(name: str):
    if name not in _pipes:
        from transformers import pipeline
        _pipes[name] = pipeline("text-classification", model=name, top_k=None, device="cpu")
    return _pipes[name]


def score_texts(texts: list[str]) -> pd.DataFrame:
    sent = _pipe(SENTIMENT_MODEL)(texts, batch_size=32, truncation=True, max_length=512)
    emo = _pipe(EMOTION_MODEL)(texts, batch_size=32, truncation=True, max_length=512)
    rows = []
    for s, e in zip(sent, emo):
        r = {f"p_{d['label']}": d["score"] for d in s}
        r.update({f"emo_{d['label']}": d["score"] for d in e})
        rows.append(r)
    out = pd.DataFrame(rows)
    out["sentiment"] = out[[f"p_{s}" for s in SENTIMENTS]].idxmax(axis=1).str[2:]
    out["sentiment_confidence"] = out[[f"p_{s}" for s in SENTIMENTS]].max(axis=1)
    out["emotion"] = out[[f"emo_{e}" for e in EMOTIONS]].idxmax(axis=1).str[4:]
    out["emotion_confidence"] = out[[f"emo_{e}" for e in EMOTIONS]].max(axis=1)
    out["negativity"] = out["p_negative"] - out["p_positive"]
    return out


def consistency_check() -> dict:
    ev = pd.read_parquet(EVAL_PATH).rename(columns={"Issue": "issue", "Product": "product"})
    own = score_texts(ev["text"].tolist())
    label = score_texts(ev["issue"].tolist())
    return {
        "eval_set": "data/real_eval.parquet (real CFPB narratives; unweighted)",
        "n": int(len(ev)),
        "share_negative_own_words": float((own["sentiment"] == "negative").mean()),
        "share_negative_issue_label": float((label["sentiment"] == "negative").mean()),
        "sentiment_agreement": float((own["sentiment"] == label["sentiment"]).mean()),
        "emotion_agreement": float((own["emotion"] == label["emotion"]).mean()),
        "negativity_correlation": float(np.corrcoef(own["negativity"], label["negativity"])[0, 1]),
        "mean_negativity_own_words": float(own["negativity"].mean()),
        "mean_negativity_issue_label": float(label["negativity"].mean()),
    }


def run() -> dict:
    REPORTS_DIR.mkdir(exist_ok=True)
    metrics = {"models": {"sentiment": SENTIMENT_MODEL, "emotion": EMOTION_MODEL},
               "consistency_check": consistency_check()}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def _summarize(row: pd.Series) -> dict:
    return {
        "sentiment": row["sentiment"],
        "sentiment_confidence": float(row["sentiment_confidence"]),
        "sentiment_probabilities": {s: float(row[f"p_{s}"]) for s in SENTIMENTS},
        "emotion": row["emotion"],
        "emotion_confidence": float(row["emotion_confidence"]),
        "emotion_probabilities": {e: float(row[f"emo_{e}"]) for e in EMOTIONS},
        "negativity": float(row["negativity"]),
    }


def predict_text(texts: list[str]) -> list[dict]:
    return [_summarize(row) for _, row in score_texts(texts).iterrows()]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
