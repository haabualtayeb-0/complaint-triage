import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import filer_sentiment_pipeline as fsp
import issue_pipeline as ip
import routing_pipeline as rp
from build_real_eval import REAL_EVAL_PATH, REAL_EVAL_START
from common import REPORTS_DIR

METRICS_PATH = REPORTS_DIR / "real_eval_metrics.json"
RESULTS_PATH = REPORTS_DIR / "real_eval_results.csv"
BY_PRODUCT_PATH = REPORTS_DIR / "real_eval_by_product.csv"
CREDIT_REPORTING = "Credit reporting or other personal consumer reports"


def wmean(x, w) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.average(x, weights=w)) if len(x) else float("nan")


def run() -> dict:
    ev = pd.read_parquet(REAL_EVAL_PATH)
    texts = ev["text"].tolist()
    w = ev["weight"].to_numpy()
    index = joblib.load(ip.TRIAGE_PATH)
    routing = rp.as_of(REAL_EVAL_START)

    cache = dict(zip(texts, ip._embed(index, texts)))
    ip._embed = lambda _index, ts: np.stack([cache[t] for t in ts])  # noqa: E731

    named = [rp.detect_companies(t, routing["aliases"]) for t in texts]
    priors = [rp.product_prior(routing, index["products"], n) if n else None for n in named]
    tri = ip.predict_text(texts, index=index, product_priors=priors)
    given = ip.predict_text(texts, products=ev["Product"].tolist(), index=index)
    routed = [rp.predict(t, r["routes"], bundle=routing) for t, r in zip(texts, tri)]

    res = pd.DataFrame({
        "complaint_id": ev["Complaint ID"], "date": ev["Date received"].dt.date.astype(str),
        "product": ev["Product"], "issue": ev["Issue"], "company": ev["Company"], "weight": w,
        "predicted_product": [r["products"][0]["product"] for r in tri],
        "product_confidence": [r["products"][0]["probability"] for r in tri],
        "product_top3": [ev["Product"].iat[i] in [p["product"] for p in r["products"]] for i, r in enumerate(tri)],
        "predicted_issue": [r["issues"][0]["issue"] for r in tri],
        "issue_confidence": [r["issues"][0]["probability"] for r in tri],
        "issue_top3": [ev["Issue"].iat[i] in [x["issue"] for x in r["issues"]] for i, r in enumerate(tri)],
        "issue_given_product": [r["issues"][0]["issue"] for r in given],
        "company_source": [r["source"] for r in routed],
        "predicted_company": [r["companies"][0]["company"] for r in routed],
        "company_confidence": [r["companies"][0]["probability"] for r in routed],
        "company_top3": [ev["Company"].iat[i] in [c["company"] for c in r["companies"][:3]] for i, r in enumerate(routed)],
        "text": ev["text"].str.slice(0, 400),
    })
    res["product_correct"] = res["predicted_product"] == res["product"]
    res["issue_correct"] = res["predicted_issue"] == res["issue"]
    res["issue_correct_given_product"] = res["issue_given_product"] == res["issue"]
    res["company_correct"] = res["predicted_company"] == res["company"]

    own = fsp.score_texts(texts)
    label = fsp.score_texts(ev["Issue"].tolist())
    res["tone"], res["negativity"] = own["sentiment"].to_numpy(), own["negativity"].to_numpy()
    res["emotion"] = own["emotion"].to_numpy()

    def block(mask) -> dict:
        m = np.asarray(mask)
        r, ww = res[m], w[m]
        return {"n": int(m.sum()),
                "product_top1": wmean(r["product_correct"], ww), "product_top3": wmean(r["product_top3"], ww),
                "issue_top1": wmean(r["issue_correct"], ww), "issue_top3": wmean(r["issue_top3"], ww),
                "issue_top1_when_product_given": wmean(r["issue_correct_given_product"], ww),
                "company_top1": wmean(r["company_correct"], ww), "company_top3": wmean(r["company_top3"], ww)}

    is_named = (res["company_source"] == "named_in_text").to_numpy()
    outside = (res["product"] != CREDIT_REPORTING).to_numpy()
    everything = np.ones(len(res), bool)
    right = res["product_correct"].to_numpy()

    bins = pd.cut(res["product_confidence"], [0, .4, .6, .8, .9, 1.0], include_lowest=True)
    calib = [{"confidence_bin": str(b), "n": int(len(g)), "mean_confidence": wmean(g["product_confidence"], g["weight"]),
              "accuracy": wmean(g["product_correct"], g["weight"])}
             for b, g in res.groupby(bins, observed=True)]
    company_bins = pd.cut(res.loc[~is_named, "company_confidence"], [0, .2, .4, .6, 1.0], include_lowest=True)
    company_calib = [{"confidence_bin": str(b), "n": int(len(g)),
                      "mean_confidence": wmean(g["company_confidence"], g["weight"]),
                      "accuracy": wmean(g["company_correct"], g["weight"])}
                     for b, g in res[~is_named].groupby(company_bins, observed=True)]

    top_product = ev["Product"].value_counts().idxmax()
    metrics = {
        "eval_set": f"{REAL_EVAL_PATH.name}: {len(res):,} real CFPB narratives, {res['date'].min()} to "
                    f"{res['date'].max()} (archived public narratives, CC0); weighted to the real product mix",
        "all": block(everything),
        "outside_credit_reporting": block(outside),
        "company_named_in_text": {**block(is_named), "share_of_complaints": wmean(is_named, w)},
        "company_not_named": block(~is_named),
        "baselines": {
            "product_always_credit_reporting": wmean(res["product"] == top_product, w),
            "company_most_common_for_true_product": None,
        },
        "product_confidence": {
            "mean_when_correct": wmean(res.loc[right, "product_confidence"], w[right]),
            "mean_when_wrong": wmean(res.loc[~right, "product_confidence"], w[~right]),
            "calibration": calib,
        },
        "company_confidence_when_not_named": company_calib,
        "tone": {
            "note": "No sentiment labels exist for complaints: this describes the scores, it is not an accuracy.",
            "share_negative_own_words": wmean(own["sentiment"] == "negative", w),
            "share_neutral_own_words": wmean(own["sentiment"] == "neutral", w),
            "share_positive_own_words": wmean(own["sentiment"] == "positive", w),
            "share_negative_issue_label": wmean(label["sentiment"] == "negative", w),
            "negativity_correlation_own_words_vs_label": float(np.corrcoef(own["negativity"], label["negativity"])[0, 1]),
            "top_emotions": (pd.Series(w).groupby(own["emotion"].to_numpy()).sum() / w.sum())
                            .sort_values(ascending=False).round(3).to_dict(),
        },
    }
    level1 = routing["model"]["tables"][1]
    top_by_product = {k[0]: v[0].idxmax() for k, v in level1.items()}
    metrics["baselines"]["company_most_common_for_true_product"] = wmean(
        res["product"].map(top_by_product) == res["company"], w)
    metrics["baselines"]["company_most_common_for_true_product_not_named"] = wmean(
        (res["product"].map(top_by_product) == res["company"])[~is_named], w[~is_named])

    by_product = res.groupby("product").agg(
        n=("product", "size"), product_top1=("product_correct", "mean"), issue_top1=("issue_correct", "mean"),
        issue_top1_given_product=("issue_correct_given_product", "mean"),
        company_top1=("company_correct", "mean"), company_named_share=("company_source", lambda s: (s == "named_in_text").mean()),
        mean_negativity=("negativity", "mean"))
    REPORTS_DIR.mkdir(exist_ok=True)
    by_product.round(3).to_csv(BY_PRODUCT_PATH)
    res.drop(columns=["weight"]).to_csv(RESULTS_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
