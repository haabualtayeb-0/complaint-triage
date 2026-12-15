import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import complaint_map as cm
import filer_sentiment_pipeline as fsp
import issue_pipeline as ip
import routing_pipeline as rp
import timely_pipeline as tp
from common import REPORTS_DIR

LOW_CONFIDENCE = 0.5
TIMELY_COMPANIES = 5


class TriageAgent:
    def __init__(self):
        self.triage_index = joblib.load(ip.TRIAGE_PATH)
        self.routing = joblib.load(rp.MODEL_PATH)
        self.timely = joblib.load(tp.MODEL_PATH)
        self.map = joblib.load(cm.MAP_PATH) if cm.MAP_PATH.exists() else None
        recent = self.timely["rate_tables"]["company_untimely_365_60"]
        self.companies = recent.sort_values("n", ascending=False)["Company"].astype(str).tolist()
        ip.get_encoder(self.triage_index["model_name"])
        fsp.score_texts(["warm up"])
        self.metrics = self._load_metrics()

    def _load_metrics(self) -> dict:
        def read(name):
            p = REPORTS_DIR / name
            return json.loads(p.read_text()) if p.exists() else {}
        real, routing, timely = read("real_eval_metrics.json"), read("routing_metrics.json"), read("timely_metrics.json")
        filer = read("filer_sentiment_metrics.json")
        allr, named, not_named = real.get("all", {}), real.get("company_named_in_text", {}), real.get("company_not_named", {})
        honest = timely.get(timely.get("headline", "without_placeholder_and_credit_bureaus"), {})
        e2e = timely.get("end_to_end", {})
        return {
            "product_and_issue": {
                "eval": real.get("eval_set"),
                "product_top1": allr.get("product_top1"), "product_top3": allr.get("product_top3"),
                "issue_top1": allr.get("issue_top1"),
                "issue_top1_when_product_given": allr.get("issue_top1_when_product_given"),
            },
            "company_routing": {
                "model": "company named in text, else hierarchical Bayesian back-off over the issue route",
                "real_top1_named": named.get("company_top1"),
                "real_top1_not_named": not_named.get("company_top1"),
                "share_named": named.get("share_of_complaints"),
                "top1_true_route_outside_credit_reporting": routing.get("chosen", {}).get("non_credit_reporting_top1"),
            },
            "timely_response": {
                "model": "CatBoost",
                "honest_test": "without the placeholder company and the three credit bureaus",
                "roc_auc": honest.get("roc_auc"),
                "average_precision": honest.get("average_precision"),
                "base_rate": self.timely["base_rate"],
                "roc_auc_true_company": e2e.get("true_company", {}).get("roc_auc"),
                "roc_auc_predicted_company": e2e.get("predicted_company", {}).get("roc_auc"),
            },
            "sentiment": {
                "models": filer.get("models"),
                "note": "Describes the tone of the wording. No labeled complaint sentiment exists, "
                        "so it is not validated as a prediction.",
            },
        }

    def triage(self, text: str, product: str | None = None, state: str | None = None,
               submitted_via: str = "Web", company: str | None = None) -> dict:
        text = text.strip()
        named = [company] if company else rp.detect_companies(text, self.routing["aliases"])
        prior = (rp.product_prior(self.routing, self.triage_index["products"], named)
                 if named and not product else None)
        q = ip._embed(self.triage_index, [text])
        tri = ip.predict_text([text], [product] if product else None, index=self.triage_index,
                              product_priors=[prior], embeddings=q)[0]
        top_route = tri["routes"][0]

        if company:
            routing = {"source": "given_by_user", "named": [company],
                       "companies": [{"company": company, "probability": 1.0}]}
        else:
            routing = rp.predict(text, tri["routes"], bundle=self.routing)
        companies = routing["companies"][:TIMELY_COMPANIES]
        records = [{
            "Product": tri["product"], "Sub-product": top_route["Sub-product"],
            "Issue": top_route["Issue"], "Sub-issue": top_route["Sub-issue"],
            "Company": c["company"], "State": state or "Unknown", "Submitted via": submitted_via,
        } for c in companies]
        per_company = tp.predict(records, bundle=self.timely)
        weight = sum(c["probability"] for c in companies)
        p_untimely = sum(c["probability"] * r["untimely_probability"] for c, r in zip(companies, per_company)) / weight

        sentiment = fsp.predict_text([text])[0]
        explanation = ip.explain(text, tri["product"], tri["issues"][0]["issue"], index=self.triage_index,
                                 embedding=q[0])
        neighbours = cm.locate(q[0], self.map) if self.map else None

        def conf(p):
            return "low" if p < LOW_CONFIDENCE else "high" if p >= 0.8 else "medium"

        top_product = tri["products"][0]["probability"] if not tri["product_given"] else 1.0
        return {
            "input": {"text": text, "product": product, "state": state, "company": company},
            "product": {"value": tri["product"], "probability": top_product, "given_by_user": tri["product_given"],
                        "used_named_company": prior is not None,
                        "confidence": conf(top_product), "alternatives": tri["products"]},
            "sub_product": {"value": tri["sub_products"][0]["sub_product"],
                            "probability": tri["sub_products"][0]["probability"],
                            "confidence": conf(tri["sub_products"][0]["probability"]),
                            "alternatives": tri["sub_products"]},
            "issue": {"value": tri["issues"][0]["issue"], "probability": tri["issues"][0]["probability"],
                      "matched_sub_issue": tri["issues"][0].get("matched_sub_issue"),
                      "confidence": conf(tri["issues"][0]["probability"]), "alternatives": tri["issues"]},
            "company": {"value": companies[0]["company"], "probability": companies[0]["probability"],
                        "source": routing["source"], "named_in_text": routing["named"],
                        "confidence": "high" if routing["source"] != "predicted_from_issue" else conf(companies[0]["probability"]),
                        "alternatives": routing["companies"]},
            "timely_response": {
                "timely_probability": 1 - p_untimely, "untimely_probability": p_untimely,
                "risk_vs_average": p_untimely / self.timely["base_rate"],
                "prediction": "timely" if p_untimely < 0.5 else "untimely",
                "by_company": [{"company": c["company"], "company_probability": c["probability"],
                                "untimely_probability": r["untimely_probability"],
                                "company_recent_untimely_rate": r["company_recent_untimely_rate"],
                                "company_known": r["company_known"]} for c, r in zip(companies, per_company)],
            },
            "sentiment": sentiment,
            "explanation": explanation,
            "similar": neighbours,
            "model_quality": self.metrics,
        }
