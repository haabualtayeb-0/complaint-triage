import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import routing_pipeline as rp
from common import (
    CURRENT_TAXONOMY_START,
    LABEL_LAG_DAYS,
    MODELS_DIR,
    PRODUCT_RENAMES,
    REPORTS_DIR,
    final_outcomes_only,
    latest_rate_table,
    load_full,
    rolling_rate,
)

CAT_COLS = ["Product", "Sub-product", "Issue", "Sub-issue", "Company", "State", "Submitted via", "Tags"]
WINDOWS = [(365, LABEL_LAG_DAYS), (120, LABEL_LAG_DAYS)]
GROUPINGS = [("company", ["Company"]), ("company_product", ["Company", "Product"])]
RATE_FEATURES = [(f"{g}_untimely_{a}_{b}", keys, a, b) for a, b in WINDOWS for g, keys in GROUPINGS]
RATE_COLS = [f[0] for f in RATE_FEATURES]
PRIOR_STRENGTH = 20
TRAIN_FRACTION = 0.10
END_TO_END_N = 200_000
CREDIT_REPORTING = "Credit reporting or other personal consumer reports"

PLACEHOLDER_COMPANY = "Servicer under contract with Federal Student Aid"
CREDIT_BUREAUS = ["EQUIFAX, INC.", "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
                  "Experian Information Solutions Inc."]

MODEL_PATH = MODELS_DIR / "timely_model.joblib"
METRICS_PATH = REPORTS_DIR / "timely_metrics.json"


def load_labeled() -> pd.DataFrame:
    df = load_full(CAT_COLS + ["Timely response?"])
    df = df[df["Company response to consumer"] != "In progress"].reset_index(drop=True)
    df["untimely"] = df["Timely response?"].eq("No").astype(int)
    return df.drop(columns=["Timely response?", "Company response to consumer"])


def _X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[CAT_COLS + RATE_COLS].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    return X


def predict_proba(model, df: pd.DataFrame, batch: int = 500_000) -> np.ndarray:
    return np.concatenate([model.predict_proba(_X(df.iloc[i:i + batch]))[:, 1]
                           for i in range(0, len(df), batch)])


def add_rate_features(df: pd.DataFrame, base_rate: float) -> pd.DataFrame:
    for name, keys, start, end in RATE_FEATURES:
        df[name] = rolling_rate(df, df["untimely"], keys, start, end, base_rate, PRIOR_STRENGTH)
    return df


def fit_catboost(df: pd.DataFrame, iterations: int | None = None) -> CatBoostClassifier:
    params = dict(learning_rate=0.08, depth=6, loss_function="Logloss", random_seed=0,
                  verbose=0, thread_count=-1)
    X, y = _X(df), df["untimely"]
    if iterations is not None:
        return CatBoostClassifier(iterations=iterations, **params).fit(X, y, cat_features=CAT_COLS)
    n_val = int(len(df) * 0.1)
    model = CatBoostClassifier(iterations=2000, od_type="Iter", od_wait=100, **params)
    return model.fit(X.iloc[:-n_val], y.iloc[:-n_val], cat_features=CAT_COLS,
                     eval_set=(X.iloc[-n_val:], y.iloc[-n_val:]), use_best_model=True)


def recall_at(y: np.ndarray, p: np.ndarray, frac: float) -> float:
    top = np.argsort(-p)[: max(1, int(len(p) * frac))]
    return float(y[top].sum() / y.sum())


def precision_at(y: np.ndarray, p: np.ndarray, frac: float) -> float:
    top = np.argsort(-p)[: max(1, int(len(p) * frac))]
    return float(y[top].mean())


def scores(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "n": int(len(y)), "untimely": int(y.sum()), "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "recall_top_1pct": recall_at(y, p, 0.01), "precision_top_1pct": precision_at(y, p, 0.01),
        "recall_top_5pct": recall_at(y, p, 0.05), "precision_top_5pct": precision_at(y, p, 0.05),
        "brier": float(brier_score_loss(y, p)),
    }


def calibration_table(y, p, bins=8) -> list[dict]:
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False).astype(float)
    top = d["bin"] == bins - 1
    d.loc[top, "bin"] = bins - 1 + pd.qcut(d.loc[top, "p"].rank(method="first"), 4, labels=False) / 4
    g = d.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), actual_rate=("y", "mean"))
    return g.reset_index(drop=True).to_dict("records")


def train() -> dict:
    df = load_labeled()
    base_rate = float(df["untimely"].mean())
    df = add_rate_features(df, base_rate).sort_values("Date received", kind="stable").reset_index(drop=True)
    full = df
    df = final_outcomes_only(df[df["Date received"] >= CURRENT_TAXONOMY_START])
    cut = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:cut], df.iloc[cut:]
    fit_rows = train_df.sample(frac=TRAIN_FRACTION, random_state=0).sort_index()
    print(f"train period {len(train_df):,} complaints (fit on {len(fit_rows):,}); test {len(test_df):,}", flush=True)

    model = fit_catboost(fit_rows)
    p = predict_proba(model, test_df)
    y = test_df["untimely"].to_numpy()

    company = test_df["Company"].astype(str)
    no_placeholder = (company != PLACEHOLDER_COMPANY).to_numpy()
    hard = no_placeholder & ~company.isin(CREDIT_BUREAUS).to_numpy()
    unseen = ~company.isin(set(fit_rows["Company"].astype(str))).to_numpy()
    metrics = {
        "data": "all complaints in data/complaints/ (rates from every complaint; "
                f"CatBoost fit on a {TRAIN_FRACTION:.0%} random share of the training period)",
        "train_period": [str(train_df["Date received"].min().date()), str(train_df["Date received"].max().date())],
        "test_period": [str(test_df["Date received"].min().date()), str(test_df["Date received"].max().date())],
        "n_train_period": len(train_df), "n_fit": len(fit_rows), "untimely_fit": int(fit_rows["untimely"].sum()),
        "headline": "without_placeholder_and_credit_bureaus",
        "all_test": scores(y, p),
        "without_placeholder_company": scores(y[no_placeholder], p[no_placeholder]),
        "without_placeholder_and_credit_bureaus": scores(y[hard], p[hard]),
        "companies_unseen_in_training": {
            "n": int(unseen.sum()), "actual_rate": float(y[unseen].mean()) if unseen.any() else None,
            "mean_predicted": float(p[unseen].mean()) if unseen.any() else None},
        "calibration": calibration_table(y[no_placeholder], p[no_placeholder]),
    }
    metrics["end_to_end"] = end_to_end_check(model, train_df, test_df, base_rate)
    print(json.dumps(metrics["end_to_end"], indent=2), flush=True)

    final = fit_catboost(df.sample(frac=TRAIN_FRACTION, random_state=1).sort_index(),
                         iterations=model.get_best_iteration() + 1)
    bundle = {
        "model": final,
        "rate_tables": rate_tables(full, base_rate),
        "base_rate": base_rate,
        "rates_as_of": str(full["Date received"].max().date()),
    }
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    write_reports(df)
    return metrics


def rate_tables(df: pd.DataFrame, base_rate: float) -> dict:
    return {name: latest_rate_table(df, df["untimely"], keys, start, end, base_rate, name, PRIOR_STRENGTH)
            for name, keys, start, end in RATE_FEATURES}


def end_to_end_check(model, train_df: pd.DataFrame, test_df: pd.DataFrame, base_rate: float) -> dict:
    bundle = {"model": model, "rate_tables": rate_tables(train_df, base_rate), "base_rate": base_rate}
    sub = test_df[test_df["Company"].astype(str) != PLACEHOLDER_COMPANY]
    sub = sub.sample(n=min(END_TO_END_N, len(sub)), random_state=0).reset_index(drop=True)
    routes = sub[rp.LEVELS].astype(str)

    last = train_df["Date received"].max()
    hist = train_df[train_df["Date received"] > last - pd.DateOffset(months=rp.DEFAULT_WINDOW_MONTHS)]
    routing = rp.fit_counts(hist)
    top = {}
    for key in routes.drop_duplicates().itertuples(index=False, name=None):
        dist = rp.company_distribution(routing, key, rp.DEFAULT_STRENGTH).head(5)
        top[key] = dist / dist.sum()

    true_p = score_frame(sub.assign(**{c: sub[c].astype(str) for c in CAT_COLS}), bundle)
    rows = []
    for i, key in enumerate(routes.itertuples(index=False, name=None)):
        for company, w in top[key].items():
            rows.append((i, company, w))
    alt = pd.DataFrame(rows, columns=["row", "Company", "w"])
    alt_records = sub.drop(columns=["Company"]).iloc[alt["row"]].reset_index(drop=True)
    alt_records = alt_records.assign(Company=alt["Company"].to_numpy())
    alt_records = alt_records.assign(**{c: alt_records[c].astype(str) for c in CAT_COLS})
    alt["p"] = score_frame(alt_records, bundle)
    routed_p = (alt["p"] * alt["w"]).groupby(alt["row"]).sum().to_numpy()
    routed_right = np.array([top[k].index[0] == c for k, c in
                             zip(routes.itertuples(index=False, name=None), sub["Company"].astype(str))])

    y = sub["untimely"].to_numpy()
    outside = (sub["Product"].astype(str) != CREDIT_REPORTING).to_numpy()
    return {
        "n": int(len(sub)),
        "note": "No company named (worst case): the company is predicted from the true product and issue.",
        "routing_top1_accuracy": float(routed_right.mean()),
        "true_company": scores(y, true_p),
        "predicted_company": scores(y, routed_p),
        "outside_credit_reporting": {
            "n": int(outside.sum()),
            "true_company": scores(y[outside], true_p[outside]),
            "predicted_company": scores(y[outside], routed_p[outside]),
        },
    }


def write_reports(df: pd.DataFrame) -> None:
    g = df.groupby("Company")["untimely"].agg(complaints="size", untimely="sum", untimely_rate="mean")
    g[g["complaints"] >= 50].sort_values("untimely", ascending=False).head(25).to_csv(
        REPORTS_DIR / "untimely_by_company.csv")
    q = df["Date received"].dt.to_period("Q").dt.to_timestamp().rename("quarter")
    df.groupby(q)["untimely"].agg(complaints="size", untimely_rate="mean").to_csv(
        REPORTS_DIR / "untimely_by_quarter.csv")


_DEFAULTS = {"Sub-product": "Not specified", "Issue": "Not specified", "Sub-issue": "Not specified",
             "Company": "Unknown", "State": "Unknown", "Submitted via": "Web", "Tags": "None"}


def _with_rates(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    df = df.drop(columns=[c for c in RATE_COLS if c in df]).reset_index(drop=True)
    for col, default in _DEFAULTS.items():
        df[col] = df[col].fillna(default) if col in df else default
    df["Product"] = df["Product"].replace(PRODUCT_RENAMES)
    for name, keys, _, _ in RATE_FEATURES:
        table = bundle["rate_tables"][name].rename(columns={"n": f"{name}_n"})
        table = table.assign(**{k: table[k].astype(str) for k in keys})
        df = df.merge(table, on=keys, how="left")
        df[name] = df[name].fillna(bundle["base_rate"])
        df[f"{name}_n"] = df[f"{name}_n"].fillna(0).astype(int)
    return df


def score_frame(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    return predict_proba(bundle["model"], _with_rates(df, bundle))


def predict(records: list[dict], bundle=None) -> list[dict]:
    bundle = bundle or joblib.load(MODEL_PATH)
    df = _with_rates(pd.DataFrame(records), bundle)
    p = predict_proba(bundle["model"], df)
    recent = f"company_untimely_120_{LABEL_LAG_DAYS}"
    return [{
        "untimely_probability": float(pi),
        "timely_probability": float(1 - pi),
        "risk_vs_average": float(pi / bundle["base_rate"]),
        "company_recent_untimely_rate": float(row[recent]),
        "company_recent_complaints": int(row[f"{recent}_n"]),
        "company_known": bool(row[f"{recent}_n"] > 0),
        "rates_as_of": bundle["rates_as_of"],
    } for pi, (_, row) in zip(p, df.iterrows())]


if __name__ == "__main__":
    m = train()
    print(json.dumps({k: v for k, v in m.items() if k != "calibration"}, indent=2))
