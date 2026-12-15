import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, REPORTS_DIR, load_full

LEVELS = ["Product", "Sub-product", "Issue", "Sub-issue"]
STRENGTHS = [2, 5, 20, 50]
WINDOWS_MONTHS = [12, 24, 48, None]
TOP_PER_KEY = 40
MIN_AUTO_ALIAS_COUNT = 1000
DEFAULT_WINDOW_MONTHS, DEFAULT_STRENGTH = 12, 20
CREDIT_REPORTING = "Credit reporting or other personal consumer reports"

MODEL_PATH = MODELS_DIR / "routing_model.joblib"
METRICS_PATH = REPORTS_DIR / "routing_metrics.json"

ALIASES = {
    "transunion": "TRANSUNION INTERMEDIATE HOLDINGS, INC.", "trans union": "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
    "equifax": "EQUIFAX, INC.", "experian": "Experian Information Solutions Inc.",
    "capital one": "CAPITAL ONE FINANCIAL CORPORATION", "capitalone": "CAPITAL ONE FINANCIAL CORPORATION",
    "jpmorgan": "JPMORGAN CHASE & CO.", "jp morgan": "JPMORGAN CHASE & CO.", "Chase": "JPMORGAN CHASE & CO.",
    "wells fargo": "WELLS FARGO & COMPANY",
    "bank of america": "BANK OF AMERICA, NATIONAL ASSOCIATION", "bofa": "BANK OF AMERICA, NATIONAL ASSOCIATION",
    "lexisnexis": "LEXISNEXIS", "lexis nexis": "LEXISNEXIS",
    "cash app": "Block, Inc.", "cashapp": "Block, Inc.", "Square": "Block, Inc.",
    "citibank": "CITIBANK, N.A.", "Citi": "CITIBANK, N.A.", "citicard": "CITIBANK, N.A.",
    "resurgent": "Resurgent Capital Services L.P.", "lvnv": "Resurgent Capital Services L.P.",
    "midland credit": "ENCORE CAPITAL GROUP INC.", "midland funding": "ENCORE CAPITAL GROUP INC.",
    "portfolio recovery": "Portfolio Recovery Associates, LLC",
    "synchrony": "SYNCHRONY FINANCIAL", "navy federal": "NAVY FEDERAL CREDIT UNION",
    "american express": "AMERICAN EXPRESS COMPANY", "amex": "AMERICAN EXPRESS COMPANY",
    "comenity": "Bread Financial Holdings, Inc.", "bread financial": "Bread Financial Holdings, Inc.",
    "paypal": "Paypal Holdings, Inc", "venmo": "Paypal Holdings, Inc",
    "mohela": "MOHELA", "Chime": "Chime Financial Inc",
    "Discover": "DISCOVER BANK", "discover card": "DISCOVER BANK", "discover bank": "DISCOVER BANK",
    "us bank": "U.S. BANCORP", "u.s. bank": "U.S. BANCORP", "nelnet": "Nelnet, Inc.",
    "Ally": "ALLY FINANCIAL INC.", "goldman sachs": "GOLDMAN SACHS BANK USA", "apple card": "GOLDMAN SACHS BANK USA",
    "td bank": "TD BANK US HOLDING COMPANY", "ic system": "I.C. System, Inc.", "i.c. system": "I.C. System, Inc.",
    "truist": "TRUIST FINANCIAL CORPORATION", "Affirm": "Affirm Holdings, Inc",
    "santander": "SANTANDER HOLDINGS USA, INC.", "barclays": "BARCLAYS BANK DELAWARE",
    "transworld": "TRANSWORLD SYSTEMS INC", "shellpoint": "Shellpoint Partners, LLC",
    "onemain": "OneMain Finance Corporation", "one main": "OneMain Finance Corporation",
    "pnc": "PNC Bank N.A.", "credit acceptance": "CREDIT ACCEPTANCE CORPORATION",
    "westlake": "Westlake Services, LLC", "edfinancial": "EdFinancial Services",
    "usaa": "UNITED SERVICES AUTOMOBILE ASSOCIATION", "mr. cooper": "Mr. Cooper Group Inc.",
    "mr cooper": "Mr. Cooper Group Inc.", "sofi": "SOFI TECHNOLOGIES, INC.", "exeter": "Exeter Finance, LLC.",
    "fifth third": "FIFTH THIRD FINANCIAL CORPORATION", "toyota financial": "TOYOTA MOTOR CREDIT CORPORATION",
    "navient": "Navient Solutions, LLC.", "freedom mortgage": "Freedom Mortgage Company",
    "gm financial": "General Motors Financial Company, Inc.", "hyundai capital": "HYUNDAI CAPITAL AMERICA",
    "rocket mortgage": "Rocket Mortgage, LLC", "quicken loans": "Rocket Mortgage, LLC",
    "robinhood": "ROBINHOOD MARKETS INC.", "coinbase": "Coinbase, Inc.", "ocwen": "Ocwen Financial Corporation",
    "m&t bank": "M&T BANK CORPORATION", "huntington": "HUNTINGTON NATIONAL BANK, THE",
    "Citizens Bank": "CITIZENS FINANCIAL GROUP, INC.", "bmo": "BMO BANK NATIONAL ASSOCIATION",
    "kikoff": "Kikoff Inc.", "trueaccord": "TrueAccord Corp.", "maximus": "Maximus Federal Services, Inc.",
}
_SUFFIXES = r"\b(inc|llc|l\.?l\.?c|corp|corporation|company|co|n\.?a|national association|holdings?|group|ltd|l\.?p|plc|pllc|the|usa|us|financial services|services|bank)\b\.?"


def _core_name(company: str) -> str:
    name = company.lower().replace("&", " and ").replace(",", " ")
    name = re.sub(_SUFFIXES, " ", name)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 .']", " ", name)).strip(" .")


def build_alias_table(df: pd.DataFrame) -> list[tuple[str, str, bool]]:
    known = set(df["Company"].astype(str).unique())
    table = {a: (c, a != a.lower()) for a, c in ALIASES.items() if c in known}
    counts = df["Company"].astype(str).value_counts()
    for company in counts[counts >= MIN_AUTO_ALIAS_COUNT].index:
        core = _core_name(company)
        if len(core.split()) >= 2 and len(core) >= 10 and core not in table:
            table[core] = (company, False)
    return sorted(((a, c, cs) for a, (c, cs) in table.items()), key=lambda t: -len(t[0]))


def detect_companies(text: str, aliases: list) -> list[str]:
    found = []
    for alias, company, case_sensitive in aliases:
        flags = 0 if case_sensitive else re.IGNORECASE
        m = re.search(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", text, flags)
        if m and company not in [c for c, _ in found]:
            found.append((company, m.start()))
    return [c for c, _ in sorted(found, key=lambda t: t[1])]


def fit_counts(df: pd.DataFrame) -> dict:
    tables = {}
    for depth in range(1, len(LEVELS) + 1):
        keys = LEVELS[:depth]
        g = df.groupby(keys + ["Company"], observed=True).size().rename("count").reset_index()
        g = g[g["count"] > 0].astype({c: str for c in keys + ["Company"]})
        g = g.sort_values("count", ascending=False).groupby(keys).head(TOP_PER_KEY)
        as_tuple = lambda k: tuple(map(str, k)) if isinstance(k, tuple) else (str(k),)  # noqa: E731
        totals = {as_tuple(k): int(v) for k, v in df.groupby(keys, observed=True).size().items() if v}
        tables[depth] = {as_tuple(k): (grp.set_index("Company")["count"], totals[as_tuple(k)])
                         for k, grp in g.groupby(keys)}
    overall = df["Company"].astype(str).value_counts().head(TOP_PER_KEY)
    return {"tables": tables, "overall": (overall, len(df))}


def company_distribution(model: dict, route: tuple, strength: float) -> pd.Series:
    counts, n = model["overall"]
    p = counts / n
    for depth in range(1, len(LEVELS) + 1):
        hit = model["tables"][depth].get(tuple(route[:depth]))
        if hit is None:
            break
        counts, n = hit
        p = (counts.reindex(p.index.union(counts.index), fill_value=0)
             + strength * p.reindex(p.index.union(counts.index), fill_value=0)) / (n + strength)
    return p.sort_values(ascending=False)


def _accuracy(model, test: pd.DataFrame, strength, depth=len(LEVELS)) -> dict:
    counts = test.groupby(LEVELS[:depth] + ["Company"], observed=True).size()
    counts = counts[counts > 0]
    hits1 = hits3 = 0
    for key, grp in counts.groupby(level=list(range(depth))):
        key = tuple(map(str, key if isinstance(key, tuple) else (key,)))
        top = list(company_distribution(model, key + ("<none>",) * (len(LEVELS) - depth), strength).index[:3])
        by_company = grp.droplevel(list(range(depth)))
        by_company.index = by_company.index.astype(str)
        hits1 += int(by_company.get(top[0], 0)) if top else 0
        hits3 += int(by_company.reindex(top).fillna(0).sum())
    total = int(counts.sum())
    return {"top1": hits1 / total, "top3": hits3 / total}


def train() -> dict:
    df = load_full(LEVELS + ["Company"]).sort_values("Date received", kind="stable").reset_index(drop=True)
    cut = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:cut], df.iloc[cut:]
    end = train_df["Date received"].max()
    non_cr = test_df[test_df["Product"].astype(str) != CREDIT_REPORTING]

    results = []
    for months in WINDOWS_MONTHS:
        hist = train_df if months is None else train_df[train_df["Date received"] > end - pd.DateOffset(months=months)]
        model = fit_counts(hist)
        for strength in STRENGTHS:
            r = {"window_months": months, "strength": strength,
                 **{f"all_{k}": v for k, v in _accuracy(model, test_df, strength).items()},
                 **{f"non_credit_reporting_{k}": v for k, v in _accuracy(model, non_cr, strength).items()}}
            results.append(r)
            print(r, flush=True)
    best = max(results, key=lambda r: (r["non_credit_reporting_top3"], r["all_top3"]))

    months, strength = best["window_months"], best["strength"]
    hist = train_df if months is None else train_df[train_df["Date received"] > end - pd.DateOffset(months=months)]
    model = fit_counts(hist)
    baseline = {"all": _accuracy(model, test_df, strength, depth=1),
                "non_credit_reporting": _accuracy(model, non_cr, strength, depth=1)}
    metrics = {
        "test_period": [str(test_df["Date received"].min().date()), str(test_df["Date received"].max().date())],
        "n_test": len(test_df), "n_test_non_credit_reporting": len(non_cr),
        "chosen": best, "baseline_product_only": baseline, "grid": results,
        "note": "Accuracy with the complaint's true route; in the app the route is itself predicted from text.",
    }

    last = df["Date received"].max()
    final_hist = df if months is None else df[df["Date received"] > last - pd.DateOffset(months=months)]
    bundle = {"model": fit_counts(final_hist), "strength": strength, "aliases": build_alias_table(df),
              "window_months": months, "as_of": str(last.date())}
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def as_of(start: str, df: pd.DataFrame | None = None) -> dict:
    df = load_full(LEVELS + ["Company"]) if df is None else df
    before = df[df["Date received"] < start]
    window = before[before["Date received"] >= pd.Timestamp(start) - pd.DateOffset(months=DEFAULT_WINDOW_MONTHS)]
    strength = json.loads(METRICS_PATH.read_text())["chosen"]["strength"] if METRICS_PATH.exists() else DEFAULT_STRENGTH
    return {"model": fit_counts(window), "strength": strength, "aliases": build_alias_table(before)}


def product_prior(bundle: dict, products, companies: list[str]) -> dict | None:
    level = bundle["model"]["tables"][1]
    counts = {p: sum(float(level.get((p,), (pd.Series(dtype=float), 0))[0].get(c, 0)) for c in companies)
              for p in products}
    total = sum(counts.values())
    if total < 5:
        return None
    return {p: (counts[p] + 1) / (total + len(products)) for p in products}


def predict(text: str, routes: list[dict], k: int = 5, bundle=None) -> dict:
    bundle = bundle or joblib.load(MODEL_PATH)
    named = detect_companies(text, bundle["aliases"])
    if named:
        return {"source": "named_in_text", "named": named,
                "companies": [{"company": c, "probability": 1.0 / len(named)} for c in named]}
    total = sum(r["probability"] for r in routes) or 1.0
    mix = None
    for r in routes:
        p = company_distribution(bundle["model"], tuple(r[c] for c in LEVELS), bundle["strength"])
        p = p * (r["probability"] / total)
        mix = p if mix is None else mix.add(p, fill_value=0)
    mix = (mix / mix.sum()).sort_values(ascending=False).head(k)
    return {"source": "predicted_from_issue", "named": [],
            "companies": [{"company": c, "probability": float(v)} for c, v in mix.items()]}


if __name__ == "__main__":
    m = train()
    print(json.dumps({k: v for k, v in m.items() if k != "grid"}, indent=2))
