import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    MODELS_DIR,
    PRODUCT_RENAMES,
    REPORTS_DIR,
    RESPONSE_TO_SENTIMENT,
    canonicalize,
    load_sample,
)

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

LEVELS = ["Product", "Sub-product", "Issue", "Sub-issue"]
PLACEHOLDERS = {"Not specified", "I do not know"}
MIN_COMBO_COUNT = 5
HEADS = {"product": ["Product"], "sub_product": ["Product", "Sub-product"],
         "issue": ["Product", "Issue"], "sub_issue": ["Product", "Issue", "Sub-issue"]}
SEP = " || "
MIN_LABEL_COUNT = 5
GRID = [{"hidden": 512, "dropout": 0.3}, {"hidden": 1024, "dropout": 0.3}, {"hidden": 1024, "dropout": 0.5}]
MAX_EPOCHS, PATIENCE, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, INPUT_DROPOUT = 40, 3, 512, 1e-3, 1e-4, 0.1
TEMPERATURES = np.round(np.arange(0.5, 3.001, 0.05), 2)
COMPANY_PRIOR_WEIGHTS = [0.0, 0.25, 0.5, 1.0]
PRIOR_TUNE_N = 4000
CREDIT_REPORTING = "Credit reporting or other personal consumer reports"
SEED = 0

TRIAGE_PATH = MODELS_DIR / "issue_triage_index.joblib"
METRICS_PATH = REPORTS_DIR / "issue_metrics.json"

_encoder = None


def get_encoder(name: str = EMBEDDING_MODEL):
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(name, device="cpu")
    return _encoder


def _embed(index: dict, texts: list[str]) -> np.ndarray:
    return get_encoder(index["model_name"]).encode([QUERY_PREFIX + t for t in texts], normalize_embeddings=True)


def _labels(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    s = df[cols[0]].astype(str)
    for c in cols[1:]:
        s = s + SEP + df[c].astype(str)
    return s.to_numpy()


def _vocab(df: pd.DataFrame) -> dict:
    vocab = {}
    for h, cols in HEADS.items():
        counts = pd.Series(_labels(df, cols)).value_counts()
        vocab[h] = np.array(sorted(counts[counts >= MIN_LABEL_COUNT].index))
    parent = {}
    for h in ["sub_product", "issue"]:
        parent[h] = _lookup(vocab["product"], np.array([x.split(SEP)[0] for x in vocab[h]]))
    parent["sub_issue"] = _lookup(vocab["issue"], np.array([SEP.join(x.split(SEP)[:2]) for x in vocab["sub_issue"]]))
    return {"vocab": vocab, "parent": parent}


def _lookup(classes: np.ndarray, values: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(classes, values), 0, len(classes) - 1)
    return np.where(classes[i] == values, i, -1)


def _targets(df: pd.DataFrame, vocab: dict) -> dict:
    return {h: _lookup(vocab[h], _labels(df, cols)) for h, cols in HEADS.items()}


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _train_net(X, Y, sizes, cfg, epochs=None, X_val=None, Y_val=None) -> tuple[dict, int, float]:
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    dev = _device()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Dropout(INPUT_DROPOUT), nn.Linear(X.shape[1], cfg["hidden"]), nn.ReLU(),
                                      nn.Dropout(cfg["dropout"]))
            self.heads = nn.ModuleDict({h: nn.Linear(cfg["hidden"], n) for h, n in sizes.items()})

        def forward(self, x):
            z = self.body(x)
            return {h: m(z) for h, m in self.heads.items()}

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss(ignore_index=-1, reduction="sum")
    to_t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)  # noqa: E731
    Xt, Yt = to_t(X, torch.float32), {h: to_t(y, torch.long) for h, y in Y.items()}
    if X_val is not None:
        Xv, Yv = to_t(X_val, torch.float32), {h: to_t(y, torch.long) for h, y in Y_val.items()}
    g = torch.Generator().manual_seed(SEED)

    def export():
        lin = net.body[1]
        return {"W1": lin.weight.detach().cpu().numpy().T.copy(), "b1": lin.bias.detach().cpu().numpy().copy(),
                "heads": {h: (m.weight.detach().cpu().numpy().T.copy(), m.bias.detach().cpu().numpy().copy())
                          for h, m in net.heads.items()}}

    best, best_epoch, bad, best_w = np.inf, 0, 0, None
    for epoch in range(1, (epochs or MAX_EPOCHS) + 1):
        net.train()
        perm = torch.randperm(len(X), generator=g).to(dev)
        for i in range(0, len(X), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            out = net(Xt[b])
            loss = sum(ce(out[h], Yt[h][b]) for h in sizes) / len(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if X_val is None:
            continue
        net.eval()
        with torch.no_grad():
            out = net(Xv)
            val = sum(float(ce(out[h], Yv[h])) / max(int((Yv[h] >= 0).sum()), 1) for h in ["product", "issue"])
        print(f"  {cfg} epoch {epoch}: tune log loss (product + issue) {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_epoch, bad, best_w = val, epoch, 0, export()
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return (best_w if X_val is not None else export()), (best_epoch or epochs), best


def _logits(net: dict, q: np.ndarray) -> dict:
    h = np.maximum(q.astype(np.float32) @ net["W1"] + net["b1"], 0)
    return {k: h @ W + b for k, (W, b) in net["heads"].items()}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _within(logits: np.ndarray, parent: np.ndarray, parent_idx: np.ndarray) -> np.ndarray:
    masked = np.where(parent[None, :] == parent_idx[:, None], logits, -np.inf)
    ok = np.isfinite(masked).any(axis=1)
    masked[~ok] = logits[~ok]
    return _softmax(masked)


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    keep = y >= 0
    lg, yy = logits[keep], y[keep]
    def nll(t):
        z = lg / t
        z = z - z.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(yy)), yy]))
    return float(min(TEMPERATURES, key=nll))


def product_proba(index: dict, logits: dict, priors=None) -> np.ndarray:
    pp = _softmax(logits["product"] / index["temperature"]["product"])
    w = index.get("company_prior_weight", 0.0)
    for i, prior in enumerate(priors or []):
        if prior and w:
            pp[i] *= np.array([prior.get(p, 1e-9) for p in index["products"]]) ** w
            pp[i] /= pp[i].sum()
    return pp


def _score(index: dict, q: np.ndarray, df: pd.DataFrame, priors=None) -> dict:
    v, par, t = index["vocab"], index["parent"], index["temperature"]
    lg = _logits(index["net"], q)
    pp = product_proba(index, lg, priors)
    order = np.argsort(-pp, axis=1)
    y_p = _lookup(v["product"], df["Product"].astype(str).to_numpy())
    y_i = _lookup(v["issue"], _labels(df, HEADS["issue"]))
    pi = _within(lg["issue"] / t["issue"], par["issue"], order[:, 0])
    pi_given = _within(lg["issue"] / t["issue"], par["issue"], np.where(y_p >= 0, y_p, order[:, 0]))
    top_i = np.argsort(-pi, axis=1)[:, :3]
    conf = pp[np.arange(len(pp)), order[:, 0]]
    right = order[:, 0] == y_p
    return {
        "n": int(len(df)),
        "product_top1": float(right.mean()),
        "product_top3": float((order[:, :3] == y_p[:, None]).any(axis=1).mean()),
        "issue_top1": float((top_i[:, 0] == y_i).mean()),
        "issue_top3": float((top_i == y_i[:, None]).any(axis=1).mean()),
        "issue_top1_when_product_given": float((pi_given.argmax(axis=1) == y_i).mean()),
        "mean_product_confidence": float(conf.mean()),
        "_right": right, "_conf": conf,
    }


def _company_priors(index: dict, texts: list[str], start: str) -> list:
    import routing_pipeline as rp
    bundle = rp.as_of(start)
    return [rp.product_prior(bundle, index["products"], named) if (named := rp.detect_companies(t, bundle["aliases"]))
            else None for t in texts]


def train_triage(combos: pd.DataFrame) -> tuple[dict, dict]:
    import build_text_training as btt
    if not btt.TRAIN_PATH.exists():
        raise FileNotFoundError(f"{btt.TRAIN_PATH} not found. Run `python pipelines/build_text_training.py` first.")
    df = pd.read_parquet(btt.TRAIN_PATH)
    X = np.load(btt.EMB_PATH)
    is_train = (df["split"] == "train").to_numpy()
    tr, tu = df[is_train].reset_index(drop=True), df[~is_train].reset_index(drop=True)
    print(f"Training on {len(tr):,} real narratives, tuning on {len(tu):,}", flush=True)

    lab = _vocab(tr)
    sizes = {h: len(c) for h, c in lab["vocab"].items()}
    Y_tr, Y_tu = _targets(tr, lab["vocab"]), _targets(tu, lab["vocab"])
    runs = []
    for cfg in GRID:
        w, epochs, loss = _train_net(X[is_train], Y_tr, sizes, cfg, X_val=X[~is_train], Y_val=Y_tu)
        runs.append({**cfg, "epochs": epochs, "tune_log_loss_product_plus_issue": loss, "_w": w})
    best = min(runs, key=lambda r: r["tune_log_loss_product_plus_issue"])
    cfg = {"hidden": best["hidden"], "dropout": best["dropout"]}

    index = {**lab, "products": lab["vocab"]["product"], "net": best["_w"], "model_name": EMBEDDING_MODEL}
    lg = _logits(index["net"], X[~is_train])
    index["temperature"] = {h: _fit_temperature(lg[h], Y_tu[h]) for h in HEADS}
    sub = np.random.default_rng(SEED).permutation(len(tu))[:PRIOR_TUNE_N]
    priors = _company_priors(index, tu["text"].iloc[sub].tolist(), btt.TUNE_START)
    prior_grid = []
    for wgt in COMPANY_PRIOR_WEIGHTS:
        index["company_prior_weight"] = wgt
        s = _score(index, X[~is_train][sub], tu.iloc[sub], priors)
        prior_grid.append({"weight": wgt, "product_top1": s["product_top1"]})
    index["company_prior_weight"] = max(prior_grid, key=lambda r: (r["product_top1"], -r["weight"]))["weight"]
    tune = {k: v for k, v in _score(index, X[~is_train], tu).items() if not k.startswith("_")}
    outside = (tu["Product"].astype(str) != CREDIT_REPORTING).to_numpy()
    tune_outside = {k: v for k, v in _score(index, X[~is_train][outside], tu[outside]).items() if not k.startswith("_")}

    lab = _vocab(df)
    sizes = {h: len(c) for h, c in lab["vocab"].items()}
    w, _, _ = _train_net(X, _targets(df, lab["vocab"]), sizes, cfg, epochs=best["epochs"])
    index.update({**lab, "products": lab["vocab"]["product"], "net": w})

    combos = combos[combos["Product"].isin(index["products"])].reset_index(drop=True)
    index["combos"] = combos
    index["combo_idx"] = {h: _lookup(index["vocab"][h], _labels(combos, cols)) for h, cols in HEADS.items()}

    metrics = {
        "model": f"{EMBEDDING_MODEL} embeddings -> neural network (1 hidden layer, 4 heads)",
        "training_data": "real CFPB complaint narratives (archived public copy, CC0)",
        "n_train": int(len(tr)), "n_tune": int(len(tu)), "n_final_fit": int(len(df)),
        "periods": {"train": [btt.TAXONOMY_START, btt.TUNE_START], "tune": [btt.TUNE_START, btt.REAL_EVAL_START]},
        "labels": sizes,
        "grid": [{k: v for k, v in r.items() if k != "_w"} for r in runs],
        "chosen": {**cfg, "epochs": best["epochs"]},
        "temperature": index["temperature"],
        "company_prior_grid": prior_grid, "company_prior_weight": index["company_prior_weight"],
        "tune_period": tune, "tune_period_outside_credit_reporting": tune_outside,
        "test": "reports/real_eval_metrics.json (real complaints from 2022-07-01 on)",
    }
    return index, metrics


def predict_text(texts: list[str], products: list[str | None] | None = None, k: int = 3, index=None,
                 product_priors: list[dict | None] | None = None, embeddings: np.ndarray | None = None) -> list[dict]:
    index = index or joblib.load(TRIAGE_PATH)
    v, par, t = index["vocab"], index["parent"], index["temperature"]
    products_all = index["products"]
    lg = _logits(index["net"], _embed(index, texts) if embeddings is None else embeddings)
    pp = product_proba(index, lg, product_priors)
    combos, cidx = index["combos"], index["combo_idx"]
    out = []
    for qi in range(len(texts)):
        given = PRODUCT_RENAMES.get(products[qi], products[qi]) if products and products[qi] else None
        order = np.argsort(-pp[qi])
        chosen = given if given in set(products_all) else products_all[order[0]]
        pid = np.array([int(np.searchsorted(products_all, chosen))])
        p_sp = _within(lg["sub_product"][qi:qi + 1] / t["sub_product"], par["sub_product"], pid)[0]
        p_is = _within(lg["issue"][qi:qi + 1] / t["issue"], par["issue"], pid)[0]
        si_logits = lg["sub_issue"][qi] / t["sub_issue"]

        def sub_issue_dist(issue_idx):
            return _within(si_logits[None, :], par["sub_issue"], np.array([issue_idx]))[0]

        def top(p, head, n):
            j = np.argsort(-p)[:n]
            return [(v[head][x].split(SEP)[-1], float(p[x]), x) for x in j if p[x] > 0]

        issues = []
        for name, prob, x in top(p_is, "issue", k):
            si = sub_issue_dist(x)
            best = v["sub_issue"][int(si.argmax())].split(SEP)[-1] if (par["sub_issue"] == x).any() else None
            issues.append({"issue": name, "probability": prob,
                           "matched_sub_issue": None if best in PLACEHOLDERS else best})

        m = (combos["Product"] == chosen).to_numpy()
        sp_i, is_i, si_i = cidx["sub_product"][m], cidx["issue"][m], cidx["sub_issue"][m]
        p_route = np.where(sp_i >= 0, p_sp[sp_i], 1e-6) * np.where(is_i >= 0, p_is[is_i], 1e-6)
        si_p = np.full(m.sum(), 1e-4)
        for x in np.unique(is_i[(is_i >= 0) & (si_i >= 0)]):
            sel = (is_i == x) & (si_i >= 0)
            si_p[sel] = sub_issue_dist(x)[si_i[sel]]
        p_route = p_route * si_p
        p_route = p_route / p_route.sum() if p_route.sum() > 0 else p_route
        routes = combos[m].assign(p=p_route).sort_values("p", ascending=False).head(10)
        out.append({
            "products": [{"product": products_all[j], "probability": float(pp[qi, j])} for j in order[:k]],
            "product": chosen,
            "product_given": given is not None,
            "sub_products": [{"sub_product": n, "probability": p} for n, p, _ in top(p_sp, "sub_product", k)],
            "issues": issues,
            "routes": [{**{c: r[c] for c in LEVELS}, "probability": float(r["p"])} for _, r in routes.iterrows()],
        })
    return out


MAX_SEGMENTS = 12


def _segments(text: str) -> list[str]:
    import re
    parts = [x.strip() for x in re.split(r"(?<=[.!?;])\s+|\n+", text) if x.strip()]
    if len(parts) < 2:
        parts = [x.strip() for x in re.split(r"(?<=,)\s+", text) if x.strip()]
    if len(parts) < 2:
        words = text.split()
        parts = [" ".join(words[i:i + 6]) for i in range(0, len(words), 6)]
    while len(parts) > MAX_SEGMENTS:
        i = min(range(len(parts) - 1), key=lambda j: len(parts[j]) + len(parts[j + 1]))
        parts[i:i + 2] = [parts[i] + " " + parts[i + 1]]
    return parts


def explain(text: str, product: str, issue: str, index=None, embedding: np.ndarray | None = None) -> dict:
    index = index or joblib.load(TRIAGE_PATH)
    segs = _segments(text)
    if len(segs) < 2:
        return {"product": product, "issue": issue, "segments": [{"text": text, "product_effect": 0.0, "issue_effect": 0.0}]}
    variants = [" ".join(segs[:i] + segs[i + 1:]) for i in range(len(segs))]
    q_var = _embed(index, variants)
    q = np.vstack([_embed(index, [text]) if embedding is None else embedding[None, :], q_var])
    lg = _logits(index["net"], q)
    pp = _softmax(lg["product"] / index["temperature"]["product"])
    pid = int(np.searchsorted(index["products"], product))
    pid = pid if pid < len(index["products"]) and index["products"][pid] == product else int(pp[0].argmax())
    pi = _within(lg["issue"] / index["temperature"]["issue"], index["parent"]["issue"], np.full(len(q), pid))
    iid = _lookup(index["vocab"]["issue"], np.array([index["products"][pid] + SEP + issue]))[0]
    p_prod, p_issue = pp[:, pid], (pi[:, iid] if iid >= 0 else np.zeros(len(q)))
    return {"product": product, "issue": issue,
            "product_probability": float(p_prod[0]), "issue_probability": float(p_issue[0]),
            "segments": [{"text": seg, "product_effect": float(p_prod[0] - p_prod[i + 1]),
                          "issue_effect": float(p_issue[0] - p_issue[i + 1])} for i, seg in enumerate(segs)]}


def issue_analytics(df: pd.DataFrame) -> None:
    df = df.copy()
    df["relief"] = df["Company response to consumer"].map(RESPONSE_TO_SENTIMENT).eq("positive")
    df["closed"] = df["Company response to consumer"].isin(RESPONSE_TO_SENTIMENT)
    df["timely"] = df["Timely response?"].eq("Yes")
    df["days_to_company"] = (df["Date sent to company"] - df["Date received"]).dt.days

    end = df["Date received"].max()
    last12 = df["Date received"] > end - pd.DateOffset(months=12)
    prev12 = (df["Date received"] <= end - pd.DateOffset(months=12)) & (
        df["Date received"] > end - pd.DateOffset(months=24))

    g = df.groupby("Issue")
    summary = pd.DataFrame({
        "complaints": g.size(),
        "top_product": g["Product"].agg(lambda s: s.value_counts().idxmax()),
        "top_company": g["Company"].agg(lambda s: s.value_counts().idxmax()),
        "relief_rate": df[df["closed"]].groupby("Issue")["relief"].mean(),
        "timely_rate": g["timely"].mean(),
        "median_days_to_company": g["days_to_company"].median(),
        "last_12m": df[last12].groupby("Issue").size(),
        "prior_12m": df[prev12].groupby("Issue").size(),
    }).fillna({"last_12m": 0, "prior_12m": 0})
    summary["share"] = summary["complaints"] / summary["complaints"].sum()
    summary["growth_12m"] = np.where(
        summary["prior_12m"] >= 30,
        summary["last_12m"] / summary["prior_12m"].replace(0, np.nan) - 1,
        np.nan)
    summary.sort_values("complaints", ascending=False).to_csv(REPORTS_DIR / "issue_summary.csv")

    top = summary.sort_values("complaints", ascending=False).head(10).index
    (
        df[df["Issue"].isin(top)]
        .groupby([df["Date received"].dt.to_period("M").dt.to_timestamp(), "Issue"])
        .size().rename("complaints").reset_index()
        .to_csv(REPORTS_DIR / "issue_monthly_trend.csv", index=False)
    )


def run() -> dict:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    df = canonicalize(load_sample())
    issue_analytics(df)

    combos = df.groupby(LEVELS, observed=True).size().rename("n").reset_index()
    combos = combos[combos["n"] >= MIN_COMBO_COUNT].astype({c: str for c in LEVELS}).reset_index(drop=True)
    index, metrics = train_triage(combos)
    joblib.dump(index, TRIAGE_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
