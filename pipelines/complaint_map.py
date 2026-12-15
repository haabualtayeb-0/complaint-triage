import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, RESPONSE_TO_SENTIMENT, iter_raw

SEARCH_PER_PRODUCT = 12_000
MAP_PER_PRODUCT = 2_000
DIMS = 256
NEIGHBORS = 10
SNIPPET_CHARS = 360
HOVER_CHARS = 110
SEED = 0
MAP_PATH = MODELS_DIR / "complaint_map.joblib"


def tidy(text: pd.Series) -> pd.Series:
    t = text.str.replace(r"\s+", " ", regex=True).str.strip()
    t = t.str.replace(r"\b(ca|wo|do|does|did|is|are|was|were|could|would|should|have|has|had) n't\b",
                      lambda m: {"ca": "can", "wo": "won"}.get(m.group(1), m.group(1)) + "'t", regex=True)
    t = t.str.replace(r" (n't|'s|'m|'re|'ve|'ll|'d)\b", r"\1", regex=True)
    t = t.str.replace(r" ([.,;:!?%)])", r"\1", regex=True).str.replace(r"([($]) ", r"\1", regex=True)
    return t


def _project(bundle: dict, X: np.ndarray) -> np.ndarray:
    Z = (X.astype(np.float32) - bundle["pca_mean"]) @ bundle["pca_components"].T
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def _place(sims: np.ndarray, xy: np.ndarray, k: int = NEIGHBORS) -> np.ndarray:
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    s = np.take_along_axis(sims, top, axis=1)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / 0.02)
    return np.einsum("nk,nkd->nd", w, xy[top]) / w.sum(axis=1, keepdims=True)


def build() -> dict:
    import build_text_training as btt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    df = pd.read_parquet(btt.TRAIN_PATH)
    emb = np.load(btt.EMB_PATH, mmap_mode="r")
    shuffled = df.sample(frac=1, random_state=SEED)
    pool_idx = shuffled.groupby("Product", observed=True).head(SEARCH_PER_PRODUCT).index.to_numpy()
    m = df.loc[pool_idx].reset_index(drop=True)
    X = np.asarray(emb[pool_idx], dtype=np.float32)
    on_map = np.zeros(len(m), bool)
    on_map[m.groupby("Product", observed=True).head(MAP_PER_PRODUCT).index.to_numpy()] = True
    print(f"Search pool {len(m):,} complaints, map {on_map.sum():,}", flush=True)

    ids = set(m["Complaint ID"])
    out = pd.concat([c[c["Complaint ID"].isin(ids)] for c in
                     iter_raw(["Complaint ID", "Company response to consumer", "Timely response?"])])
    m = m.merge(out, on="Complaint ID", how="left")
    m["relief"] = m["Company response to consumer"].map(RESPONSE_TO_SENTIMENT).eq("positive")
    m["timely"] = m["Timely response?"].eq("Yes")

    fit_rows = np.random.default_rng(SEED).permutation(len(X))[:30_000]
    pca = PCA(DIMS, random_state=SEED).fit(X[fit_rows])
    bundle = {"pca_mean": pca.mean_.astype(np.float32), "pca_components": pca.components_.astype(np.float32)}
    Z = _project(bundle, X)
    scale = 127 / float(np.abs(Z).max())
    bundle.update({"emb": np.round(Z * scale).astype(np.int8), "scale": scale})

    print(f"t-SNE on {on_map.sum():,} complaints ...", flush=True)
    xy_map = TSNE(n_components=2, metric="cosine", init="pca", perplexity=50,
                  random_state=SEED).fit_transform(X[on_map])
    xy_map = ((xy_map - xy_map.mean(axis=0)) / xy_map.std(axis=0)).astype(np.float32)
    xy = np.zeros((len(m), 2), np.float32)
    xy[on_map] = xy_map
    rest = np.flatnonzero(~on_map)
    for i in range(0, len(rest), 5000):
        chunk = rest[i:i + 5000]
        xy[chunk] = _place(Z[chunk] @ Z[on_map].T, xy_map)

    text = tidy(m["text"])
    bundle.update({
        "points": pd.DataFrame({
            "x": xy[:, 0], "y": xy[:, 1], "on_map": on_map,
            "product": m["Product"].astype(str), "issue": m["Issue"].astype(str), "company": m["Company"].astype(str),
            "date": pd.to_datetime(m["Date received"]).dt.strftime("%Y-%m-%d"),
            "response": m["Company response to consumer"].fillna("Unknown").astype(str),
            "relief": m["relief"], "timely": m["timely"],
            "text": np.where(text.str.len() > SNIPPET_CHARS, text.str.slice(0, SNIPPET_CHARS) + "…", text),
        }),
        "search_per_product": SEARCH_PER_PRODUCT, "map_per_product": MAP_PER_PRODUCT,
    })
    joblib.dump(bundle, MAP_PATH, compress=3)
    print(f"Saved {MAP_PATH}")
    return bundle


def locate(q: np.ndarray, bundle: dict, k: int = NEIGHBORS) -> dict:
    if "_emb" not in bundle:
        bundle["_emb"] = bundle["emb"].astype(np.float32) / bundle["scale"]
    z = _project(bundle, q[None, :])[0]
    sims = bundle["_emb"] @ z
    top = np.argsort(-sims)[:k]
    w = np.exp((sims[top] - sims[top].max()) / 0.02)
    pts = bundle["points"].iloc[top]
    similar = [{"x": float(r["x"]), "y": float(r["y"]), "product": r["product"], "issue": r["issue"],
                "company": r["company"], "date": r["date"], "response": r["response"],
                "relief": bool(r["relief"]), "timely": bool(r["timely"]), "text": r["text"],
                "similarity": float(s)}
               for (_, r), s in zip(pts.iterrows(), sims[top])]
    return {
        "x": float(np.average(pts["x"], weights=w)), "y": float(np.average(pts["y"], weights=w)),
        "similar": similar, "pool_size": int(len(bundle["points"])),
        "relief_count": int(pts["relief"].sum()), "timely_count": int(pts["timely"].sum()),
        "relief_rate": float(pts["relief"].mean()), "timely_rate": float(pts["timely"].mean()),
    }


def points_json(bundle: dict) -> dict:
    p = bundle["points"].loc[bundle["points"]["on_map"], ["x", "y", "product", "issue", "text"]].copy()
    p["x"], p["y"] = p["x"].round(3), p["y"].round(3)
    p["text"] = p["text"].str.slice(0, HOVER_CHARS)
    return {"columns": list(p.columns), "rows": p.to_numpy().tolist(),
            "per_product": bundle["map_per_product"], "pool_size": int(len(bundle["points"]))}


if __name__ == "__main__":
    build()
