import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipelines"))
from triage_agent import TriageAgent

EDA_DIR = ROOT / "reports" / "eda"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["agent"] = TriageAgent()
    state["eda_meta"] = json.loads((EDA_DIR / "meta.json").read_text())
    state["eda"] = {name: pd.read_parquet(EDA_DIR / f"{name}.parquet")
                    for name in ["volume", "companies", "issues", "sub_products"]}
    yield
    state.clear()


app = FastAPI(
    title="CFPB Complaint Triage API",
    description="Predicts product, sub-product, issue, company routing and timely response, and describes "
                "the tone of a complaint written in plain language.",
    version="1.0.0",
    lifespan=lifespan,
)


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000,
                      description="The complaint in the consumer's own words.",
                      examples=["Equifax won't remove an account from my credit report that isn't mine."])
    product: str | None = Field(None, description="Optional: the product, if the consumer already knows it.")
    state: str | None = Field(None, description="Optional: two-letter US state code.")
    company: str | None = Field(None, description="Optional: the company, if the consumer knows it (see /companies).")


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "agent" in state}


@app.get("/options")
def options():
    meta = state["eda_meta"]
    return {"products": meta["products"], "states": meta["states"]}


@app.get("/companies")
def companies():
    return {"companies": state["agent"].companies}


@app.get("/complaint-map")
def complaint_map():
    import complaint_map as cm
    if state["agent"].map is None:
        raise HTTPException(404, "No complaint map. Run `python pipelines/complaint_map.py`.")
    return cm.points_json(state["agent"].map)


@app.get("/model-quality")
def model_quality():
    return state["agent"].metrics


@app.post("/triage")
def triage(req: TriageRequest):
    meta = state["eda_meta"]
    if req.product and req.product not in meta["products"]:
        raise HTTPException(422, f"Unknown product. Choose one of: {meta['products']}")
    if req.state and req.state.upper() not in meta["states"]:
        raise HTTPException(422, "Unknown state code.")
    if req.company and req.company not in set(state["agent"].companies):
        raise HTTPException(422, "Unknown company. Choose one from /companies.")
    return state["agent"].triage(req.text, product=req.product, company=req.company,
                                 state=req.state.upper() if req.state else None)


@app.get("/eda/meta")
def eda_meta():
    return state["eda_meta"]


@app.get("/eda/{table}")
def eda_table(table: str):
    if table not in state["eda"]:
        raise HTTPException(404, f"Unknown table. Available: {sorted(state['eda'])}")
    df = state["eda"][table].copy()
    if "month" in df:
        df["month"] = df["month"].dt.strftime("%Y-%m-%d")
    return {"columns": list(df.columns), "rows": df.to_numpy().tolist()}
