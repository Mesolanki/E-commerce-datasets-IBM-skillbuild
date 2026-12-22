"""FastAPI web server for SkillBuild AI & ML Dataset Studio."""

from __future__ import annotations

import io
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ml_engine import (
    CLASSIFICATION_MODELS,
    CLUSTERING_MODELS,
    ML_PRESETS,
    REGRESSION_MODELS,
    predict_single,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
STATIC_DIR = BASE_DIR / "static"
PLOTLY_JS_PATH = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"

DATASETS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SkillBuild AI/ML Dataset Studio", version="1.0.0")

# Simple cache keyed by filename + mtime to stay fast while reflecting uploads/edits immediately.
_DF_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_DICT_CACHE: dict[str, str] = {}


def _safe_json_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if pd.isna(v):
        return None
    return str(v) if isinstance(v, (pd.Timestamp,)) else v


def _load_data_dictionary() -> dict[str, str]:
    dict_path = DATASETS_DIR / "data_dictionary.csv"
    if not dict_path.exists():
        return {}
    try:
        df = pd.read_csv(dict_path)
        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            col = str(row.get("column_name", "")).strip()
            desc = str(row.get("description", "")).strip()
            if col and desc:
                mapping[col] = desc
        return mapping
    except Exception:
        return {}


def _list_csv_files() -> list[Path]:
    return sorted(p for p in DATASETS_DIR.glob("*.csv") if p.is_file())


def _build_merged_orders() -> pd.DataFrame | None:
    orders_p = DATASETS_DIR / "orders.csv"
    customers_p = DATASETS_DIR / "customers.csv"
    products_p = DATASETS_DIR / "products.csv"
    if not (orders_p.exists() and customers_p.exists() and products_p.exists()):
        return None

    orders = _load_csv_df("orders.csv")
    customers = _load_csv_df("customers.csv")
    products = _load_csv_df("products.csv")

    df = orders.merge(customers, on="customer_id", how="left").merge(products, on="product_id", how="left")
    if "order_date" in df.columns:
        dt = pd.to_datetime(df["order_date"], errors="coerce")
        df["order_month"] = dt.dt.month
        df["order_year_month"] = dt.dt.strftime("%Y-%m")
        df["order_dayofweek"] = dt.dt.dayofweek
        df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
        df["is_prime_day_july"] = ((dt.dt.month == 7) & (dt.dt.day.isin([14, 15, 16]))).astype(int)
    if "account_created_date" in df.columns and "order_date" in df.columns:
        acc_dt = pd.to_datetime(df["account_created_date"], errors="coerce")
        ord_dt = pd.to_datetime(df["order_date"], errors="coerce")
        df["account_age_days"] = (ord_dt - acc_dt).dt.days
    if "total_revenue_gbp" in df.columns and "net_profit_gbp" in df.columns:
        df["profit_margin_pct"] = np.where(
            df["total_revenue_gbp"] > 0,
            np.round((df["net_profit_gbp"] / df["total_revenue_gbp"]) * 100, 2),
            0.0,
        )
    if "order_status" in df.columns:
        df["is_returned"] = (df["order_status"] == "Returned").astype(int)
    return df


def _load_csv_df(name: str) -> pd.DataFrame:
    path = (DATASETS_DIR / name).resolve()
    if path.parent != DATASETS_DIR.resolve() or not path.exists() or path.suffix.lower() != ".csv":
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found.")
    mtime = path.stat().st_mtime
    cached = _DF_CACHE.get(name)
    if cached and cached[0] == mtime:
        return cached[1]
    df = pd.read_csv(path)
    _DF_CACHE[name] = (mtime, df)
    return df


def get_dataset(name: str) -> pd.DataFrame:
    if name == "merged_orders":
        merged = _build_merged_orders()
        if merged is None:
            raise HTTPException(status_code=404, detail="Merged dataset unavailable (needs orders.csv, customers.csv, products.csv).")
        return merged
    return _load_csv_df(name)


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    # Check if column looks like ISO date
    sample = series.dropna().astype(str).head(25)
    if len(sample) > 0 and sample.str.match(r"^\d{4}-\d{2}-\d{2}$").mean() > 0.8:
        return "date"
    return "categorical"


def _dataset_display_info(name: str, df: pd.DataFrame, is_virtual: bool = False) -> dict[str, Any]:
    missing_total = int(df.isna().sum().sum())
    total_cells = int(df.shape[0] * df.shape[1]) or 1
    size_bytes = 0
    if not is_virtual:
        p = DATASETS_DIR / name
        if p.exists():
            size_bytes = p.stat().st_size

    label_map = {
        "merged_orders": "Merged Orders (AI/ML Ready)",
        "orders.csv": "Orders",
        "customers.csv": "Customers",
        "products.csv": "Products",
        "data_dictionary.csv": "Data Dictionary",
    }
    desc_map = {
        "merged_orders": "Auto-joined orders + customers + products with engineered date, profit margin & return target features.",
        "orders.csv": "Line-item e-commerce transactions (Jan–Oct 2026) with pricing, discounts, shipping, status, profit & ratings.",
        "customers.csv": "Customer profiles with UK region, Prime membership status, and account creation date.",
        "products.csv": "Product catalog with categories, brands, unit cost, list price, average rating & review counts.",
        "data_dictionary.csv": "Column documentation describing every table in the dataset bundle.",
    }
    return {
        "name": name,
        "label": label_map.get(name, name),
        "description": desc_map.get(name, "Uploaded CSV dataset ready for exploration, charts, and ML training."),
        "is_virtual": is_virtual,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": missing_total,
        "missing_pct": round((missing_total / total_cells) * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "size_bytes": int(size_bytes),
        "numeric_columns": sum(1 for c in df.columns if _column_kind(df[c]) == "numeric"),
        "categorical_columns": sum(1 for c in df.columns if _column_kind(df[c]) == "categorical"),
    }


# ---------- Static & Vendor Routes ----------

@app.get("/vendor/plotly.min.js")
def serve_plotly_js():
    if not PLOTLY_JS_PATH.exists():
        raise HTTPException(status_code=404, detail="Local Plotly bundle not found.")
    return FileResponse(PLOTLY_JS_PATH, media_type="application/javascript")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------- Dataset API ----------

@app.get("/api/datasets")
def list_datasets():
    items = []
    merged = _build_merged_orders()
    if merged is not None:
        items.append(_dataset_display_info("merged_orders", merged, is_virtual=True))
    for path in _list_csv_files():
        df = _load_csv_df(path.name)
        items.append(_dataset_display_info(path.name, df, is_virtual=False))
    return {"datasets": items, "presets": ML_PRESETS}


@app.get("/api/datasets/{name}/schema")
def get_schema(name: str):
    df = get_dataset(name)
    col_dict = _load_data_dictionary()
    engineered_desc = {
        "order_month": "Engineered month number (1–10) from order_date.",
        "order_year_month": "Engineered YYYY-MM label for time-series charts.",
        "order_dayofweek": "Engineered day of week (0=Monday, 6=Sunday).",
        "is_weekend": "Engineered binary flag (1 if Saturday/Sunday).",
        "is_prime_day_july": "Engineered flag for July Prime Day peak (14–16 July).",
        "account_age_days": "Days between customer registration and order date.",
        "profit_margin_pct": "Net profit as a percentage of total revenue.",
        "is_returned": "Engineered binary ML target (1 if Returned, else 0).",
    }
    columns = []
    for col in df.columns:
        s = df[col]
        kind = _column_kind(s)
        missing = int(s.isna().sum())
        info: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "kind": kind,
            "missing": missing,
            "missing_pct": round((missing / max(len(df), 1)) * 100, 2),
            "unique": int(s.nunique(dropna=True)),
            "description": col_dict.get(col) or engineered_desc.get(col) or "",
        }
        if kind == "numeric":
            nn = pd.to_numeric(s, errors="coerce").dropna()
            if len(nn):
                info.update({
                    "min": round(float(nn.min()), 2),
                    "max": round(float(nn.max()), 2),
                    "mean": round(float(nn.mean()), 2),
                    "median": round(float(nn.median()), 2),
                    "std": round(float(nn.std()), 2) if len(nn) > 1 else 0.0,
                })
        else:
            top = s.dropna().astype(str).value_counts().head(5)
            info["top_values"] = [{"value": str(k), "count": int(v)} for k, v in top.items()]
        columns.append(info)

    return {
        "name": name,
        "rows": int(len(df)),
        "columns_count": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
        "algorithms": {
            "classification": [{"id": k, "label": v} for k, v in CLASSIFICATION_MODELS.items()],
            "regression": [{"id": k, "label": v} for k, v in REGRESSION_MODELS.items()],
            "clustering": [{"id": k, "label": v} for k, v in CLUSTERING_MODELS.items()],
        },
    }


@app.get("/api/datasets/{name}/preview")
def preview_dataset(
    name: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=200),
    search: str = Query(""),
    sort_by: str = Query(""),
    sort_dir: str = Query("asc"),
):
    df = get_dataset(name)
    work = df

    if search.strip():
        q = search.strip().lower()
        mask = work.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False, regex=False)).any(axis=1)
        work = work.loc[mask]

    if sort_by and sort_by in work.columns:
        ascending = sort_dir.lower() != "desc"
        work = work.sort_values(by=sort_by, ascending=ascending, na_position="last")

    total = int(len(work))
    start = (page - 1) * page_size
    end = start + page_size
    page_df = work.iloc[start:end]

    rows = [
        {col: _safe_json_value(val) for col, val in zip(page_df.columns, row)}
        for row in page_df.itertuples(index=False, name=None)
    ]

    return {
        "name": name,
        "columns": list(df.columns),
        "rows": rows,
        "total_filtered": total,
        "total_rows": int(len(df)),
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, math.ceil(total / page_size)),
    }


@app.get("/api/datasets/{name}/download")
def download_dataset(name: str, drop_na: bool = False, drop_dupes: bool = False):
    df = get_dataset(name).copy()
    if drop_dupes:
        df = df.drop_duplicates()
    if drop_na:
        df = df.dropna()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    filename = name if name.endswith(".csv") else f"{name}.csv"
    if drop_na or drop_dupes:
        filename = filename.replace(".csv", "_cleaned.csv")
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(file.filename).stem).strip("_") or "uploaded_dataset"
    target_name = f"{safe_stem}.csv"
    raw = await file.read()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 25 MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    dest = DATASETS_DIR / target_name
    dest.write_bytes(raw)
    _DF_CACHE.pop(target_name, None)
    return {"message": f"Uploaded {target_name}", "dataset": _dataset_display_info(target_name, df, is_virtual=False)}


@app.get("/api/overview")
def get_overview():
    merged = _build_merged_orders()
    if merged is None:
        return {"has_ecommerce": False}

    total_rev = float(merged["total_revenue_gbp"].sum())
    total_profit = float(merged["net_profit_gbp"].sum())
    total_items = int(len(merged))
    unique_orders = int(merged["order_id"].nunique()) if "order_id" in merged.columns else total_items
    unique_customers = int(merged["customer_id"].nunique()) if "customer_id" in merged.columns else 0
    return_rate = float((merged["order_status"] == "Returned").mean() * 100) if "order_status" in merged.columns else 0.0
    prime_share = float((merged["is_prime_member"] == "Yes").mean() * 100) if "is_prime_member" in merged.columns else 0.0
    avg_rating = float(merged["customer_rating"].dropna().mean()) if "customer_rating" in merged.columns else None

    monthly = (
        merged.groupby("order_year_month", as_index=False)
        .agg(revenue=("total_revenue_gbp", "sum"), profit=("net_profit_gbp", "sum"), items=("order_item_id", "count"))
        .sort_values("order_year_month")
    )
    by_cat = (
        merged.groupby("category", as_index=False)
        .agg(
            revenue=("total_revenue_gbp", "sum"),
            profit=("net_profit_gbp", "sum"),
            return_rate=("is_returned", lambda s: round(float(s.mean() * 100), 2)),
            items=("order_item_id", "count"),
        )
        .sort_values("revenue", ascending=False)
    )
    by_region = (
        merged.groupby("region", as_index=False)
        .agg(revenue=("total_revenue_gbp", "sum"), orders=("order_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    status_counts = merged["order_status"].value_counts().to_dict()

    return {
        "has_ecommerce": True,
        "kpis": {
            "total_revenue_gbp": round(total_rev, 2),
            "total_profit_gbp": round(total_profit, 2),
            "profit_margin_pct": round((total_profit / total_rev) * 100, 1) if total_rev else 0,
            "unique_orders": unique_orders,
            "line_items": total_items,
            "unique_customers": unique_customers,
            "return_rate_pct": round(return_rate, 2),
            "prime_share_pct": round(prime_share, 1),
            "avg_rating": round(avg_rating, 2) if avg_rating is not None else None,
        },
        "monthly": {
            "labels": monthly["order_year_month"].tolist(),
            "revenue": [round(float(v), 2) for v in monthly["revenue"]],
            "profit": [round(float(v), 2) for v in monthly["profit"]],
            "items": [int(v) for v in monthly["items"]],
        },
        "categories": {
            "labels": by_cat["category"].tolist(),
            "revenue": [round(float(v), 2) for v in by_cat["revenue"]],
            "profit": [round(float(v), 2) for v in by_cat["profit"]],
            "return_rate": by_cat["return_rate"].tolist(),
        },
        "regions": {
            "labels": by_region["region"].tolist(),
            "revenue": [round(float(v), 2) for v in by_region["revenue"]],
        },
        "order_status": status_counts,
    }


# ---------- Visual EDA API ----------

class ChartRequest(BaseModel):
    dataset: str
    chart_type: str  # histogram, bar, scatter, box, timeseries, correlation
    x: str | None = None
    y: str | None = None
    color: str | None = None
    agg: str = "sum"  # sum, mean, count


@app.post("/api/charts")
def generate_chart(req: ChartRequest):
    df = get_dataset(req.dataset)
    ct = req.chart_type

    if ct == "correlation":
        num_cols = [c for c in df.columns if _column_kind(df[c]) == "numeric"]
        if len(num_cols) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 numeric columns for correlation heatmap.")
        corr = df[num_cols].corr(numeric_only=True).round(3)
        return {
            "chart_type": "correlation",
            "labels": list(corr.columns),
            "z": corr.fillna(0).values.tolist(),
        }

    if not req.x or req.x not in df.columns:
        raise HTTPException(status_code=400, detail="Please choose a valid X-axis column.")

    if ct == "histogram":
        vals = pd.to_numeric(df[req.x], errors="coerce").dropna()
        if len(vals) == 0:
            raise HTTPException(status_code=400, detail=f"Column '{req.x}' is not numeric. Try Bar chart instead.")
        sample = vals.iloc[:5000].tolist()
        return {"chart_type": "histogram", "x_label": req.x, "values": [round(float(v), 4) for v in sample]}

    if ct == "bar":
        if req.y and req.y in df.columns and req.agg != "count":
            y_num = pd.to_numeric(df[req.y], errors="coerce")
            tmp = pd.DataFrame({req.x: df[req.x].astype(str), req.y: y_num}).dropna()
            grp = tmp.groupby(req.x, as_index=False)[req.y].agg(req.agg if req.agg in {"sum", "mean", "median"} else "sum")
            grp = grp.sort_values(req.y, ascending=False).head(20)
            return {
                "chart_type": "bar",
                "x_label": req.x,
                "y_label": f"{req.agg.title()}({req.y})",
                "labels": grp[req.x].tolist(),
                "values": [round(float(v), 2) for v in grp[req.y]],
            }
        vc = df[req.x].astype(str).value_counts().head(20)
        return {
            "chart_type": "bar",
            "x_label": req.x,
            "y_label": "Count",
            "labels": vc.index.tolist(),
            "values": [int(v) for v in vc.values],
        }

    if ct == "box":
        if not req.y or req.y not in df.columns:
            raise HTTPException(status_code=400, detail="Box plot requires a numeric Y column.")
        y_num = pd.to_numeric(df[req.y], errors="coerce")
        tmp = pd.DataFrame({req.x: df[req.x].astype(str), req.y: y_num}).dropna()
        top_cats = tmp[req.x].value_counts().head(12).index.tolist()
        series = []
        for cat in top_cats:
            vals = tmp.loc[tmp[req.x] == cat, req.y].iloc[:600].tolist()
            series.append({"name": cat, "values": [round(float(v), 3) for v in vals]})
        return {"chart_type": "box", "x_label": req.x, "y_label": req.y, "series": series}

    if ct == "scatter":
        if not req.y or req.y not in df.columns:
            raise HTTPException(status_code=400, detail="Scatter plot requires both X and Y numeric columns.")
        x_num = pd.to_numeric(df[req.x], errors="coerce")
        y_num = pd.to_numeric(df[req.y], errors="coerce")
        cols = {"x": x_num, "y": y_num}
        if req.color and req.color in df.columns:
            cols["color"] = df[req.color].astype(str)
        tmp = pd.DataFrame(cols).dropna(subset=["x", "y"])
        if len(tmp) > 1500:
            tmp = tmp.sample(1500, random_state=42)
        return {
            "chart_type": "scatter",
            "x_label": req.x,
            "y_label": req.y,
            "color_label": req.color if req.color and req.color in df.columns else None,
            "x": [round(float(v), 4) for v in tmp["x"]],
            "y": [round(float(v), 4) for v in tmp["y"]],
            "color": tmp["color"].tolist() if "color" in tmp.columns else None,
        }

    if ct == "timeseries":
        if not req.y or req.y not in df.columns:
            raise HTTPException(status_code=400, detail="Time series requires a Y numeric column.")
        dt = pd.to_datetime(df[req.x], errors="coerce")
        y_num = pd.to_numeric(df[req.y], errors="coerce")
        tmp = pd.DataFrame({"dt": dt, "y": y_num}).dropna()
        if tmp.empty:
            raise HTTPException(status_code=400, detail=f"Could not parse dates from '{req.x}'.")
        grp = tmp.groupby(tmp["dt"].dt.to_period("W").dt.start_time)["y"].agg(
            req.agg if req.agg in {"sum", "mean", "count"} else "sum"
        ).sort_index()
        return {
            "chart_type": "timeseries",
            "x_label": f"{req.x} (weekly)",
            "y_label": f"{req.agg.title()}({req.y})",
            "dates": [d.strftime("%Y-%m-%d") for d in grp.index],
            "values": [round(float(v), 2) for v in grp.values],
        }

    raise HTTPException(status_code=400, detail=f"Unsupported chart type: {ct}")


# ---------- ML Studio API ----------

class TrainRequest(BaseModel):
    dataset: str
    task: str
    algorithm: str
    features: list[str]
    target: str | None = None
    test_size: float = 0.2
    impute_strategy: str = "median"
    scale_numeric: bool = True
    random_state: int = 42
    n_clusters: int = 4
    max_depth: int | None = None


class PredictRequest(BaseModel):
    values: dict[str, Any]


@app.post("/api/ml/train")
def api_train(req: TrainRequest):
    df = get_dataset(req.dataset)
    try:
        result = train_and_evaluate(df, req.dataset, req.model_dump())
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training error: {exc}")


@app.post("/api/ml/predict/{model_id}")
def api_predict(model_id: str, req: PredictRequest):
    try:
        return predict_single(model_id, req.values)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------- Smart Insights & Grounded Q&A API ----------

class AskRequest(BaseModel):
    question: str
    dataset: str = "merged_orders"


@app.get("/api/insights")
def get_insights(dataset: str = "merged_orders"):
    df = get_dataset(dataset)
    insights = []

    insights.append({
        "title": "Dataset Snapshot",
        "metric": f"{len(df):,} rows × {df.shape[1]} cols",
        "detail": f"Contains {int(df.duplicated().sum())} duplicate rows and {int(df.isna().sum().sum()):,} missing cells across {sum(1 for c in df.columns if df[c].isna().any())} column(s).",
        "tag": "Quality",
    })

    if "total_revenue_gbp" in df.columns and "category" in df.columns:
        cat_rev = df.groupby("category")["total_revenue_gbp"].sum().sort_values(ascending=False)
        top_cat = str(cat_rev.index[0])
        top_share = float(cat_rev.iloc[0] / max(cat_rev.sum(), 1) * 100)
        insights.append({
            "title": "Top Revenue Category",
            "metric": f"{top_cat}",
            "detail": f"Generates £{cat_rev.iloc[0]:,.2f} ({top_share:.1f}% of total revenue).",
            "tag": "Sales",
        })

    if "is_prime_member" in df.columns and "total_revenue_gbp" in df.columns:
        p = df.groupby("is_prime_member")["total_revenue_gbp"].agg(["count", "mean", "sum"])
        if "Yes" in p.index and "No" in p.index:
            diff_pct = (p.loc["Yes", "sum"] / max(p["sum"].sum(), 1)) * 100
            insights.append({
                "title": "Prime Member Impact",
                "metric": f"{diff_pct:.1f}% of revenue",
                "detail": f"Prime orders average £{p.loc['Yes','mean']:.2f} vs £{p.loc['No','mean']:.2f} for non-Prime ({int(p.loc['Yes','count']):,} vs {int(p.loc['No','count']):,} items).",
                "tag": "Customers",
            })

    if "order_status" in df.columns:
        ret_rate = float((df["order_status"] == "Returned").mean() * 100)
        canc_rate = float((df["order_status"] == "Cancelled").mean() * 100)
        detail = f"Return rate is {ret_rate:.2f}% and cancellation rate is {canc_rate:.2f}%."
        if "category" in df.columns:
            cat_ret = df.groupby("category")["order_status"].apply(lambda s: (s == "Returned").mean() * 100).sort_values(ascending=False)
            detail += f" Highest returns: {cat_ret.index[0]} ({cat_ret.iloc[0]:.1f}%)."
        insights.append({
            "title": "Returns & Cancellations",
            "metric": f"{ret_rate:.2f}% returned",
            "detail": detail,
            "tag": "Operations",
        })

    if "discount_pct" in df.columns and "net_profit_gbp" in df.columns:
        corr = float(df["discount_pct"].corr(df["net_profit_gbp"]))
        insights.append({
            "title": "Discount vs Net Profit",
            "metric": f"r = {corr:.3f}",
            "detail": "Pearson correlation between discount percentage and net profit per line item.",
            "tag": "Pricing",
        })

    if "order_year_month" in df.columns and "total_revenue_gbp" in df.columns:
        m = df.groupby("order_year_month")["total_revenue_gbp"].sum().sort_values(ascending=False)
        insights.append({
            "title": "Peak Revenue Month",
            "metric": f"{m.index[0]}",
            "detail": f"Highest monthly revenue at £{m.iloc[0]:,.2f} (lowest: {m.index[-1]} at £{m.iloc[-1]:,.2f}).",
            "tag": "Seasonality",
        })

    missing_cols = df.isna().sum()
    missing_cols = missing_cols[missing_cols > 0].sort_values(ascending=False)
    if len(missing_cols) > 0:
        top_m = missing_cols.index[0]
        pct = float(missing_cols.iloc[0] / max(len(df), 1) * 100)
        insights.append({
            "title": "Missing Data Alert",
            "metric": f"{top_m} ({pct:.1f}%)",
            "detail": "Rows missing this value are automatically dropped when predicting it, or imputed when used as an ML feature.",
            "tag": "ML Prep",
        })

    return {"dataset": dataset, "insights": insights}


@app.post("/api/ask")
def ask_dataset(req: AskRequest):
    q = req.question.strip().lower()
    df = get_dataset(req.dataset)
    if not q:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    # Grounded rule-based pandas analytics responder (zero hallucination, works offline).
    if any(w in q for w in ["missing", "null", "nan", "empty", "clean"]):
        miss = df.isna().sum()
        miss = miss[miss > 0].sort_values(ascending=False)
        if miss.empty:
            return {"answer": f"**{req.dataset}** has zero missing values across all {df.shape[1]} columns ({len(df):,} rows). Duplicate rows: {int(df.duplicated().sum())}.", "table": None}
        rows = [{"column": str(k), "missing": int(v), "pct": f"{v/len(df)*100:.1f}%"} for k, v in miss.items()]
        return {"answer": f"Found missing values in **{len(rows)} column(s)** of `{req.dataset}`:", "table": rows}

    if any(w in q for w in ["return", "refund", "cancel"]) and "order_status" in df.columns:
        group_col = "category" if "category" in df.columns else None
        if "region" in q and "region" in df.columns:
            group_col = "region"
        elif "payment" in q and "payment_method" in df.columns:
            group_col = "payment_method"
        elif "ship" in q and "shipping_mode" in df.columns:
            group_col = "shipping_mode"
        elif "prime" in q and "is_prime_member" in df.columns:
            group_col = "is_prime_member"
        overall = float((df["order_status"] == "Returned").mean() * 100)
        if group_col:
            grp = (
                df.groupby(group_col)["order_status"]
                .agg(total="count", returned=lambda s: int((s == "Returned").sum()), cancelled=lambda s: int((s == "Cancelled").sum()))
                .reset_index()
            )
            grp["return_rate_pct"] = (grp["returned"] / grp["total"] * 100).round(2)
            grp = grp.sort_values("return_rate_pct", ascending=False)
            return {
                "answer": f"Overall return rate is **{overall:.2f}%**. Breakdown by **{group_col}**:",
                "table": grp.to_dict(orient="records"),
            }
        return {"answer": f"Overall return rate is **{overall:.2f}%**.", "table": None}

    if "prime" in q and "is_prime_member" in df.columns and "total_revenue_gbp" in df.columns:
        grp = (
            df.groupby("is_prime_member")
            .agg(
                items=("order_item_id", "count"),
                total_revenue=("total_revenue_gbp", lambda s: round(float(s.sum()), 2)),
                avg_order_item=("total_revenue_gbp", lambda s: round(float(s.mean()), 2)),
                total_profit=("net_profit_gbp", lambda s: round(float(s.sum()), 2)),
            )
            .reset_index()
        )
        return {"answer": "Comparison of **Prime vs Non-Prime** members:", "table": grp.to_dict(orient="records")}

    if any(w in q for w in ["region", "city", "location", "uk"]) and "region" in df.columns and "total_revenue_gbp" in df.columns:
        grp = (
            df.groupby("region")
            .agg(
                orders=("order_id", "nunique"),
                revenue_gbp=("total_revenue_gbp", lambda s: round(float(s.sum()), 2)),
                profit_gbp=("net_profit_gbp", lambda s: round(float(s.sum()), 2)),
            )
            .sort_values("revenue_gbp", ascending=False)
            .reset_index()
        )
        return {"answer": f"Top region by revenue is **{grp.iloc[0]['region']}** (£{grp.iloc[0]['revenue_gbp']:,.2f}):", "table": grp.to_dict(orient="records")}

    if any(w in q for w in ["product", "brand", "best seller", "top item"]) and "product_name" in df.columns and "total_revenue_gbp" in df.columns:
        grp = (
            df.groupby(["product_name", "category"])
            .agg(
                units=("quantity", "sum"),
                revenue_gbp=("total_revenue_gbp", lambda s: round(float(s.sum()), 2)),
                profit_gbp=("net_profit_gbp", lambda s: round(float(s.sum()), 2)),
            )
            .sort_values("revenue_gbp", ascending=False)
            .head(10)
            .reset_index()
        )
        return {"answer": f"Top 10 products by revenue (#1: **{grp.iloc[0]['product_name']}**):", "table": grp.to_dict(orient="records")}

    if any(w in q for w in ["month", "trend", "time", "prime day", "july"]) and "order_year_month" in df.columns and "total_revenue_gbp" in df.columns:
        grp = (
            df.groupby("order_year_month")
            .agg(
                items=("order_item_id", "count"),
                revenue_gbp=("total_revenue_gbp", lambda s: round(float(s.sum()), 2)),
                profit_gbp=("net_profit_gbp", lambda s: round(float(s.sum()), 2)),
            )
            .sort_index()
            .reset_index()
        )
        return {"answer": "Monthly revenue and profit trend:", "table": grp.to_dict(orient="records")}

    if any(w in q for w in ["correlat", "relationship"]):
        num_cols = [c for c in df.columns if _column_kind(df[c]) == "numeric"]
        if len(num_cols) >= 2:
            corr = df[num_cols].corr()
            pairs = []
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    val = corr.iloc[i, j]
                    if pd.notna(val):
                        pairs.append({"feature_a": num_cols[i], "feature_b": num_cols[j], "pearson_r": round(float(val), 3)})
            pairs = sorted(pairs, key=lambda x: abs(x["pearson_r"]), reverse=True)[:10]
            return {"answer": "Top 10 strongest numeric correlations (by |r|):", "table": pairs}

    if any(w in q for w in ["category", "categories", "revenue", "profit", "sales", "top"]) and "category" in df.columns and "total_revenue_gbp" in df.columns:
        grp = (
            df.groupby("category")
            .agg(
                items=("order_item_id", "count"),
                revenue_gbp=("total_revenue_gbp", lambda s: round(float(s.sum()), 2)),
                profit_gbp=("net_profit_gbp", lambda s: round(float(s.sum()), 2)),
            )
            .sort_values("revenue_gbp", ascending=False)
            .reset_index()
        )
        return {"answer": f"Revenue & profit by category (top: **{grp.iloc[0]['category']}**):", "table": grp.to_dict(orient="records")}

    # Fallback summary with numeric describe table
    num_cols = [c for c in df.columns if _column_kind(df[c]) == "numeric"]
    if num_cols:
        desc = df[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2).reset_index()
        desc.rename(columns={"index": "column", "50%": "median"}, inplace=True)
        return {
            "answer": (
                f"Here is a numeric summary of **`{req.dataset}`** ({len(df):,} rows, {df.shape[1]} columns). "
                "Try asking: *'top categories'*, *'return rate by region'*, *'prime vs non-prime'*, *'top 10 products'*, "
                "*'monthly trend'*, *'strongest correlations'*, or *'missing values'*."
            ),
            "table": desc.head(12).to_dict(orient="records"),
        }

    return {
        "answer": f"`{req.dataset}` has {len(df):,} rows and {df.shape[1]} columns. Try asking about *missing values* or switch to `merged_orders` for full analytics.",
        "table": None,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  SkillBuild AI/ML Dataset Studio running at http://127.0.0.1:{port}\n")
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)

