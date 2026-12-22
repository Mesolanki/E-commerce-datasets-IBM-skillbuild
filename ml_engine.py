"""Scikit-learn ML engine for SkillBuild AI/ML Dataset Studio."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# In-memory cache of recently trained models for live predictions.
TRAINED_MODELS: dict[str, dict[str, Any]] = {}
MAX_CACHED_MODELS = 15

CLASSIFICATION_MODELS = {
    "random_forest": "Random Forest Classifier",
    "logistic_regression": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting Classifier",
    "decision_tree": "Decision Tree Classifier",
    "knn": "K-Nearest Neighbors (KNN)",
}

REGRESSION_MODELS = {
    "random_forest": "Random Forest Regressor",
    "linear_regression": "Linear Regression",
    "ridge": "Ridge Regression",
    "gradient_boosting": "Gradient Boosting Regressor",
    "decision_tree": "Decision Tree Regressor",
}

CLUSTERING_MODELS = {
    "kmeans": "K-Means Clustering",
}

ML_PRESETS = [
    {
        "id": "return_prediction",
        "title": "Predict Order Returns",
        "badge": "Classification",
        "description": "Predict whether an order will be Returned or Delivered using pricing, category, shipping, and Prime status.",
        "dataset": "merged_orders",
        "task": "classification",
        "algorithm": "random_forest",
        "target": "is_returned",
        "features": [
            "category",
            "quantity",
            "unit_list_price_gbp",
            "discount_pct",
            "shipping_mode",
            "shipping_fee_gbp",
            "payment_method",
            "region",
            "is_prime_member",
            "order_month",
            "is_weekend",
        ],
    },
    {
        "id": "rating_regression",
        "title": "Predict Customer Rating",
        "badge": "Regression",
        "description": "Estimate post-delivery customer rating (1–5) from order value, discount, category, delivery speed, and product stats.",
        "dataset": "merged_orders",
        "task": "regression",
        "algorithm": "gradient_boosting",
        "target": "customer_rating",
        "features": [
            "category",
            "discount_pct",
            "quantity",
            "unit_selling_price_gbp",
            "shipping_mode",
            "payment_method",
            "is_prime_member",
            "avg_rating",
            "order_month",
            "region",
        ],
    },
    {
        "id": "profit_regression",
        "title": "Predict Net Profit (£)",
        "badge": "Regression",
        "description": "Forecast line-item net profit from quantity, pricing, discount, category, and fulfillment mode (excluding revenue/cost leakage).",
        "dataset": "merged_orders",
        "task": "regression",
        "algorithm": "random_forest",
        "target": "net_profit_gbp",
        "features": [
            "category",
            "sub_category",
            "quantity",
            "unit_list_price_gbp",
            "discount_pct",
            "shipping_mode",
            "shipping_fee_gbp",
            "is_prime_member",
            "order_month",
        ],
    },
    {
        "id": "order_segmentation",
        "title": "Segment Orders (K-Means)",
        "badge": "Clustering",
        "description": "Discover distinct order value & discount behavior segments with K-Means clustering and 2D PCA visualization.",
        "dataset": "merged_orders",
        "task": "clustering",
        "algorithm": "kmeans",
        "target": None,
        "n_clusters": 4,
        "features": [
            "quantity",
            "unit_selling_price_gbp",
            "discount_pct",
            "shipping_fee_gbp",
            "total_revenue_gbp",
            "net_profit_gbp",
        ],
    },
]


def _make_estimator(task: str, algorithm: str, random_state: int, n_clusters: int = 4, max_depth: int | None = None):
    if task == "classification":
        if algorithm == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
        if algorithm == "random_forest":
            return RandomForestClassifier(
                n_estimators=150,
                max_depth=max_depth or 12,
                random_state=random_state,
                class_weight="balanced",
                n_jobs=-1,
            )
        if algorithm == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=120,
                max_depth=max_depth or 3,
                random_state=random_state,
            )
        if algorithm == "decision_tree":
            return DecisionTreeClassifier(
                max_depth=max_depth or 6,
                random_state=random_state,
                class_weight="balanced",
            )
        if algorithm == "knn":
            return KNeighborsClassifier(n_neighbors=7)
        raise ValueError(f"Unsupported classification algorithm: {algorithm}")

    if task == "regression":
        if algorithm == "linear_regression":
            return LinearRegression()
        if algorithm == "ridge":
            return Ridge(alpha=1.0, random_state=random_state)
        if algorithm == "random_forest":
            return RandomForestRegressor(
                n_estimators=150,
                max_depth=max_depth or 12,
                random_state=random_state,
                n_jobs=-1,
            )
        if algorithm == "gradient_boosting":
            return GradientBoostingRegressor(
                n_estimators=120,
                max_depth=max_depth or 3,
                random_state=random_state,
            )
        if algorithm == "decision_tree":
            return DecisionTreeRegressor(max_depth=max_depth or 6, random_state=random_state)
        raise ValueError(f"Unsupported regression algorithm: {algorithm}")

    if task == "clustering":
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)

    raise ValueError(f"Unsupported task: {task}")


def _clean_feature_name(name: str) -> str:
    return name.replace("num__", "").replace("cat__", "")


def _extract_feature_importance(pipeline: Pipeline, numeric_cols: list[str], cat_cols: list[str]) -> list[dict[str, Any]]:
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    try:
        feature_names = [_clean_feature_name(f) for f in pre.get_feature_names_out()]
    except Exception:
        return []

    raw_scores = None
    metric_label = "Importance"
    if hasattr(model, "feature_importances_"):
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
        metric_label = "Importance"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 2:
            raw_scores = np.mean(np.abs(coef), axis=0)
        else:
            raw_scores = np.abs(coef)
        metric_label = "|Coefficient|"

    if raw_scores is None or len(raw_scores) != len(feature_names):
        return []

    # Aggregate one-hot encoded categorical columns back to intuitive importance per original feature too.
    pairs = sorted(zip(feature_names, raw_scores.tolist()), key=lambda x: x[1], reverse=True)[:18]
    return [{"feature": name, "importance": round(float(score), 5), "metric": metric_label} for name, score in pairs]


def _build_python_code(
    dataset_name: str,
    task: str,
    algorithm: str,
    target: str | None,
    features: list[str],
    numeric_cols: list[str],
    cat_cols: list[str],
    test_size: float,
    impute_strategy: str,
    scale_numeric: bool,
    random_state: int,
    n_clusters: int,
) -> str:
    if dataset_name == "merged_orders":
        load_block = '''# Load and join SkillBuild e-commerce datasets
orders = pd.read_csv("datasets/orders.csv")
customers = pd.read_csv("datasets/customers.csv")
products = pd.read_csv("datasets/products.csv")

df = orders.merge(customers, on="customer_id", how="left").merge(products, on="product_id", how="left")
dt = pd.to_datetime(df["order_date"])
df["order_month"] = dt.dt.month
df["order_dayofweek"] = dt.dt.dayofweek
df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
df["is_returned"] = (df["order_status"] == "Returned").astype(int)'''
    else:
        load_block = f'df = pd.read_csv("datasets/{dataset_name}")'

    est_import, est_ctor = {
        ("classification", "random_forest"): ("from sklearn.ensemble import RandomForestClassifier", f"RandomForestClassifier(n_estimators=150, max_depth=12, random_state={random_state}, class_weight='balanced')"),
        ("classification", "logistic_regression"): ("from sklearn.linear_model import LogisticRegression", f"LogisticRegression(max_iter=1000, random_state={random_state}, class_weight='balanced')"),
        ("classification", "gradient_boosting"): ("from sklearn.ensemble import GradientBoostingClassifier", f"GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state={random_state})"),
        ("classification", "decision_tree"): ("from sklearn.tree import DecisionTreeClassifier", f"DecisionTreeClassifier(max_depth=6, random_state={random_state}, class_weight='balanced')"),
        ("classification", "knn"): ("from sklearn.neighbors import KNeighborsClassifier", "KNeighborsClassifier(n_neighbors=7)"),
        ("regression", "random_forest"): ("from sklearn.ensemble import RandomForestRegressor", f"RandomForestRegressor(n_estimators=150, max_depth=12, random_state={random_state})"),
        ("regression", "linear_regression"): ("from sklearn.linear_model import LinearRegression", "LinearRegression()"),
        ("regression", "ridge"): ("from sklearn.linear_model import Ridge", f"Ridge(alpha=1.0, random_state={random_state})"),
        ("regression", "gradient_boosting"): ("from sklearn.ensemble import GradientBoostingRegressor", f"GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state={random_state})"),
        ("regression", "decision_tree"): ("from sklearn.tree import DecisionTreeRegressor", f"DecisionTreeRegressor(max_depth=6, random_state={random_state})"),
        ("clustering", "kmeans"): ("from sklearn.cluster import KMeans", f"KMeans(n_clusters={n_clusters}, random_state={random_state}, n_init=10)"),
    }[(task, algorithm)]

    num_steps = [f'("imputer", SimpleImputer(strategy="{impute_strategy}"))']
    if scale_numeric or task == "clustering":
        num_steps.append('("scaler", StandardScaler())')
    num_pipe = "Pipeline([" + ", ".join(num_steps) + "])"

    def _fmt_list(items: list[str], indent: str = "        ") -> str:
        if len(items) <= 2:
            return "[" + ", ".join(f'"{x}"' for x in items) + "]"
        return "[\n" + "".join(f'{indent}"{x}",\n' for x in items) + indent[:-4] + "]"

    features_block = "features = [\n" + "".join(f'    "{f}",\n' for f in features) + "]"
    num_pipe = (
        "Pipeline([\n"
        + f'        ("imputer", SimpleImputer(strategy="{impute_strategy}")),\n'
        + ('        ("scaler", StandardScaler()),\n' if (scale_numeric or task == "clustering") else "")
        + "    ])"
    )

    transformers = []
    if numeric_cols:
        transformers.append(f'    ("num", {num_pipe}, {_fmt_list(numeric_cols)}),')
    if cat_cols:
        transformers.append(
            "    (\"cat\", Pipeline([\n"
            '        ("imputer", SimpleImputer(strategy="most_frequent")),\n'
            '        ("encoder", OneHotEncoder(handle_unknown="ignore")),\n'
            f"    ]), {_fmt_list(cat_cols)}),"
        )
    trans_str = "\n".join(transformers)

    if task == "clustering":
        return f'''import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score
{est_import}

{load_block}

{features_block}
X = df[features].copy()

preprocessor = ColumnTransformer([
{trans_str}
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", {est_ctor}),
])

clusters = model.fit_predict(X)
df["cluster"] = clusters
print("Cluster counts:\\n", df["cluster"].value_counts().sort_index())

X_proc = model.named_steps["preprocessor"].transform(X)
print(f"Silhouette Score: {{silhouette_score(X_proc, clusters):.4f}}")
'''

    if task == "classification":
        metrics_block = '''y_pred = model.predict(X_test)
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"F1 (wtd):  {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print(classification_report(y_test, y_pred, zero_division=0))'''
        metric_imports = "from sklearn.metrics import accuracy_score, f1_score, classification_report"
        split_line = (
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            f"    X, y, test_size={test_size}, random_state={random_state}, stratify=y\n)"
        )
    else:
        metrics_block = '''y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE:     {rmse:.4f}")
print(f"MAE:      {mean_absolute_error(y_test, y_pred):.4f}")'''
        metric_imports = "from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error"
        split_line = (
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            f"    X, y, test_size={test_size}, random_state={random_state}\n)"
        )

    return f'''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
{metric_imports}
{est_import}

{load_block}

{features_block}
target = "{target}"

# Drop rows with missing target values
data = df.dropna(subset=[target]).copy()
X = data[features]
y = data[target]

{split_line}

preprocessor = ColumnTransformer([
{trans_str}
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", {est_ctor}),
])

model.fit(X_train, y_train)
{metrics_block}
'''


def _build_prediction_schema(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    schema = []
    for col in features:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            non_null = series.dropna()
            median_val = float(non_null.median()) if len(non_null) else 0.0
            min_val = float(non_null.min()) if len(non_null) else 0.0
            max_val = float(non_null.max()) if len(non_null) else 100.0
            schema.append({
                "name": col,
                "kind": "numeric",
                "default": round(median_val, 2),
                "min": round(min_val, 2),
                "max": round(max_val, 2),
                "is_int": bool(pd.api.types.is_integer_dtype(series)),
            })
        else:
            vals = series.dropna().astype(str).value_counts().head(40).index.tolist()
            schema.append({
                "name": col,
                "kind": "categorical",
                "options": vals,
                "default": vals[0] if vals else "",
            })
    return schema


def train_and_evaluate(df: pd.DataFrame, dataset_name: str, config: dict[str, Any]) -> dict[str, Any]:
    task = config.get("task", "classification")
    algorithm = config.get("algorithm", "random_forest")
    features: list[str] = config.get("features") or []
    target: str | None = config.get("target")
    test_size = float(config.get("test_size", 0.2))
    test_size = max(0.1, min(0.5, test_size))
    impute_strategy = config.get("impute_strategy", "median")
    if impute_strategy not in {"median", "mean", "most_frequent"}:
        impute_strategy = "median"
    scale_numeric = bool(config.get("scale_numeric", True))
    random_state = int(config.get("random_state", 42))
    n_clusters = max(2, min(10, int(config.get("n_clusters", 4))))
    max_depth = config.get("max_depth")
    max_depth = int(max_depth) if max_depth not in (None, "", 0) else None

    if not features:
        raise ValueError("Please select at least one feature column.")
    missing_feats = [c for c in features if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Unknown feature column(s): {', '.join(missing_feats)}")

    if task != "clustering":
        if not target or target not in df.columns:
            raise ValueError("Please select a valid target column.")
        if target in features:
            features = [f for f in features if f != target]
            if not features:
                raise ValueError("Target column cannot be the only selected feature.")

    work = df.copy()
    if task != "clustering":
        work = work.dropna(subset=[target]).copy()
        if len(work) < 20:
            raise ValueError(f"Not enough rows with non-null '{target}' (found {len(work)}, need at least 20).")

    # Detect numeric vs categorical columns cleanly (pandas 3.x StringDtype safe).
    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    for col in features:
        if pd.api.types.is_bool_dtype(work[col]):
            work[col] = work[col].astype(int)
            numeric_cols.append(col)
        elif pd.api.types.is_numeric_dtype(work[col]):
            work[col] = pd.to_numeric(work[col], errors="coerce")
            numeric_cols.append(col)
        else:
            work[col] = np.where(work[col].notna(), work[col].astype(str), np.nan)
            work[col] = work[col].astype(object)
            cat_cols.append(col)

    # Guard against mean/median on empty numeric columns.
    if numeric_cols:
        valid_num = [c for c in numeric_cols if work[c].notna().any()]
        if len(valid_num) < len(numeric_cols):
            numeric_cols = valid_num
            features = [f for f in features if f in numeric_cols or f in cat_cols]

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy=impute_strategy))]
    if scale_numeric or task == "clustering" or algorithm in {"logistic_regression", "ridge", "knn"}:
        num_steps.append(("scaler", StandardScaler()))

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    if not transformers:
        raise ValueError("No usable feature columns remain after preprocessing checks.")

    preprocessor = ColumnTransformer(transformers)
    estimator = _make_estimator(task, algorithm, random_state, n_clusters=n_clusters, max_depth=max_depth)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

    X = work[features].copy()
    code_snippet = _build_python_code(
        dataset_name, task, algorithm, target, features, numeric_cols, cat_cols,
        test_size, impute_strategy, scale_numeric, random_state, n_clusters
    )

    if task == "clustering":
        labels = pipeline.fit_predict(X)
        X_proc = pipeline.named_steps["preprocessor"].transform(X)
        if hasattr(X_proc, "toarray"):
            X_proc = X_proc.toarray()

        sil_score = None
        if len(set(labels)) > 1 and len(X_proc) > len(set(labels)):
            sample_n = min(len(X_proc), 2000)
            sil_score = float(silhouette_score(X_proc, labels, sample_size=sample_n, random_state=random_state))

        # 2D PCA projection for scatter plot (cap at 1500 points for crisp UI).
        pca = PCA(n_components=min(2, X_proc.shape[1]), random_state=random_state)
        coords = pca.fit_transform(X_proc)
        if coords.shape[1] == 1:
            coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])
        explained = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_[:2]]
        if len(explained) < 2:
            explained.append(0.0)

        sample_idx = np.linspace(0, len(work) - 1, num=min(len(work), 1200), dtype=int)
        scatter_points = {
            "x": [round(float(coords[i, 0]), 4) for i in sample_idx],
            "y": [round(float(coords[i, 1]), 4) for i in sample_idx],
            "cluster": [int(labels[i]) for i in sample_idx],
            "explained_var": explained,
        }

        # Elbow curve (k=2..8) on up to 2000 samples for speed.
        elbow_data = []
        sub_X = X_proc[sample_idx] if len(X_proc) > 2000 else X_proc
        for k in range(2, min(9, len(sub_X))):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=5)
            km.fit(sub_X)
            elbow_data.append({"k": k, "inertia": round(float(km.inertia_), 2)})

        work["_cluster"] = labels
        counts = work["_cluster"].value_counts().sort_index()
        cluster_counts = [{"cluster": f"Cluster {int(k)}", "count": int(v)} for k, v in counts.items()]

        profiles = []
        for k in sorted(counts.index):
            sub = work[work["_cluster"] == k]
            row: dict[str, Any] = {"cluster": f"Cluster {int(k)}", "size": int(len(sub))}
            for col in numeric_cols[:6]:
                row[col] = round(float(sub[col].mean()), 2) if sub[col].notna().any() else None
            profiles.append(row)

        return {
            "model_id": None,
            "task": "clustering",
            "algorithm": algorithm,
            "algorithm_label": CLUSTERING_MODELS[algorithm],
            "dataset": dataset_name,
            "rows_used": int(len(work)),
            "features": features,
            "numeric_features": numeric_cols,
            "categorical_features": cat_cols,
            "metrics": {
                "clusters": int(n_clusters),
                "silhouette_score": round(sil_score, 4) if sil_score is not None else None,
                "inertia": round(float(pipeline.named_steps["model"].inertia_), 2),
                "pca_variance_pct": round(sum(explained), 1),
            },
            "pca_scatter": scatter_points,
            "elbow": elbow_data,
            "cluster_counts": cluster_counts,
            "cluster_profiles": profiles,
            "python_code": code_snippet,
        }

    # Supervised tasks
    y = work[target].copy()
    stratify = None
    label_encoder = None
    classes: list[str] = []
    if task == "classification":
        y_str = np.asarray(y.astype(str).tolist(), dtype=object)
        vc = pd.Series(y_str).value_counts()
        if vc.shape[0] < 2:
            raise ValueError(f"Target '{target}' has only 1 unique class. Need at least 2 classes for classification.")
        if vc.shape[0] > 20:
            raise ValueError(f"Target '{target}' has {vc.shape[0]} unique classes. Consider Regression instead.")
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_str)
        classes = [str(c) for c in label_encoder.classes_.tolist()]
        y = pd.Series(y_encoded, index=X.index)
        if int(vc.min()) >= 2:
            stratify = y
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]
        if len(y) < 20:
            raise ValueError(f"Target '{target}' is not numeric or has fewer than 20 valid numbers.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    if task == "classification":
        y_train_fit = np.asarray(y_train.tolist(), dtype=int)
        y_test_arr = np.asarray(y_test.tolist(), dtype=int)
    else:
        y_train_fit = np.asarray(y_train.tolist(), dtype=float)
        y_test_arr = np.asarray(y_test.tolist(), dtype=float)
    pipeline.fit(X_train, y_train_fit)
    y_pred = pipeline.predict(X_test)

    model_id = str(uuid.uuid4())[:8]
    prediction_schema = _build_prediction_schema(X, features)
    TRAINED_MODELS[model_id] = {
        "pipeline": pipeline,
        "task": task,
        "target": target,
        "features": features,
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "classes": classes if task == "classification" else None,
        "label_encoder": label_encoder,
    }
    while len(TRAINED_MODELS) > MAX_CACHED_MODELS:
        oldest = next(iter(TRAINED_MODELS))
        del TRAINED_MODELS[oldest]

    feature_importance = _extract_feature_importance(pipeline, numeric_cols, cat_cols)

    if task == "classification":
        y_test_lbl = label_encoder.inverse_transform(y_test_arr)
        y_pred_lbl = label_encoder.inverse_transform(np.asarray(y_pred, dtype=int))
        cm = confusion_matrix(y_test_lbl, y_pred_lbl, labels=classes)
        report_dict = classification_report(y_test_lbl, y_pred_lbl, labels=classes, output_dict=True, zero_division=0)
        report_rows = []
        for cls in classes:
            r = report_dict.get(cls, {})
            report_rows.append({
                "label": cls,
                "precision": round(float(r.get("precision", 0)), 4),
                "recall": round(float(r.get("recall", 0)), 4),
                "f1_score": round(float(r.get("f1-score", 0)), 4),
                "support": int(r.get("support", 0)),
            })

        roc_data = None
        roc_auc_val = None
        if len(classes) == 2 and hasattr(pipeline, "predict_proba"):
            pos_label = classes[1]
            pos_code = int(label_encoder.transform([pos_label])[0])
            model_codes = [int(c) for c in pipeline.classes_]
            pos_idx = model_codes.index(pos_code)
            probs = pipeline.predict_proba(X_test)[:, pos_idx]
            y_bin = (y_test_arr == pos_code).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, probs)
            roc_auc_val = float(roc_auc_score(y_bin, probs))
            # Downsample ROC curve for snappy plotting.
            step = max(1, len(fpr) // 120)
            roc_data = {
                "fpr": [round(float(x), 4) for x in fpr[::step]],
                "tpr": [round(float(x), 4) for x in tpr[::step]],
                "auc": round(roc_auc_val, 4),
                "positive_label": pos_label,
            }

        return {
            "model_id": model_id,
            "task": "classification",
            "algorithm": algorithm,
            "algorithm_label": CLASSIFICATION_MODELS[algorithm],
            "dataset": dataset_name,
            "target": target,
            "rows_used": int(len(X)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "features": features,
            "numeric_features": numeric_cols,
            "categorical_features": cat_cols,
            "metrics": {
                "accuracy": round(float(accuracy_score(y_test_lbl, y_pred_lbl)), 4),
                "precision": round(float(precision_score(y_test_lbl, y_pred_lbl, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test_lbl, y_pred_lbl, average="weighted", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test_lbl, y_pred_lbl, average="weighted", zero_division=0)), 4),
                "roc_auc": round(roc_auc_val, 4) if roc_auc_val is not None else None,
            },
            "classes": classes,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_rows,
            "roc_curve": roc_data,
            "feature_importance": feature_importance,
            "prediction_schema": prediction_schema,
            "python_code": code_snippet,
        }

    # Regression metrics & plots
    rmse = float(np.sqrt(mean_squared_error(y_test_arr, y_pred)))
    mae = float(mean_absolute_error(y_test_arr, y_pred))
    r2 = float(r2_score(y_test_arr, y_pred))
    residuals = (y_test_arr - y_pred)

    n_plot = min(len(y_test_arr), 500)
    idx = np.linspace(0, len(y_test_arr) - 1, num=n_plot, dtype=int)

    return {
        "model_id": model_id,
        "task": "regression",
        "algorithm": algorithm,
        "algorithm_label": REGRESSION_MODELS[algorithm],
        "dataset": dataset_name,
        "target": target,
        "rows_used": int(len(X)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features": features,
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "metrics": {
            "r2_score": round(r2, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
        },
        "actual_vs_predicted": {
            "actual": [round(float(y_test_arr[i]), 3) for i in idx],
            "predicted": [round(float(y_pred[i]), 3) for i in idx],
            "residuals": [round(float(residuals[i]), 3) for i in idx],
        },
        "feature_importance": feature_importance,
        "prediction_schema": prediction_schema,
        "python_code": code_snippet,
    }


def predict_single(model_id: str, values: dict[str, Any]) -> dict[str, Any]:
    bundle = TRAINED_MODELS.get(model_id)
    if not bundle:
        raise ValueError("Trained model not found or expired. Please train the model again.")

    row: dict[str, Any] = {}
    for col in bundle["features"]:
        val = values.get(col)
        if col in bundle["numeric_features"]:
            try:
                row[col] = float(val) if val not in (None, "") else np.nan
            except (TypeError, ValueError):
                row[col] = np.nan
        else:
            row[col] = str(val) if val not in (None, "") else np.nan

    df_in = pd.DataFrame([row])
    pipeline = bundle["pipeline"]
    pred = pipeline.predict(df_in)[0]
    le = bundle.get("label_encoder")

    if bundle["task"] == "classification" and le is not None:
        pred_label = str(le.inverse_transform([int(pred)])[0])
    elif bundle["task"] == "regression":
        pred_label = round(float(pred), 4)
    else:
        pred_label = str(pred)

    result: dict[str, Any] = {
        "target": bundle["target"],
        "task": bundle["task"],
        "prediction": pred_label,
    }

    if bundle["task"] == "classification" and hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df_in)[0]
        if le is not None:
            class_labels = [str(c) for c in le.inverse_transform([int(c) for c in pipeline.classes_])]
        else:
            class_labels = [str(c) for c in pipeline.classes_]
        result["probabilities"] = sorted(
            [{"label": cls, "probability": round(float(p), 4)} for cls, p in zip(class_labels, probs)],
            key=lambda x: x["probability"],
            reverse=True,
        )
    return result
