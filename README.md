# SkillBuild AI & ML Dataset Studio

A local, offline-ready Python web app built with **FastAPI**, **pandas**, **scikit-learn**, and **Plotly** to make exploring, visualizing, and running AI/ML on the datasets in `datasets/` effortless.

## Features

- **Overview Dashboard**: KPIs, dataset cards, auto-joined `merged_orders` ML dataset (`orders` + `customers` + `products` + engineered features), and one-click ML recipes.
- **CSV Upload & Export**: Upload any new `.csv` file straight into `datasets/`, or export cleaned CSVs (dropping duplicates/missing values).
- **Data Explorer**: Search, sort, paginate, inspect column profiles, and view descriptions from `data_dictionary.csv`.
- **Visual EDA**: Interactive Plotly charts (Histogram, Bar, Scatter, Box, Time Series, Correlation Heatmap) served locally — works 100% offline.
- **No-Code ML Studio**:
  - Classification (`Random Forest`, `Logistic Regression`, `Gradient Boosting`, `Decision Tree`, `KNN`)
  - Regression (`Random Forest`, `Linear Regression`, `Ridge`, `Gradient Boosting`, `Decision Tree`)
  - Clustering (`K-Means` with 2D PCA projection & Elbow curve)
  - Confusion matrix, ROC curve, feature importance, residual plots, **live prediction tester**, and **generated standalone Python code** you can copy into Jupyter notebooks.
- **AI Insights & Q&A**: Grounded natural-language analytics computed directly with `pandas` (no API key required).
- **Light & Dark Mode** toggle.

## Run Locally

Double-click `run.bat`, or run in PowerShell/Terminal:

```powershell
python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

If running on a fresh Python environment:

```powershell
pip install -r requirements.txt
```

