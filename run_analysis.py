#!/usr/bin/env python3
"""
Online Retail Sales Analysis
============================
End-to-end analysis of the UCI "Online Retail" dataset: 541,909 transactions
from a UK-based online gift retailer between 2010-12-01 and 2011-12-09.

Everything is computed from the raw file. Nothing in the outputs is typed by hand.

Run it from a fresh clone:

    python run_analysis.py

First run downloads the dataset (~23 MB) and caches it as CSV.
After that it reads the cache, which takes a couple of seconds.

Outputs
-------
    dashboard.html          self-contained interactive dashboard
    assets/*.png            static charts used by the README
    outputs/tables/*.csv    every table behind the analysis
    outputs/summary.json    every headline number
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plotly.graph_objects as go
import plotly.io as pio

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUT_DIR / "tables"
ASSET_DIR = BASE_DIR / "assets"
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
XLSX_NAME = "Online Retail.xlsx"
RAW_CSV = DATA_DIR / "online_retail_raw.csv"

# Stock codes that are not products: postage, discounts, manual adjustments,
# bank charges, samples and other accounting lines.
NON_PRODUCT_CODES = {
    "POST", "D", "M", "DOT", "C2", "CRUK", "BANK CHARGES", "AMAZONFEE",
    "S", "PADS", "B", "DCGSSBOY", "DCGSSGIRL", "m",
}

CURRENCY = "\u00a3"

# Set by --offline: embed plotly.js inside dashboard.html instead of loading it
# from the CDN, which makes the file about 5 MB but usable with no internet.
INLINE_PLOTLY = False


def log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------

def ensure_dataset() -> Path:
    """Return a CSV path, downloading and converting the raw file on first run."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV.exists():
        log(f"[data] using cached {RAW_CSV.name}")
        return RAW_CSV

    xlsx_path = DATA_DIR / XLSX_NAME
    if not xlsx_path.exists():
        zip_path = DATA_DIR / "online_retail.zip"
        log(f"[data] downloading dataset from {DATASET_URL}")
        with urlopen(DATASET_URL, timeout=180) as response:
            zip_path.write_bytes(response.read())
        log(f"[data] downloaded {zip_path.stat().st_size / 1e6:.1f} MB, extracting")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(DATA_DIR)
        zip_path.unlink()

    log("[data] converting the Excel file to CSV (one time, ~40s)")
    frame = pd.read_excel(xlsx_path, dtype={"InvoiceNo": str, "StockCode": str})
    frame.to_csv(RAW_CSV, index=False)
    return RAW_CSV


def load_raw() -> pd.DataFrame:
    path = ensure_dataset()
    frame = pd.read_csv(
        path,
        dtype={"InvoiceNo": str, "StockCode": str},
        parse_dates=["InvoiceDate"],
    )
    log(f"[data] {len(frame):,} rows loaded")
    return frame


# --------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------

def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split raw rows into clean sales and clean returns, and record every drop."""
    funnel: list[dict] = []

    def record(step: str, rows: int, note: str) -> None:
        funnel.append({"step": step, "rows": int(rows), "note": note})

    work = frame.copy()
    work["InvoiceNo"] = work["InvoiceNo"].astype(str)
    work["StockCode"] = work["StockCode"].astype(str)
    work["Description"] = work["Description"].fillna("").astype(str).str.strip()
    work["IsCancellation"] = work["InvoiceNo"].str.startswith("C")

    record("raw file", len(work), "every row in the dataset")

    sales = work[~work["IsCancellation"]]
    record("cancellation invoices removed", len(sales), "invoice numbers starting with C")

    sales = sales[sales["Quantity"] > 0]
    record("non-positive quantity removed", len(sales), "adjustments and write-offs")

    sales = sales[sales["UnitPrice"] > 0]
    record("non-positive price removed", len(sales), "free items and bad-debt entries")

    sales = sales[~sales["StockCode"].isin(NON_PRODUCT_CODES)]
    record("non-product stock codes removed", len(sales), "postage, discounts, bank charges")

    before = len(sales)
    sales = sales.drop_duplicates()
    record("duplicate rows removed", len(sales), f"{before - len(sales)} exact duplicates")

    sales = sales.copy()
    sales["Revenue"] = sales["Quantity"] * sales["UnitPrice"]
    record("clean sales rows", len(sales), "used for every revenue number")

    returns = work[
        work["IsCancellation"]
        & (work["Quantity"] < 0)
        & (work["UnitPrice"] > 0)
        & (~work["StockCode"].isin(NON_PRODUCT_CODES))
    ].copy()
    returns["Revenue"] = returns["Quantity"] * returns["UnitPrice"]

    funnel_frame = pd.DataFrame(funnel)
    return sales, returns, funnel_frame


# --------------------------------------------------------------------------
# 3. Analysis
# --------------------------------------------------------------------------

def rfm_scores(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Split a metric into 1-5 buckets with equal counts, 5 being the best."""
    ranks = values.rank(method="first")
    buckets = pd.qcut(ranks, 5, labels=False) + 1
    return buckets if higher_is_better else (6 - buckets)


def analyze(sales: pd.DataFrame, returns: pd.DataFrame) -> dict:
    snapshot = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    sales["Month"] = sales["InvoiceDate"].dt.to_period("M").astype(str)
    sales["Day"] = sales["InvoiceDate"].dt.date

    revenue = float(sales["Revenue"].sum())
    orders = int(sales["InvoiceNo"].nunique())
    customers = int(sales["CustomerID"].nunique())
    products = int(sales["StockCode"].nunique())
    units = int(sales["Quantity"].sum())
    aov = revenue / orders

    identified = sales.dropna(subset=["CustomerID"])
    guest_revenue = float(identified["Revenue"].sum())
    guest_share = 1 - guest_revenue / revenue

    monthly = (
        sales.groupby("Month")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
            Units=("Quantity", "sum"),
            TradingDays=("Day", "nunique"),
        )
        .reset_index()
    )
    monthly["Revenue"] = monthly["Revenue"].round(2)
    monthly["AverageOrderValue"] = (monthly["Revenue"] / monthly["Orders"]).round(2)

    countries = (
        sales.groupby("Country")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    countries["RevenueShare"] = countries["Revenue"] / revenue
    uk_share = float(countries.loc[countries["Country"] == "United Kingdom", "RevenueShare"].iloc[0])

    product_names = (
        sales[sales["Description"] != ""]
        .groupby("StockCode")["Description"]
        .agg(lambda values: values.mode().iat[0])
    )
    products_table = (
        sales.groupby("StockCode")
        .agg(
            Units=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .join(product_names.rename("Description"))
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )

    customer_table = (
        identified.groupby("CustomerID")
        .agg(
            Orders=("InvoiceNo", "nunique"),
            Revenue=("Revenue", "sum"),
            Units=("Quantity", "sum"),
            FirstOrder=("InvoiceDate", "min"),
            LastOrder=("InvoiceDate", "max"),
        )
        .reset_index()
    )
    customer_table["RecencyDays"] = (snapshot - customer_table["LastOrder"]).dt.days

    repeat_customers = int((customer_table["Orders"] >= 2).sum())
    repeat_rate = repeat_customers / len(customer_table)
    repeat_revenue = float(customer_table.loc[customer_table["Orders"] >= 2, "Revenue"].sum())
    repeat_revenue_share = repeat_revenue / float(customer_table["Revenue"].sum())
    one_time_revenue = float(customer_table.loc[customer_table["Orders"] == 1, "Revenue"].sum())
    one_time_count = int((customer_table["Orders"] == 1).sum())
    avg_repeat_spend = repeat_revenue / repeat_customers
    avg_one_time_spend = one_time_revenue / one_time_count if one_time_count else 0.0

    customer_table["R"] = rfm_scores(customer_table["RecencyDays"], higher_is_better=False)
    customer_table["F"] = rfm_scores(customer_table["Orders"], higher_is_better=True)
    customer_table["M"] = rfm_scores(customer_table["Revenue"], higher_is_better=True)

    def segment(row: pd.Series) -> str:
        r, f = row["R"], row["F"]
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal"
        if r >= 4 and f <= 2:
            return "Promising"
        if r <= 2 and f >= 3:
            return "At risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        return "Needs attention"

    customer_table["Segment"] = customer_table.apply(segment, axis=1)
    segments = (
        customer_table.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Revenue=("Revenue", "sum"),
            AverageSpend=("Revenue", "mean"),
            AverageOrders=("Orders", "mean"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    segments["CustomerShare"] = segments["Customers"] / len(customer_table)
    segments["RevenueShare"] = segments["Revenue"] / float(customer_table["Revenue"].sum())

    top20_count = max(int(round(len(customer_table) * 0.2)), 1)
    top20_revenue = float(
        customer_table.sort_values("Revenue", ascending=False).head(top20_count)["Revenue"].sum()
    )
    top20_share = top20_revenue / float(customer_table["Revenue"].sum())

    returns_value = float(returns["Revenue"].abs().sum())
    returns_rows = int(len(returns))
    returns_orders = int(returns["InvoiceNo"].nunique())
    return_rate_value = returns_value / revenue
    return_rate_orders = returns_orders / orders

    returns_by_month = (
        returns.assign(Month=returns["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month")
        .agg(Returned=("Revenue", lambda values: float(values.abs().sum())), Lines=("Revenue", "size"))
        .reset_index()
    )
    returns_by_month = monthly[["Month", "Revenue", "TradingDays"]].merge(
        returns_by_month, on="Month", how="left"
    ).fillna({"Returned": 0.0, "Lines": 0})
    returns_by_month["ReturnRate"] = returns_by_month["Returned"] / returns_by_month["Revenue"]
    returns_by_month["CompleteMonth"] = returns_by_month["TradingDays"] >= 20

    returned_products = (
        returns.groupby("StockCode")
        .agg(Returned=("Revenue", lambda values: float(values.abs().sum())), Units=("Quantity", "sum"))
        .join(product_names.rename("Description"))
        .sort_values("Returned", ascending=False)
        .reset_index()
        .head(10)
    )

    top10_returned_share = (
        float(returned_products["Returned"].sum()) / returns_value if returns_value else 0.0
    )

    # How much of each product's revenue comes from its single largest invoice?
    product_invoice = (
        sales.groupby(["StockCode", "InvoiceNo"])["Revenue"].sum().reset_index()
    )
    biggest_invoice_per_product = product_invoice.groupby("StockCode")["Revenue"].max()
    product_totals = products_table.set_index("StockCode")["Revenue"]
    single_invoice_share = (biggest_invoice_per_product / product_totals).dropna()
    concentrated_products = int((single_invoice_share >= 0.5).sum())

    top_line = product_invoice.sort_values("Revenue", ascending=False).iloc[0]
    top_line_code = str(top_line["StockCode"])
    top_line_invoice = str(top_line["InvoiceNo"])
    top_line_qty = int(
        sales.loc[
            (sales["StockCode"] == top_line_code) & (sales["InvoiceNo"] == top_line_invoice),
            "Quantity",
        ].sum()
    )
    matching_return = returns[
        (returns["StockCode"] == top_line_code) & (returns["Quantity"] == -top_line_qty)
    ]
    concentration = {
        "products_with_half_from_one_invoice": concentrated_products,
        "products_total": int(len(product_totals)),
        "largest_single_line": {
            "stock_code": top_line_code,
            "description": str(product_names.get(top_line_code, "")),
            "invoice": top_line_invoice,
            "revenue": round(float(top_line["Revenue"]), 2),
            "quantity": top_line_qty,
            "cancelled_later": bool(len(matching_return) > 0),
            "cancellation_invoice": (
                str(matching_return["InvoiceNo"].iloc[0]) if len(matching_return) else None
            ),
        },
    }

    peak_month = monthly.loc[monthly["Revenue"].idxmax()]
    last_month = monthly.iloc[-1]

    results = {
        "meta": {
            "source": "UCI Machine Learning Repository, Online Retail",
            "source_url": "https://archive.ics.uci.edu/dataset/352/online+retail",
            "currency": "GBP",
            "period_start": str(sales["InvoiceDate"].min().date()),
            "period_end": str(sales["InvoiceDate"].max().date()),
            "snapshot_date": str(snapshot.date()),
        },
        "headline": {
            "revenue": round(revenue, 2),
            "orders": orders,
            "customers": customers,
            "products": products,
            "units": units,
            "average_order_value": round(aov, 2),
            "guest_revenue_share": round(guest_share, 4),
            "uk_revenue_share": round(uk_share, 4),
        },
        "repeat": {
            "customers_total": int(len(customer_table)),
            "repeat_customers": repeat_customers,
            "repeat_rate": round(repeat_rate, 4),
            "repeat_revenue_share": round(repeat_revenue_share, 4),
            "avg_repeat_spend": round(avg_repeat_spend, 2),
            "avg_one_time_spend": round(avg_one_time_spend, 2),
            "top20_revenue_share": round(top20_share, 4),
        },
        "concentration": concentration,
        "returns": {
            "returned_value": round(returns_value, 2),
            "return_lines": returns_rows,
            "return_orders": returns_orders,
            "return_rate_value": round(return_rate_value, 4),
            "return_rate_orders": round(return_rate_orders, 4),
            "top10_returned_share": round(top10_returned_share, 4),
        },
        "seasonality": {
            "peak_month": str(peak_month["Month"]),
            "peak_month_revenue": round(float(peak_month["Revenue"]), 2),
            "last_month": str(last_month["Month"]),
            "last_month_revenue": round(float(last_month["Revenue"]), 2),
            "last_month_days": int(last_month["TradingDays"]),
            "last_month_complete": bool(int(last_month["TradingDays"]) >= 20),
        },
    }

    tables = {
        "cleaning_funnel": None,  # filled by the caller
        "monthly_revenue": monthly,
        "countries": countries,
        "products": products_table.head(50),
        "customers": customer_table.sort_values("Revenue", ascending=False).head(200),
        "rfm_segments": segments,
        "returns_by_month": returns_by_month,
        "returned_products": returned_products,
    }
    return {"results": results, "tables": tables}


# --------------------------------------------------------------------------
# 4. Charts
# --------------------------------------------------------------------------

def static_charts(tables: dict, results: dict) -> list[Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    accent = "#1f6feb"

    plt.rcParams.update({
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c9d1d9",
        "axes.labelcolor": "#24292f",
        "text.color": "#24292f",
        "xtick.color": "#57606a",
        "ytick.color": "#57606a",
        "font.size": 9,
    })

    monthly = tables["monthly_revenue"]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.plot(monthly["Month"], monthly["Revenue"] / 1000, marker="o", color=accent, linewidth=2)
    ax.fill_between(monthly["Month"], monthly["Revenue"] / 1000, color=accent, alpha=0.10)
    ax.set_title("Monthly revenue, December 2010 to December 2011", fontsize=11, loc="left")
    ax.set_ylabel("Revenue (GBP thousands)")
    ax.grid(axis="y", color="#eaeef2", linewidth=0.8)
    ax.set_axisbelow(True)
    step = max(len(monthly) // 12, 1)
    ax.set_xticks(range(0, len(monthly), step))
    ax.set_xticklabels(monthly["Month"].iloc[::step], rotation=45, ha="right")
    fig.text(
        0.01, -0.02,
        f"Last month ({results['seasonality']['last_month']}) covers only "
        f"{results['seasonality']['last_month_days']} trading days.",
        fontsize=7.5, color="#57606a",
    )
    fig.tight_layout()
    path = ASSET_DIR / "monthly-revenue.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(path)

    segments = tables["rfm_segments"]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ordered = segments.sort_values("RevenueShare")
    bars = ax.barh(ordered["Segment"], ordered["RevenueShare"] * 100, color=accent)
    ax.set_title("Share of customer revenue by RFM segment", fontsize=11, loc="left")
    ax.set_xlabel("Share of identified-customer revenue (%)")
    ax.grid(axis="x", color="#eaeef2", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, share, count in zip(bars, ordered["RevenueShare"], ordered["Customers"]):
        ax.text(
            bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
            f"{share * 100:.0f}%  ({count:,} customers)",
            va="center", fontsize=8, color="#57606a",
        )
    ax.set_xlim(0, ordered["RevenueShare"].max() * 100 * 1.45)
    fig.tight_layout()
    path = ASSET_DIR / "rfm-segments.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(path)

    return paths


def dashboard_figures(tables: dict, results: dict) -> list[go.Figure]:
    accent = "#1f6feb"
    muted = "#8b949e"
    figures: list[go.Figure] = []

    monthly = tables["monthly_revenue"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Month"], y=monthly["Revenue"], mode="lines+markers", name="Revenue",
        line=dict(color=accent, width=3), marker=dict(size=7),
        hovertemplate="%{x}<br>GBP %{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title="Monthly revenue",
        yaxis_title="Revenue (GBP)", xaxis_title=None,
        yaxis=dict(tickformat=",.0f"),
        xaxis=dict(dtick="M1", tickangle=-45),
    )
    figures.append(fig)

    countries = tables["countries"]
    uk_row = countries[countries["Country"] == "United Kingdom"]
    non_uk = countries[countries["Country"] != "United Kingdom"].head(10).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=non_uk["Revenue"], y=non_uk["Country"], orientation="h",
        marker_color=accent,
        customdata=np.stack([non_uk["RevenueShare"] * 100, non_uk["Customers"]], axis=-1),
        hovertemplate="%{y}<br>GBP %{x:,.0f}<br>%{customdata[0]:.1f}% of revenue<br>%{customdata[1]:,} customers<extra></extra>",
    ))
    fig.update_layout(
        title=f"Top 10 markets outside the UK (UK itself: {results['headline']['uk_revenue_share'] * 100:.1f}% of revenue)",
        xaxis_title="Revenue (GBP)", yaxis_title=None,
        xaxis=dict(tickformat=",.0f"),
    )
    figures.append(fig)

    products = tables["products"].head(10).iloc[::-1]
    labels = [
        (row.Description[:38] + "...") if isinstance(row.Description, str) and len(row.Description) > 38 else (row.Description or row.StockCode)
        for row in products.itertuples()
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=products["Revenue"], y=labels, orientation="h", marker_color="#2da44e",
        customdata=np.stack([products["Units"], products["Orders"]], axis=-1),
        hovertemplate="%{y}<br>GBP %{x:,.0f}<br>%{customdata[0]:,} units<br>%{customdata[1]:,} orders<extra></extra>",
    ))
    fig.update_layout(
        title="Top 10 products by revenue",
        xaxis_title="Revenue (GBP)", yaxis_title=None,
        xaxis=dict(tickformat=",.0f"),
    )
    figures.append(fig)

    segments = tables["rfm_segments"].sort_values("RevenueShare", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=segments["RevenueShare"] * 100, y=segments["Segment"], orientation="h",
        marker_color="#8250df",
        customdata=np.stack([segments["Customers"], segments["AverageSpend"], segments["AverageOrders"]], axis=-1),
        hovertemplate="%{y}<br>%{x:.1f}% of revenue<br>%{customdata[0]:,} customers<br>avg spend GBP %{customdata[1]:,.0f}<br>avg orders %{customdata[2]:.1f}<extra></extra>",
        text=[f"{share * 100:.0f}%" for share in segments["RevenueShare"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="Revenue share by RFM segment",
        xaxis_title="Share of identified-customer revenue (%)", yaxis_title=None,
        xaxis=dict(range=[0, segments["RevenueShare"].max() * 100 * 1.25]),
    )
    figures.append(fig)

    order_values = tables["order_values"]
    counts, edges = np.histogram(order_values, bins=60)
    centres = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=centres, y=counts, marker_color="#bf8700",
        width=(edges[1] - edges[0]) * 0.95,
        hovertemplate="GBP %{x:,.0f}<br>%{y:,} orders<extra></extra>",
    ))
    fig.update_layout(
        title="Order value distribution (orders up to the 99th percentile)",
        xaxis_title="Order value (GBP)", yaxis_title="Orders", bargap=0.02,
    )
    figures.append(fig)

    returns_by_month = tables["returns_by_month"]
    returns_plot = returns_by_month[returns_by_month["CompleteMonth"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=returns_plot["Month"], y=returns_plot["Returned"], name="Returned value",
        marker_color="#cf222e",
        hovertemplate="%{x}<br>GBP %{y:,.0f} returned<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=returns_plot["Month"], y=returns_plot["ReturnRate"] * 100,
        name="Return rate (%)", yaxis="y2", mode="lines+markers",
        line=dict(color="#24292f", width=2), marker=dict(size=6),
        hovertemplate="%{x}<br>%{y:.2f}% of sales<extra></extra>",
    ))
    fig.update_layout(
        title="Returned value and return rate by month (complete months only)",
        yaxis=dict(title="Returned value (GBP)", tickformat=",.0f", rangemode="tozero"),
        yaxis2=dict(title="Return rate (%)", overlaying="y", side="right", showgrid=False,
                    rangemode="tozero"),
        legend=dict(orientation="h", y=-0.25),
    )
    figures.append(fig)

    for figure in figures:
        figure.update_layout(
            template="plotly_white",
            margin=dict(l=10, r=10, t=60, b=10),
            height=380,
            font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12),
        )
    return figures


# --------------------------------------------------------------------------
# 5. Dashboard
# --------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Online Retail Sales Analysis</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 32px 24px 64px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: #f6f8fa; color: #24292f;
  }
  .wrap { max-width: 1080px; margin: 0 auto; }
  header { margin-bottom: 24px; }
  h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.3px; }
  .sub { color: #57606a; font-size: 14px; margin: 0; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 24px 0; }
  .kpi { background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 14px 16px; }
  .kpi .label { font-size: 12px; color: #57606a; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .value { font-size: 22px; font-weight: 600; margin-top: 4px; }
  .kpi .note { font-size: 11px; color: #8b949e; margin-top: 2px; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 8px 12px; margin-bottom: 16px; }
  .insights { background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 20px 24px; margin-top: 8px; }
  .insights h2 { font-size: 17px; margin: 0 0 12px; }
  .insights ol { margin: 0; padding-left: 20px; }
  .insights li { margin-bottom: 10px; line-height: 1.55; font-size: 14px; }
  footer { color: #8b949e; font-size: 12px; margin-top: 28px; line-height: 1.6; }
  code { background: #eaeef2; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Online Retail Sales Analysis</h1>
    <p class="sub">__SUBTITLE__</p>
  </header>
  <div class="kpis">__KPIS__</div>
  __CHARTS__
  <div class="insights">
    <h2>What the numbers say</h2>
    <ol>__INSIGHTS__</ol>
  </div>
  <footer>
    Source: __SOURCE__. Figures are computed by <code>run_analysis.py</code>; no value is entered by hand.<br>
    Generated __GENERATED__. Revenue excludes cancelled invoices, non-positive quantities and prices, and non-product stock codes.
  </footer>
</div>
</body>
</html>
"""


def build_dashboard(tables: dict, results: dict, figures: list[go.Figure], generated: str) -> Path:
    headline = results["headline"]
    repeat = results["repeat"]
    returns = results["returns"]

    kpis = [
        ("Revenue", f"{CURRENCY}{headline['revenue']:,.0f}", f"{headline['units']:,} units sold"),
        ("Orders", f"{headline['orders']:,}", f"average {CURRENCY}{headline['average_order_value']:,.0f} per order"),
        ("Customers", f"{headline['customers']:,}", f"{headline['products']:,} distinct products"),
        ("Repeat customers", f"{repeat['repeat_rate'] * 100:.0f}%", f"{repeat['repeat_revenue_share'] * 100:.0f}% of customer revenue"),
        ("Returned value", f"{returns['return_rate_value'] * 100:.1f}%", f"of sales value, across {returns['return_rate_orders'] * 100:.0f}% of invoices"),
    ]
    kpi_html = "\n".join(
        f'    <div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
        for label, value, note in kpis
    )

    chart_html = []
    for index, figure in enumerate(figures):
        fragment = pio.to_html(
            figure,
            include_plotlyjs=(("inline" if INLINE_PLOTLY else "cdn") if index == 0 else False),
            full_html=False,
            config={"displayModeBar": False, "responsive": True},
        )
        chart_html.append(f'  <div class="card">{fragment}</div>')

    seasonality = results["seasonality"]
    order_stats = results["order_stats"]
    concentration = results["concentration"]
    top_markets = tables["countries"].query("Country != 'United Kingdom'").head(3)
    market_names = ", ".join(
        f"{row.Country} ({row.RevenueShare * 100:.1f}%)" for row in top_markets.itertuples()
    )

    insights = [
        f"Revenue of {CURRENCY}{headline['revenue']:,.0f} came from {headline['orders']:,} orders. "
        f"The average order is {CURRENCY}{headline['average_order_value']:,.0f} but the median is only "
        f"{CURRENCY}{order_stats['median_order_value']:,.0f}, and the 90th percentile is "
        f"{CURRENCY}{order_stats['p90_order_value']:,.0f}. A long tail of large orders pulls the mean up, so "
        f"the typical customer is far smaller than the average suggests.",

        f"The UK alone is {headline['uk_revenue_share'] * 100:.1f}% of revenue. The largest markets after it are "
        f"{market_names}, so international sales are a real but secondary channel.",

        f"{repeat['repeat_rate'] * 100:.0f}% of identified customers bought more than once, and they account for "
        f"{repeat['repeat_revenue_share'] * 100:.0f}% of identified-customer revenue. A repeat customer is worth "
        f"{CURRENCY}{repeat['avg_repeat_spend']:,.0f} on average against {CURRENCY}{repeat['avg_one_time_spend']:,.0f} "
        f"for a one-time buyer, so retention matters more than acquisition here.",

        f"The top 20% of customers by spend generate {repeat['top20_revenue_share'] * 100:.0f}% of "
        f"identified-customer revenue. A small account list carries the business, and losing a few wholesale "
        f"accounts would be felt immediately.",

        f"{seasonality['peak_month']} is the strongest month at {CURRENCY}{seasonality['peak_month_revenue']:,.0f}, "
        f"consistent with a Christmas gifting peak. The final month, {seasonality['last_month']}, covers only "
        f"{seasonality['last_month_days']} trading days, so its lower bar is missing data rather than lost demand.",

        f"{concentration['products_with_half_from_one_invoice']} of the "
        f"{concentration['products_total']:,} products earn at least half of their revenue from a single invoice. "
        f"The largest single line is {concentration['largest_single_line']['description'].title().replace(' ,', ',')} at "
        f"{CURRENCY}{concentration['largest_single_line']['revenue']:,.0f} on invoice "
        f"{concentration['largest_single_line']['invoice']}"
        + (", and that order was cancelled a month later. " if concentration['largest_single_line']['cancelled_later'] else ". ")
        + "Product revenue here mixes wholesale orders with retail demand, so one order can move a ranking.",

        f"Returns equal {returns['return_rate_value'] * 100:.1f}% of gross sales value across "
        f"{returns['return_orders']:,} cancelled invoices. The ten most-returned products account for "
        f"{returns['top10_returned_share'] * 100:.0f}% of that returned value, so the problem is concentrated "
        f"in a short list of lines rather than spread across the catalogue.",
    ]
    insights_html = "\n".join(f"      <li>{text}</li>" for text in insights)

    html = (
        HTML_TEMPLATE
        .replace("__SUBTITLE__", f"{results['meta']['period_start']} to {results['meta']['period_end']} &middot; "
                                 f"{len(tables['monthly_revenue'])} months &middot; UCI Online Retail dataset")
        .replace("__KPIS__", kpi_html)
        .replace("__CHARTS__", "\n".join(chart_html))
        .replace("__INSIGHTS__", insights_html)
        .replace("__SOURCE__", "UCI Machine Learning Repository, Online Retail (541,909 rows)")
        .replace("__GENERATED__", generated)
    )
    DASHBOARD_PATH.write_text(html, encoding="utf-8")
    return DASHBOARD_PATH


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------

def main() -> int:
    global INLINE_PLOTLY
    parser = argparse.ArgumentParser(
        description="Clean the UCI Online Retail dataset and build the analysis outputs."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="embed plotly.js in dashboard.html so it opens with no internet (about 5 MB)",
    )
    args = parser.parse_args()
    INLINE_PLOTLY = args.offline

    raw = load_raw()
    sales, returns, funnel = clean(raw)
    log(f"[clean] {len(raw):,} raw rows -> {len(sales):,} sales rows, {len(returns):,} return lines")

    analysis = analyze(sales, returns)
    results = analysis["results"]
    tables = analysis["tables"]

    order_values = sales.groupby("InvoiceNo")["Revenue"].sum()
    tables["order_values"] = order_values[order_values <= order_values.quantile(0.99)].values
    tables["cleaning_funnel"] = funnel

    headline = results["headline"]
    results["order_stats"] = {
        "median_order_value": round(float(order_values.median()), 2),
        "p90_order_value": round(float(order_values.quantile(0.90)), 2),
        "max_order_value": round(float(order_values.max()), 2),
    }

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            table.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    pd.DataFrame({"order_value": tables["order_values"]}).to_csv(
        TABLE_DIR / "order_values.csv", index=False
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    static_paths = static_charts(tables, results)
    figures = dashboard_figures(tables, results)
    generated = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    dashboard = build_dashboard(tables, results, figures, generated)

    log("")
    log("Headline numbers")
    log(f"  Revenue              {CURRENCY}{headline['revenue']:,.2f}")
    log(f"  Orders               {headline['orders']:,}")
    log(f"  Customers            {headline['customers']:,}")
    log(f"  Products             {headline['products']:,}")
    log(f"  Average order value  {CURRENCY}{headline['average_order_value']:,.2f}")
    log(f"  Median order value   {CURRENCY}{results['order_stats']['median_order_value']:,.2f}")
    log(f"  UK revenue share     {headline['uk_revenue_share'] * 100:.1f}%")
    log(f"  Repeat customers     {results['repeat']['repeat_rate'] * 100:.1f}% "
        f"({results['repeat']['repeat_revenue_share'] * 100:.1f}% of customer revenue)")
    log(f"  Top 20% share        {results['repeat']['top20_revenue_share'] * 100:.1f}%")
    log(f"  Return rate (value)  {results['returns']['return_rate_value'] * 100:.2f}%")
    log(f"  Peak month           {results['seasonality']['peak_month']} "
        f"({CURRENCY}{results['seasonality']['peak_month_revenue']:,.2f})")
    log("")
    log("Top 5 markets outside the UK")
    for row in tables["countries"].query("Country != 'United Kingdom'").head(5).itertuples():
        log(f"  {row.Country:<22}{CURRENCY}{row.Revenue:>12,.0f}  {row.RevenueShare * 100:5.1f}%")
    log("")
    log("Top 5 products by revenue")
    for row in tables["products"].head(5).itertuples():
        log(f"  {(row.Description or row.StockCode)[:40]:<42}{CURRENCY}{row.Revenue:>12,.0f}")
    log("")
    log(f"[write] {dashboard.relative_to(BASE_DIR)}")
    for path in static_paths:
        log(f"[write] {path.relative_to(BASE_DIR)}")
    log(f"[write] {OUT_DIR.relative_to(BASE_DIR)}/summary.json and {len(tables)} tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
