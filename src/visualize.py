"""Generate publication-quality Matplotlib/Seaborn visual reports and an HTML summary."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE_MAIN = ["#1B4965", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#6D597A"]
COND_ORDER = ["Excellent", "Good", "Fair", "Needs Work"]
COND_PALETTE = {
    "Excellent": "#2A9D8F",
    "Good": "#1B4965",
    "Fair": "#E9C46A",
    "Needs Work": "#E76F51",
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFC",
            "axes.edgecolor": "#D0D7DE",
            "grid.color": "#EAECEF",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )


def plot_data_quality_audit(
    df_clean: pd.DataFrame,
    df_pre_outlier: pd.DataFrame,
    summary: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Visualize missing values before/after cleaning and outlier/duplicate impact."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Data Quality Audit: Before vs. After Preprocessing",
        fontsize=16,
        fontweight="bold",
        y=0.98,
        color="#1F2937",
    )

    # Panel A: Missing values before vs after
    raw_miss = summary["standardized_missing_counts"]
    final_miss = summary["final_missing_counts"]
    raw_rows = summary["raw_rows"]
    final_rows = summary["final_rows"]

    cols_to_show = [c for c in raw_miss.keys() if raw_miss[c] > 0 and c != "renovation_year"]
    cols_to_show = sorted(cols_to_show, key=lambda c: raw_miss[c])

    before_pct = [raw_miss[c] / raw_rows * 100 for c in cols_to_show]
    after_pct = [final_miss.get(c, 0) / final_rows * 100 for c in cols_to_show]

    y = np.arange(len(cols_to_show))
    height = 0.38
    axes[0].barh(y - height / 2, before_pct, height=height, color="#E76F51", label="Before Cleaning (%)")
    axes[0].barh(y + height / 2, after_pct, height=height, color="#2A9D8F", label="After Imputation (%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([c.replace("_", " ").title() for c in cols_to_show])
    axes[0].set_xlabel("Missing Values (%)")
    axes[0].set_title("Missingness Eliminated Across Core Features")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].set_xlim(0, max(before_pct) * 1.25)

    for idx, val in enumerate(before_pct):
        axes[0].text(val + 0.18, idx - height / 2, f"{val:.1f}%", va="center", fontsize=8.5, color="#9B2C2C")

    axes[0].text(
        0.97,
        0.18,
        "Note: 'renovation_year' (~68% NaN)\nwas preserved via 'is_renovated' flag\nrather than artificial imputation.",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "alpha": 0.9},
    )

    # Panel B: Outlier & distribution comparison (before vs after sale_price validation + IQR winsorization)
    raw_valid_prices = df_pre_outlier["sale_price"].dropna()
    # Focus violin/box on reasonable range while annotating extreme corrupted values
    corrupted_high = int((raw_valid_prices > 5_000_000).sum())
    corrupted_low = int((raw_valid_prices < 50_000).sum())

    comp_df = pd.DataFrame(
        {
            "Sale Price ($K)": np.concatenate(
                [
                    raw_valid_prices.clip(upper=4_500_000).values / 1000.0,
                    df_clean["sale_price"].values / 1000.0,
                ]
            ),
            "Stage": (
                ["Pre-Outlier Treatment\n(Clipped at $4.5M for scale)"] * len(raw_valid_prices)
                + ["Post-Cleaning & IQR\nWinsorization"] * len(df_clean)
            ),
        }
    )

    sns.boxplot(
        data=comp_df,
        x="Stage",
        y="Sale Price ($K)",
        hue="Stage",
        palette=["#E76F51", "#2A9D8F"],
        legend=False,
        width=0.48,
        ax=axes[1],
    )
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    axes[1].set_xlabel("")
    axes[1].set_title("Sale Price Distribution: Outlier & Error Treatment")

    dedup = summary["deduplication"]
    out_s = summary["outliers_and_validation"]
    callout = (
        f"Cleaning Impact Summary:\n"
        f"• Exact duplicates removed: {dedup['exact_duplicates_removed']}\n"
        f"• Near-dup IDs resolved: {dedup['near_duplicates_removed']}\n"
        f"• Missing target prices dropped: {out_s['missing_target_price_dropped']}\n"
        f"• Corrupted prices dropped (>USD 5M: {corrupted_high}, <USD 50K: {corrupted_low}): {out_s['corrupted_target_price_dropped']}\n"
        f"• IQR luxury outliers winsorized: {out_s['iqr_price_outliers_winsorized']}"
    )
    axes[1].set_ylim(-150, 5650)
    axes[1].text(
        0.97,
        0.96,
        callout,
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F0FDF4", "edgecolor": "#2A9D8F", "alpha": 0.95},
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "01_data_quality_audit.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_neighborhood_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    """Visualize Price per SqFt distributions and Neighborhood Price vs. Liquidity."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(
        "Neighborhood Valuation & Market Velocity Analysis",
        fontsize=16,
        fontweight="bold",
        y=0.98,
        color="#1F2937",
    )

    order = (
        df.groupby("neighborhood")["price_per_sqft"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    sns.violinplot(
        data=df,
        x="neighborhood",
        y="price_per_sqft",
        order=order,
        hue="neighborhood",
        hue_order=order,
        palette=PALETTE_MAIN,
        legend=False,
        inner="quartile",
        cut=0,
        ax=axes[0],
    )
    axes[0].set_title("Price per SqFt Distribution by Neighborhood")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Price per SqFt ($)")
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[0].tick_params(axis="x", rotation=20)

    nb_stats = (
        df.groupby("neighborhood", as_index=False)
        .agg(
            median_price=("sale_price", "median"),
            median_dom=("days_on_market", "median"),
            sales_count=("listing_id", "count"),
            affordability=("price_to_income_ratio", "median"),
        )
        .sort_values("median_price", ascending=False)
    )

    scatter = axes[1].scatter(
        nb_stats["median_dom"],
        nb_stats["median_price"] / 1000.0,
        s=nb_stats["sales_count"] * 1.4,
        c=nb_stats["affordability"],
        cmap="YlOrRd",
        alpha=0.88,
        edgecolors="#1F2937",
        linewidth=1.2,
    )
    cbar = fig.colorbar(scatter, ax=axes[1], pad=0.02)
    cbar.set_label("Median Price-to-Income Ratio")

    for _, row in nb_stats.iterrows():
        offset_y = -24 if row["neighborhood"] == "Tech District" else 12
        axes[1].annotate(
            f"{row['neighborhood']}\n(${row['median_price']/1000:.0f}K | {row['median_dom']:.0f}d)",
            (row["median_dom"], row["median_price"] / 1000.0),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1F2937",
        )

    axes[1].set_title("Median Sale Price vs. Days on Market (Bubble = Sales Volume)")
    axes[1].set_xlabel("Median Days on Market (Lower = Faster Velocity)")
    axes[1].set_ylabel("Median Sale Price ($K)")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    axes[1].set_xlim(nb_stats["median_dom"].min() - 5, nb_stats["median_dom"].max() + 5)
    axes[1].set_ylim(nb_stats["median_price"].min() / 1000 * 0.88, nb_stats["median_price"].max() / 1000 * 1.12)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "02_neighborhood_pricing_analysis.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_temporal_trends(df: pd.DataFrame, out_dir: Path) -> Path:
    """Visualize monthly price appreciation, seasonality, and transaction volume."""
    monthly = (
        df.groupby("sale_year_month", as_index=False)
        .agg(
            median_price=("sale_price", "median"),
            sales_volume=("listing_id", "count"),
            median_dom=("days_on_market", "median"),
        )
        .sort_values("sale_year_month")
    )
    monthly["rolling_3m_price"] = monthly["median_price"].rolling(3, min_periods=1).mean()

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Market Dynamics Over Time: Price Appreciation & Seasonal Demand (2024–2025)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
        color="#1F2937",
    )

    x = np.arange(len(monthly))
    axes[0].plot(
        x,
        monthly["median_price"] / 1000.0,
        marker="o",
        color="#1B4965",
        linewidth=2.0,
        label="Monthly Median Price",
    )
    axes[0].plot(
        x,
        monthly["rolling_3m_price"] / 1000.0,
        linestyle="--",
        color="#E76F51",
        linewidth=2.2,
        label="3-Month Rolling Avg",
    )
    axes[0].fill_between(
        x,
        monthly["median_price"] / 1000.0,
        (monthly["median_price"].min() / 1000.0) * 0.95,
        color="#1B4965",
        alpha=0.08,
    )
    axes[0].set_ylabel("Median Sale Price ($K)")
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    axes[0].set_title("Monthly Median Sale Price Trajectory")
    axes[0].legend(loc="upper left", frameon=True)

    # Highlight peak price month
    peak_idx = int(monthly["median_price"].idxmax())
    peak_pos = list(monthly.index).index(peak_idx)
    peak_val = monthly.loc[peak_idx, "median_price"] / 1000.0
    axes[0].annotate(
        f"Peak: ${peak_val:,.0f}K\n({monthly.loc[peak_idx, 'sale_year_month']})",
        xy=(peak_pos, peak_val),
        xytext=(peak_pos - 2.8, peak_val + 16),
        arrowprops={"arrowstyle": "->", "color": "#1F2937", "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF3C7", "edgecolor": "#D97706"},
    )

    # Bottom panel: Volume bars + Days on Market twin axis
    bar_colors = [
        "#2A9D8F" if int(ym.split("-")[1]) in (4, 5, 6, 7, 8) else "#94A3B8"
        for ym in monthly["sale_year_month"]
    ]
    axes[1].bar(x, monthly["sales_volume"], color=bar_colors, alpha=0.85, label="Sales Volume (Teal = Spring/Summer)")
    axes[1].set_ylabel("Monthly Sales Volume")
    axes[1].set_ylim(0, monthly["sales_volume"].max() * 1.28)
    axes[1].set_title("Transaction Volume vs. Median Days on Market")
    axes[1].legend(loc="upper left", frameon=True)

    ax2 = axes[1].twinx()
    ax2.plot(x, monthly["median_dom"], color="#E76F51", marker="s", linewidth=2.0, label="Median Days on Market")
    ax2.set_ylabel("Median Days on Market", color="#C2410C")
    ax2.set_ylim(monthly["median_dom"].min() - 4, monthly["median_dom"].max() + 8)
    ax2.grid(False)
    ax2.legend(loc="upper right", frameon=True)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(monthly["sale_year_month"], rotation=45, ha="right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "03_temporal_trends_seasonality.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_feature_drivers(df: pd.DataFrame, out_dir: Path) -> Path:
    """Visualize Area vs. Sale Price by Condition and Feature Correlation Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.suptitle(
        "Key Pricing Drivers: Living Area, Condition & Feature Correlations",
        fontsize=16,
        fontweight="bold",
        y=0.98,
        color="#1F2937",
    )

    # Panel A: Scatter + trend lines per condition using un-winsorized valid prices
    price_col = "sale_price_raw_valid" if "sale_price_raw_valid" in df.columns else "sale_price"
    for cond in COND_ORDER:
        sub = df[df["condition"] == cond]
        axes[0].scatter(
            sub["area_sqft"],
            sub[price_col] / 1000.0,
            alpha=0.28,
            s=22,
            color=COND_PALETTE[cond],
        )
        sns.regplot(
            data=sub,
            x="area_sqft",
            y=sub[price_col] / 1000.0,
            scatter=False,
            color=COND_PALETTE[cond],
            line_kws={"linewidth": 2.4},
            label=cond,
            ax=axes[0],
        )

    axes[0].set_title("Living Area (SqFt) vs. Sale Price by Property Condition")
    axes[0].set_xlabel("Living Area (SqFt)")
    axes[0].set_ylabel("Sale Price ($K)")
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    axes[0].legend(title="Condition", loc="upper left", frameon=True)

    # Panel B: Correlation Heatmap
    corr_cols = [
        "sale_price",
        "area_sqft",
        "bedrooms",
        "bathrooms",
        "price_per_sqft",
        "property_age",
        "days_on_market",
        "neighborhood_median_income",
        "is_renovated",
    ]
    corr_df = df[corr_cols].copy()
    corr_df["is_renovated"] = corr_df["is_renovated"].astype(int)
    corr_df.columns = [
        "Sale Price",
        "Area (SqFt)",
        "Bedrooms",
        "Bathrooms",
        "Price / SqFt",
        "Property Age",
        "Days on Market",
        "Nbhd Income",
        "Renovated",
    ]
    corr_matrix = corr_df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.8,
        vmax=1.0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82},
        ax=axes[1],
    )
    axes[1].set_title("Pearson Correlation Matrix of Engineered & Core Features")
    axes[1].tick_params(axis="x", rotation=35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "04_feature_drivers_correlation.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_executive_dashboard(df: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path:
    """Create a single-page Executive Visual Dashboard combining KPIs and key insights."""
    fig = plt.figure(figsize=(17, 11))
    fig.patch.set_facecolor("#F8FAFC")
    gs = GridSpec(3, 4, figure=fig, height_ratios=[0.22, 1.0, 1.0], hspace=0.40, wspace=0.34)

    fig.suptitle(
        "Urban Housing Sales — Executive Cleaning & Market Insights Dashboard",
        fontsize=18,
        fontweight="bold",
        y=0.97,
        color="#0F172A",
    )

    kpis = summary["kpis"]
    kpi_cards = [
        ("Clean Records Retained", f"{summary['final_rows']:,}", f"From {summary['raw_rows']:,} raw rows"),
        ("Median Sale Price", f"${kpis['median_sale_price']:,.0f}", f"Mean: ${kpis['mean_sale_price']:,.0f}"),
        ("Median Price / SqFt", f"${kpis['median_price_per_sqft']:,.0f}", "Across 6 neighborhoods"),
        ("Median Days on Market", f"{kpis['median_days_on_market']} days", f"{kpis['renovated_share_pct']}% renovated stock"),
    ]

    for idx, (title, value, subtitle) in enumerate(kpi_cards):
        ax_kpi = fig.add_subplot(gs[0, idx])
        ax_kpi.set_facecolor("#FFFFFF")
        for spine in ax_kpi.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.2)
        ax_kpi.set_xticks([])
        ax_kpi.set_yticks([])
        ax_kpi.text(0.5, 0.76, title, ha="center", va="center", fontsize=10, color="#475569", fontweight="bold")
        ax_kpi.text(0.5, 0.44, value, ha="center", va="center", fontsize=18, color="#1B4965", fontweight="bold")
        ax_kpi.text(0.5, 0.16, subtitle, ha="center", va="center", fontsize=8.8, color="#64748B")

    # Chart 1 (Row 1, Col 0-1): Median Sale Price by Neighborhood & Property Type
    ax1 = fig.add_subplot(gs[1, 0:2])
    nb_order = df.groupby("neighborhood")["sale_price"].median().sort_values(ascending=True).index.tolist()
    nb_medians = df.groupby("neighborhood")["sale_price"].median().loc[nb_order] / 1000.0
    bars = ax1.barh(nb_medians.index, nb_medians.values, color="#1B4965", alpha=0.9)
    ax1.set_title("Median Sale Price by Neighborhood")
    ax1.set_xlabel("Median Sale Price ($K)")
    ax1.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    ax1.set_xlim(0, nb_medians.max() * 1.18)
    for bar in bars:
        w = bar.get_width()
        ax1.text(w + 12, bar.get_y() + bar.get_height() / 2, f"${w:,.0f}K", va="center", fontsize=9, fontweight="bold")

    # Chart 2 (Row 1, Col 2-3): Property Type Mix & Median Price/SqFt
    ax2 = fig.add_subplot(gs[1, 2:4])
    pt_summary = (
        df.groupby("property_type", as_index=False)
        .agg(median_ppsf=("price_per_sqft", "median"), median_price=("sale_price", "median"))
        .sort_values("median_price", ascending=False)
    )
    sns.barplot(
        data=df,
        x="property_type",
        y=df["sale_price"] / 1000.0,
        hue="renovation_status",
        order=pt_summary["property_type"],
        estimator=np.median,
        errorbar=None,
        palette={"Renovated": "#2A9D8F", "Original": "#94A3B8"},
        ax=ax2,
    )
    ax2.set_title("Renovation Premium Across Property Types (Median Price)")
    ax2.set_xlabel("")
    ax2.set_ylabel("Median Sale Price ($K)")
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    ax2.set_ylim(0, 1180)
    ax2.legend(title="Status", loc="upper right", frameon=True)

    # Chart 3 (Row 2, Col 0-1): Monthly Price Trend
    ax3 = fig.add_subplot(gs[2, 0:2])
    monthly = df.groupby("sale_year_month", as_index=False)["sale_price"].median().sort_values("sale_year_month")
    ax3.plot(monthly["sale_year_month"], monthly["sale_price"] / 1000.0, marker="o", color="#2A9D8F", linewidth=2.2)
    ax3.fill_between(
        range(len(monthly)),
        monthly["sale_price"] / 1000.0,
        (monthly["sale_price"].min() / 1000.0) * 0.95,
        color="#2A9D8F",
        alpha=0.12,
    )
    ax3.set_title("Monthly Median Sale Price Trend (2024–2025)")
    ax3.set_ylabel("Median Price ($K)")
    ax3.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    step = max(1, len(monthly) // 8)
    ax3.set_xticks(range(0, len(monthly), step))
    ax3.set_xticklabels(monthly["sale_year_month"].iloc[::step], rotation=30, ha="right")

    # Chart 4 (Row 2, Col 2-3): Condition vs Days on Market
    ax4 = fig.add_subplot(gs[2, 2:4])
    sns.boxplot(
        data=df,
        x="condition",
        y="days_on_market",
        order=COND_ORDER,
        hue="condition",
        hue_order=COND_ORDER,
        palette=COND_PALETTE,
        legend=False,
        ax=ax4,
    )
    ax4.set_title("Selling Speed: Days on Market by Property Condition")
    ax4.set_xlabel("")
    ax4.set_ylabel("Days on Market")

    fig.subplots_adjust(top=0.91, bottom=0.07, left=0.06, right=0.97)
    out_path = out_dir / "05_executive_dashboard.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_html_report(
    df: pd.DataFrame,
    summary: dict[str, Any],
    figure_paths: list[Path],
    report_path: Path,
) -> Path:
    """Build a self-contained HTML visual report embedding all charts and key findings."""
    encoded_figs = []
    for p in figure_paths:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        encoded_figs.append((p.stem.replace("_", " ").title(), b64))

    nb_table = (
        df.groupby("neighborhood", as_index=False)
        .agg(
            Listings=("listing_id", "count"),
            Median_Price=("sale_price", "median"),
            Median_PPSF=("price_per_sqft", "median"),
            Median_DOM=("days_on_market", "median"),
            Price_to_Income=("price_to_income_ratio", "median"),
        )
        .sort_values("Median_Price", ascending=False)
    )
    nb_rows_html = "\n".join(
        f"<tr><td>{r['neighborhood']}</td><td>{r['Listings']:,}</td>"
        f"<td>${r['Median_Price']:,.0f}</td><td>${r['Median_PPSF']:,.0f}</td>"
        f"<td>{r['Median_DOM']:.0f} days</td><td>{r['Price_to_Income']:.2f}x</td></tr>"
        for _, r in nb_table.iterrows()
    )

    dedup = summary["deduplication"]
    out_s = summary["outliers_and_validation"]
    kpis = summary["kpis"]

    figures_html = "\n".join(
        f"""
        <section class="card">
          <h3>{title}</h3>
          <img src="data:image/png;base64,{b64}" alt="{title}" />
        </section>
        """
        for title, b64 in encoded_figs
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Urban Housing Sales — Data Cleaning & Visual Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
    header {{ background: linear-gradient(135deg, #1b4965, #2a9d8f); color: #fff; padding: 2.2rem 1.5rem; text-align: center; }}
    header h1 {{ margin: 0 0 0.4rem; font-size: 2rem; }}
    header p {{ margin: 0; opacity: 0.92; }}
    main {{ max-width: 1180px; margin: 2rem auto; padding: 0 1.25rem; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .kpi .label {{ font-size: 0.85rem; color: #64748b; font-weight: 600; text-transform: uppercase; }}
    .kpi .val {{ font-size: 1.7rem; font-weight: 700; color: #1b4965; margin: 0.3rem 0; }}
    .kpi .sub {{ font-size: 0.85rem; color: #475569; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.4rem; margin-bottom: 1.75rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .card h2, .card h3 {{ margin-top: 0; color: #0f172a; }}
    .card img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.8rem; }}
    th, td {{ text-align: left; padding: 0.65rem 0.8rem; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    ul {{ padding-left: 1.25rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Urban Housing Sales: Data Cleaning &amp; Visualization Report</h1>
    <p>End-to-End Preprocessing, Outlier Detection, Feature Engineering &amp; Market Storytelling ({kpis['date_min']} to {kpis['date_max']})</p>
  </header>
  <main>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Clean Dataset Size</div><div class="val">{summary['final_rows']:,}</div><div class="sub">From {summary['raw_rows']:,} raw records</div></div>
      <div class="kpi"><div class="label">Duplicates Resolved</div><div class="val">{dedup['total_duplicates_removed']}</div><div class="sub">{dedup['exact_duplicates_removed']} exact + {dedup['near_duplicates_removed']} near-dups</div></div>
      <div class="kpi"><div class="label">Median Sale Price</div><div class="val">${kpis['median_sale_price']:,.0f}</div><div class="sub">IQR outliers winsorized: {out_s['iqr_price_outliers_winsorized']}</div></div>
      <div class="kpi"><div class="label">Median Velocity</div><div class="val">{kpis['median_days_on_market']} days</div><div class="sub">Median $/SqFt: ${kpis['median_price_per_sqft']:,.0f}</div></div>
    </div>

    <section class="card">
      <h2>Neighborhood Summary Table</h2>
      <table>
        <thead>
          <tr><th>Neighborhood</th><th>Listings</th><th>Median Price</th><th>Median $/SqFt</th><th>Median DOM</th><th>Price-to-Income</th></tr>
        </thead>
        <tbody>
          {nb_rows_html}
        </tbody>
      </table>
    </section>

    {figures_html}
  </main>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    return report_path


def run_visualizations(project_root: Path) -> None:
    configure_style()
    clean_path = project_root / "data" / "processed" / "urban_housing_sales_clean.csv"
    snap_path = project_root / "data" / "processed" / "pre_outlier_numeric_snapshot.csv"
    summary_path = project_root / "outputs" / "reports" / "cleaning_summary.json"
    fig_dir = project_root / "outputs" / "figures"
    report_path = project_root / "outputs" / "reports" / "visual_report.html"

    fig_dir.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(clean_path, parse_dates=["sale_date"])
    df_pre = pd.read_csv(snap_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    figs = [
        plot_data_quality_audit(df_clean, df_pre, summary, fig_dir),
        plot_neighborhood_analysis(df_clean, fig_dir),
        plot_temporal_trends(df_clean, fig_dir),
        plot_feature_drivers(df_clean, fig_dir),
        plot_executive_dashboard(df_clean, summary, fig_dir),
    ]
    generate_html_report(df_clean, summary, figs, report_path)
    print(f"Generated {len(figs)} figures in {fig_dir} and report at {report_path}")


if __name__ == "__main__":
    run_visualizations(Path(__file__).resolve().parents[1])
