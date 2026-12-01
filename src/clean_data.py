"""End-to-end data cleaning, validation, imputation, and feature engineering pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


PROPERTY_TYPE_MAP = {
    "single family": "Single Family",
    "single-family": "Single Family",
    "townhouse": "Townhouse",
    "town house": "Townhouse",
    "condo": "Condo",
    "condominium": "Condo",
    "apartment": "Apartment",
    "apartmnt": "Apartment",
    "apt": "Apartment",
}

CONDITION_MAP = {
    "excellent": "Excellent",
    "excelent": "Excellent",
    "good": "Good",
    "fair": "Fair",
    "needs work": "Needs Work",
    "needs-work": "Needs Work",
}

NEIGHBORHOOD_MAP = {
    "downtown": "Downtown",
    "tech district": "Tech District",
    "tech-district": "Tech District",
    "harborview": "Harborview",
    "westside": "Westside",
    "oakridge": "Oakridge",
    "northgate": "Northgate",
}


def parse_price(series: pd.Series) -> pd.Series:
    """Parse messy currency strings into numeric floats."""
    cleaned = (
        series.astype(str)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan, "n/a": np.nan})
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    cleaned = cleaned.replace({"": np.nan, "-": np.nan, ".": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def standardize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize identifiers, categorical labels, dates, and boolean flags."""
    df = df.copy()
    df["listing_id"] = df["listing_id"].astype(str).str.strip().str.upper()

    df["neighborhood"] = (
        df["neighborhood"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: NEIGHBORHOOD_MAP.get(x, x.replace("-", " ").title()))
    )

    df["property_type"] = (
        df["property_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: PROPERTY_TYPE_MAP.get(x, x.title()))
    )

    df["condition"] = (
        df["condition"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: CONDITION_MAP.get(x, x.title()))
    )

    df["has_parking"] = (
        df["has_parking"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"Y": "Yes", "YES": "Yes", "N": "No", "NO": "No"})
    )

    df["sale_price"] = parse_price(df["sale_price"])
    df["sale_date"] = pd.to_datetime(df["sale_date"].astype(str).str.strip(), format="mixed", errors="coerce")

    numeric_cols = [
        "area_sqft",
        "bedrooms",
        "bathrooms",
        "year_built",
        "renovation_year",
        "days_on_market",
        "neighborhood_median_income",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def deduplicate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows and resolve near-duplicate listing IDs."""
    initial_rows = len(df)
    df_no_exact = df.drop_duplicates().copy()
    exact_dups_removed = initial_rows - len(df_no_exact)

    # For near-duplicates sharing listing_id, prefer row with fewest missing fields
    df_no_exact["_non_nulls"] = df_no_exact.notna().sum(axis=1)
    df_dedup = (
        df_no_exact.sort_values(["listing_id", "_non_nulls", "days_on_market"], ascending=[True, False, True])
        .drop_duplicates(subset=["listing_id"], keep="first")
        .drop(columns=["_non_nulls"])
        .reset_index(drop=True)
    )
    near_dups_removed = len(df_no_exact) - len(df_dedup)

    stats = {
        "exact_duplicates_removed": int(exact_dups_removed),
        "near_duplicates_removed": int(near_dups_removed),
        "total_duplicates_removed": int(exact_dups_removed + near_dups_removed),
    }
    return df_dedup, stats


def validate_and_handle_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Remove impossible target rows, nullify corrupted values, and cap IQR statistical outliers."""
    df = df.copy()
    pre_outlier_snapshot = df[["listing_id", "sale_price", "area_sqft", "bedrooms", "year_built", "days_on_market"]].copy()

    # 1. Target validation (never fabricate missing or corrupted sale_price)
    missing_price_rows = int(df["sale_price"].isna().sum())
    invalid_price_mask = df["sale_price"].notna() & ((df["sale_price"] < 50_000) | (df["sale_price"] > 5_000_000))
    corrupted_price_rows = int(invalid_price_mask.sum())
    df = df[df["sale_price"].notna() & ~invalid_price_mask].copy()

    # 2. Domain range checks for features (set impossible values to NaN for group imputation)
    invalid_counts = {}
    domain_rules = {
        "area_sqft": (250, 12_000),
        "bedrooms": (0, 10),
        "year_built": (1900, 2025),
        "days_on_market": (0, 730),
    }
    for col, (low, high) in domain_rules.items():
        mask = df[col].notna() & ((df[col] < low) | (df[col] > high))
        invalid_counts[col] = int(mask.sum())
        df.loc[mask, col] = np.nan

    # 3. Statistical Outlier Detection (IQR) on valid sale_price & area_sqft
    q1_p, q3_p = df["sale_price"].quantile([0.25, 0.75])
    iqr_p = q3_p - q1_p
    lower_p = max(50_000.0, float(q1_p - 1.5 * iqr_p))
    upper_p = float(q3_p + 1.5 * iqr_p)

    iqr_outlier_mask = (df["sale_price"] < lower_p) | (df["sale_price"] > upper_p)
    iqr_outliers_count = int(iqr_outlier_mask.sum())

    # Preserve raw valid price and add winsorized price for robust aggregation
    df["is_price_outlier_iqr"] = iqr_outlier_mask
    df["sale_price_raw_valid"] = df["sale_price"]
    df["sale_price"] = df["sale_price"].clip(lower=lower_p, upper=upper_p).round(-2)

    stats = {
        "missing_target_price_dropped": missing_price_rows,
        "corrupted_target_price_dropped": corrupted_price_rows,
        "corrupted_feature_values_nullified": invalid_counts,
        "iqr_price_bounds": {"lower": round(lower_p, 2), "upper": round(upper_p, 2)},
        "iqr_price_outliers_winsorized": iqr_outliers_count,
    }
    return df.reset_index(drop=True), pre_outlier_snapshot, stats


def impute_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Impute missing feature values using domain-aware hierarchical group statistics."""
    df = df.copy()
    imputed_counts: dict[str, int] = {}

    # Preserve meaningful missingness in renovation_year via status flag
    df["is_renovated"] = df["renovation_year"].notna()
    df["renovation_status"] = np.where(df["is_renovated"], "Renovated", "Original")

    # Impute numeric features via group medians
    group_specs = [
        ("bedrooms", ["property_type"]),
        ("bathrooms", ["property_type", "bedrooms"]),
        ("area_sqft", ["property_type", "bedrooms"]),
        ("year_built", ["neighborhood", "property_type"]),
        ("days_on_market", ["neighborhood", "condition"]),
        ("neighborhood_median_income", ["neighborhood"]),
    ]

    for col, group_cols in group_specs:
        before_na = int(df[col].isna().sum())
        df[col] = df[col].fillna(df.groupby(group_cols)[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
        imputed_counts[col] = before_na - int(df[col].isna().sum())

    df["bedrooms"] = df["bedrooms"].round().astype(int)
    df["bathrooms"] = (df["bathrooms"] * 2).round() / 2
    df["area_sqft"] = df["area_sqft"].round(0)
    df["year_built"] = df["year_built"].round().astype(int)
    df["days_on_market"] = df["days_on_market"].round().astype(int)

    # Impute energy_rating via group mode
    before_energy_na = int(df["energy_rating"].isna().sum())
    mode_map = (
        df.groupby("property_type")["energy_rating"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "C")
        .to_dict()
    )
    df["energy_rating"] = df["energy_rating"].fillna(df["property_type"].map(mode_map)).fillna("C")
    imputed_counts["energy_rating"] = before_energy_na - int(df["energy_rating"].isna().sum())

    return df, imputed_counts


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create analytical features for visualization and storytelling."""
    df = df.copy()
    df["price_per_sqft"] = (df["sale_price"] / df["area_sqft"]).round(2)
    df["property_age"] = (2025 - df["year_built"]).clip(lower=0)
    df["age_bracket"] = pd.cut(
        df["property_age"],
        bins=[-1, 10, 25, 45, 200],
        labels=["< 10 yrs", "10-25 yrs", "25-45 yrs", "45+ yrs"],
    )
    df["sale_year"] = df["sale_date"].dt.year
    df["sale_month"] = df["sale_date"].dt.month
    df["sale_year_month"] = df["sale_date"].dt.to_period("M").astype(str)
    df["sale_quarter"] = df["sale_date"].dt.to_period("Q").astype(str)
    df["price_to_income_ratio"] = (df["sale_price"] / df["neighborhood_median_income"]).round(2)
    df["dom_tier"] = pd.cut(
        df["days_on_market"],
        bins=[-1, 20, 40, 1000],
        labels=["Fast (< 21d)", "Normal (21-40d)", "Slow (> 40d)"],
    )
    return df


def run_pipeline(project_root: Path) -> dict[str, Any]:
    raw_path = project_root / "data" / "raw" / "urban_housing_sales_raw.csv"
    clean_path = project_root / "data" / "processed" / "urban_housing_sales_clean.csv"
    snapshot_path = project_root / "data" / "processed" / "pre_outlier_numeric_snapshot.csv"
    summary_path = project_root / "outputs" / "reports" / "cleaning_summary.json"

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path, keep_default_na=True)
    raw_missing = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}

    df_std = standardize_text_columns(df_raw)
    standardized_missing = {col: int(df_std[col].isna().sum()) for col in df_std.columns}

    df_dedup, dup_stats = deduplicate_records(df_std)
    df_valid, pre_outlier_snap, outlier_stats = validate_and_handle_outliers(df_dedup)
    df_imputed, imputed_counts = impute_missing_values(df_valid)
    df_final = engineer_features(df_imputed)

    df_final.to_csv(clean_path, index=False)
    pre_outlier_snap.to_csv(snapshot_path, index=False)

    final_missing = {col: int(df_final[col].isna().sum()) for col in df_final.columns}

    summary = {
        "raw_rows": int(len(df_raw)),
        "raw_cols": int(df_raw.shape[1]),
        "final_rows": int(len(df_final)),
        "final_cols": int(df_final.shape[1]),
        "rows_removed_total": int(len(df_raw) - len(df_final)),
        "raw_missing_counts": raw_missing,
        "standardized_missing_counts": standardized_missing,
        "final_missing_counts": final_missing,
        "deduplication": dup_stats,
        "outliers_and_validation": outlier_stats,
        "imputation_counts": imputed_counts,
        "kpis": {
            "median_sale_price": round(float(df_final["sale_price"].median()), 2),
            "mean_sale_price": round(float(df_final["sale_price"].mean()), 2),
            "median_price_per_sqft": round(float(df_final["price_per_sqft"].median()), 2),
            "median_days_on_market": int(df_final["days_on_market"].median()),
            "renovated_share_pct": round(float(df_final["is_renovated"].mean() * 100), 1),
            "date_min": str(df_final["sale_date"].min().date()),
            "date_max": str(df_final["sale_date"].max().date()),
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Cleaned dataset saved: {clean_path} ({df_final.shape[0]} rows, {df_final.shape[1]} columns)")
    print(f"Audit summary saved: {summary_path}")
    return summary


if __name__ == "__main__":
    run_pipeline(Path(__file__).resolve().parents[1])
