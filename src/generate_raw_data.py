"""Generate a realistic, messy raw urban housing sales dataset for data cleaning and visualization."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


NEIGHBORHOODS = {
    "Downtown": {"base_ppsf": 540, "income": 112000, "dom_base": 24},
    "Tech District": {"base_ppsf": 510, "income": 128000, "dom_base": 21},
    "Harborview": {"base_ppsf": 465, "income": 98000, "dom_base": 29},
    "Westside": {"base_ppsf": 410, "income": 89000, "dom_base": 33},
    "Oakridge": {"base_ppsf": 355, "income": 76000, "dom_base": 38},
    "Northgate": {"base_ppsf": 310, "income": 68000, "dom_base": 44},
}

PROPERTY_TYPES = {
    "Single Family": {"sqft_mu": 2150, "sqft_sd": 420, "bed_range": (3, 6), "mult": 1.08},
    "Townhouse": {"sqft_mu": 1620, "sqft_sd": 260, "bed_range": (2, 4), "mult": 1.00},
    "Condo": {"sqft_mu": 1180, "sqft_sd": 220, "bed_range": (1, 3), "mult": 0.96},
    "Apartment": {"sqft_mu": 940, "sqft_sd": 190, "bed_range": (1, 3), "mult": 0.90},
}

CONDITIONS = ["Excellent", "Good", "Fair", "Needs Work"]
CONDITION_MULT = {"Excellent": 1.14, "Good": 1.02, "Fair": 0.91, "Needs Work": 0.78}
ENERGY_RATINGS = ["A", "B", "C", "D", "E"]


def _format_dirty_price(price: float, rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.28:
        return f"${price:,.0f}"
    if roll < 0.44:
        return f"USD {price:.0f}"
    if roll < 0.58:
        return f" {price:.2f} "
    return f"{price:.0f}"


def _format_dirty_date(dt: pd.Timestamp, rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.62:
        return dt.strftime("%Y-%m-%d")
    if roll < 0.78:
        return dt.strftime("%d/%m/%Y")
    if roll < 0.90:
        return dt.strftime("%b %d, %Y")
    return dt.strftime("%Y/%m/%d")


def _dirty_property_type(ptype: str, rng: np.random.Generator) -> str:
    variants = {
        "Single Family": ["Single Family", "single family ", "Single-Family", "SINGLE FAMILY"],
        "Townhouse": ["Townhouse", "Town house", "townhouse", "TOWNHOUSE "],
        "Condo": ["Condo", "condo", "CONDO", "Condominium"],
        "Apartment": ["Apartment", "apartment", "Apartmnt", "APT"],
    }
    if rng.random() < 0.25:
        return str(rng.choice(variants[ptype]))
    return ptype


def _dirty_neighborhood(nb: str, rng: np.random.Generator) -> str:
    if rng.random() < 0.20:
        choices = [f" {nb.lower()} ", nb.upper(), nb.replace(" ", "-"), f"  {nb}"]
        return str(rng.choice(choices))
    return nb


def _dirty_condition(cond: str, rng: np.random.Generator) -> str:
    variants = {
        "Excellent": ["Excellent", "excelent", "EXCELLENT", "excellent "],
        "Good": ["Good", "good ", "GOOD"],
        "Fair": ["Fair", "fair", "FAIR "],
        "Needs Work": ["Needs Work", "needs work", "Needs-Work"],
    }
    if rng.random() < 0.22:
        return str(rng.choice(variants[cond]))
    return cond


def generate_dataset(n_rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Create a realistic messy housing dataset with missing values, duplicates, and outliers."""
    rng = np.random.default_rng(seed)

    nb_names = list(NEIGHBORHOODS.keys())
    nb_probs = [0.19, 0.17, 0.16, 0.20, 0.15, 0.13]
    pt_names = list(PROPERTY_TYPES.keys())
    pt_probs = [0.34, 0.22, 0.27, 0.17]

    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2025-12-31")
    total_days = (end_date - start_date).days

    records = []
    for i in range(n_rows):
        listing_id = f"PROP-{10001 + i}"
        nb = str(rng.choice(nb_names, p=nb_probs))
        ptype = str(rng.choice(pt_names, p=pt_probs))
        cond = str(rng.choice(CONDITIONS, p=[0.24, 0.46, 0.21, 0.09]))

        nb_cfg = NEIGHBORHOODS[nb]
        pt_cfg = PROPERTY_TYPES[ptype]

        day_offset = int(rng.integers(0, total_days + 1))
        sale_dt = start_date + pd.Timedelta(days=day_offset)

        # Seasonal demand boost in spring/summer (Apr-Aug) and gradual market appreciation
        month = sale_dt.month
        seasonal_factor = 1.04 if 4 <= month <= 8 else (0.97 if month in (1, 2, 12) else 1.0)
        appreciation = 1.0 + 0.06 * (day_offset / total_days)

        area_sqft = float(np.clip(rng.normal(pt_cfg["sqft_mu"], pt_cfg["sqft_sd"]), 480, 4800))
        area_sqft = round(area_sqft, 0)

        low_b, high_b = pt_cfg["bed_range"]
        bedrooms = int(np.clip(round(low_b + (area_sqft / 900) + rng.normal(0, 0.5)), low_b, high_b))
        bathrooms = round(max(1.0, min(bedrooms + 0.5, bedrooms * 0.75 + rng.choice([0.0, 0.5]))), 1)

        year_built = int(rng.integers(1955, 2025))
        is_renovated = rng.random() < (0.42 if year_built < 2005 else 0.15)
        renovation_year = int(rng.integers(max(year_built + 5, 2008), 2026)) if is_renovated and year_built < 2020 else np.nan

        # Energy rating correlated with build/renovation era
        eff_year = renovation_year if not np.isnan(renovation_year) else year_built
        if eff_year >= 2018:
            energy = str(rng.choice(["A", "B", "C"], p=[0.50, 0.38, 0.12]))
        elif eff_year >= 2000:
            energy = str(rng.choice(["B", "C", "D"], p=[0.25, 0.50, 0.25]))
        else:
            energy = str(rng.choice(["C", "D", "E"], p=[0.22, 0.46, 0.32]))

        nb_income = round(nb_cfg["income"] * rng.normal(1.0, 0.05), -2)

        age_discount = max(0.84, 1.0 - 0.0022 * (2025 - year_built))
        reno_boost = 1.06 if not np.isnan(renovation_year) else 1.0
        noise = rng.normal(1.0, 0.075)

        raw_price = (
            area_sqft
            * nb_cfg["base_ppsf"]
            * pt_cfg["mult"]
            * CONDITION_MULT[cond]
            * seasonal_factor
            * appreciation
            * age_discount
            * reno_boost
            * noise
        )
        sale_price = round(raw_price, -2)

        # Days on market: higher for overpriced/needs-work or winter months
        dom_noise = rng.normal(1.0, 0.28)
        dom_cond = 1.35 if cond == "Needs Work" else (0.82 if cond == "Excellent" else 1.0)
        dom_season = 0.85 if 4 <= month <= 8 else 1.18
        days_on_market = int(max(3, round(nb_cfg["dom_base"] * dom_cond * dom_season * dom_noise)))

        has_parking = str(rng.choice(["Yes", "No"], p=[0.76, 0.24]))
        if rng.random() < 0.12:
            has_parking = "Y" if has_parking == "Yes" else "N"

        records.append(
            {
                "listing_id": listing_id,
                "sale_date": _format_dirty_date(sale_dt, rng),
                "neighborhood": _dirty_neighborhood(nb, rng),
                "property_type": _dirty_property_type(ptype, rng),
                "area_sqft": area_sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "year_built": year_built,
                "renovation_year": renovation_year,
                "condition": _dirty_condition(cond, rng),
                "energy_rating": energy,
                "has_parking": has_parking,
                "days_on_market": days_on_market,
                "neighborhood_median_income": nb_income,
                "sale_price": _format_dirty_price(sale_price, rng),
            }
        )

    df = pd.DataFrame(records)

    # 1. Inject Missing Values (MCAR / MAR)
    miss_sqft_idx = rng.choice(df.index, size=int(0.055 * n_rows), replace=False)
    df.loc[miss_sqft_idx, "area_sqft"] = np.nan

    miss_bed_idx = rng.choice(df.index, size=int(0.035 * n_rows), replace=False)
    df.loc[miss_bed_idx, "bedrooms"] = np.nan

    miss_bath_idx = rng.choice(df.index, size=int(0.038 * n_rows), replace=False)
    df.loc[miss_bath_idx, "bathrooms"] = np.nan

    miss_yb_idx = rng.choice(df.index, size=int(0.065 * n_rows), replace=False)
    df.loc[miss_yb_idx, "year_built"] = np.nan

    miss_energy_idx = rng.choice(df.index, size=int(0.085 * n_rows), replace=False)
    df.loc[miss_energy_idx, "energy_rating"] = np.nan

    miss_inc_idx = rng.choice(df.index, size=int(0.050 * n_rows), replace=False)
    df.loc[miss_inc_idx, "neighborhood_median_income"] = np.nan

    miss_dom_idx = rng.choice(df.index, size=int(0.042 * n_rows), replace=False)
    df.loc[miss_dom_idx, "days_on_market"] = np.nan

    miss_price_idx = rng.choice(df.index, size=int(0.020 * n_rows), replace=False)
    df.loc[miss_price_idx, "sale_price"] = rng.choice(["", "N/A", None], size=len(miss_price_idx))

    # 2. Inject Outliers & Erroneous Entries
    # Impossible/corrupted entries
    bad_idx = rng.choice(df.index, size=48, replace=False)
    df.loc[bad_idx[:10], "sale_price"] = ["$99,999,999", "85000000", "$120", "50", "$45,000,000", "9999999", "$250", "75000000", "$10", "62000000"]
    df.loc[bad_idx[10:20], "area_sqft"] = [12, 25, 45, 38, 18500, 24000, -500, 15, 29000, 30]
    df.loc[bad_idx[20:28], "bedrooms"] = [-1, -2, 25, 30, -1, 18, 22, -3]
    df.loc[bad_idx[28:38], "year_built"] = [2099, 1720, 2055, 1690, 2100, 1795, 2077, 1705, 2088, 1801]
    df.loc[bad_idx[38:48], "days_on_market"] = [-12, -5, 1450, 1820, -1, 2100, -20, 1650, -8, 1990]

    # Genuine high-end luxury statistical outliers (kept or handled carefully)
    lux_idx = rng.choice(df.index.difference(bad_idx).difference(miss_price_idx), size=14, replace=False)
    for idx in lux_idx:
        df.loc[idx, "area_sqft"] = float(rng.integers(4300, 5600))
        df.loc[idx, "sale_price"] = _format_dirty_price(float(rng.integers(2400000, 3600000)), rng)

    # 3. Inject Exact Duplicates & Near-Duplicates
    exact_dup_rows = df.sample(n=45, random_state=seed)
    near_dup_rows = df.sample(n=25, random_state=seed + 1).copy()
    near_dup_rows["listing_id"] = near_dup_rows["listing_id"].str.lower() + " "
    near_dup_rows["days_on_market"] = pd.to_numeric(near_dup_rows["days_on_market"], errors="coerce") + 3

    df_messy = pd.concat([df, exact_dup_rows, near_dup_rows], ignore_index=True)
    df_messy = df_messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_messy


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "raw" / "urban_housing_sales_raw.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = generate_dataset(n_rows=2400, seed=42)
    df_raw.to_csv(output_path, index=False)
    print(f"Generated raw dataset: {output_path} ({df_raw.shape[0]} rows, {df_raw.shape[1]} columns)")


if __name__ == "__main__":
    main()
