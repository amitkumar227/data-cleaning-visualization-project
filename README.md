# Data Cleaning & Visualization Project — Urban Housing Sales Analytics

An end-to-end **data preprocessing, cleaning, exploratory analysis, and visual storytelling** project built with Python, **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn**.

It transforms a noisy, real-world-style property sales dataset (`2,470` raw rows, `15` columns) into a validated analytical dataset (`2,342` clean rows, `28` columns), producing publication-quality visual reports, an executive dashboard, a self-contained HTML report, and an executed Jupyter Notebook.

---

## Executive Dashboard Preview

![Executive Dashboard](outputs/figures/05_executive_dashboard.png)

---

## Key Project Features

### 1. Systematic Data Cleaning & Preprocessing (`src/clean_data.py`)
- **Format & Type Standardization**:
  - Parsed heterogeneous currency strings (`$485,000`, `USD 485000`, `"N/A"`, padded floats) into clean numeric values.
  - Parsed mixed date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `Mon DD, YYYY`, `YYYY/MM/DD`) into unified timestamps.
  - Normalized categorical typos, aliases, casing, and whitespace across `neighborhood`, `property_type` (`Apartmnt` / `APT` -> `Apartment`, `Condominium` -> `Condo`), `condition` (`excelent` -> `Excellent`), and `has_parking`.
- **Deduplication**:
  - Removed **45** exact duplicate rows and resolved **25** near-duplicate `listing_id` records (**70** duplicates total), keeping the most complete record per property.
- **Domain Validation & Outlier Treatment**:
  - Dropped **48** rows missing the target `sale_price` and **10** corrupted target prices (`< $50,000` or `> $5,000,000`, e.g., `$99,999,999` typos).
  - Nullified impossible domain values (`area_sqft < 250` or `> 12,000`, negative/impossible `bedrooms`, `year_built > 2025`, negative `days_on_market`) for clean imputation.
  - Detected **44** statistical upper-tail luxury outliers via **IQR (`[$50,000, $1,557,225]`)**, flagging them (`is_price_outlier_iqr`) and winsorizing `sale_price` while preserving un-winsorized valid prices (`sale_price_raw_valid`).
- **Domain-Aware Missing Value Imputation**:
  - Imputed numeric gaps (`area_sqft`, `bedrooms`, `bathrooms`, `year_built`, `days_on_market`, `neighborhood_median_income`) using hierarchical group medians and `energy_rating` via group mode.
  - Preserved meaningful structural missingness in `renovation_year` via `is_renovated` and `renovation_status` (`Renovated` vs. `Original`) rather than fabricating renovation years.
- **Feature Engineering**:
  - Added `price_per_sqft`, `property_age`, `age_bracket`, `sale_year`, `sale_month`, `sale_quarter`, `sale_year_month`, `price_to_income_ratio`, and `dom_tier`.

### 2. Visual Storytelling & Reporting (`src/visualize.py`)

| Artifact | Purpose | Preview |
|---|---|---|
| `01_data_quality_audit.png` | Before vs. after missingness & outlier/duplicate impact | [View Chart](outputs/figures/01_data_quality_audit.png) |
| `02_neighborhood_pricing_analysis.png` | `$/SqFt` distributions & Price vs. Days on Market velocity | [View Chart](outputs/figures/02_neighborhood_pricing_analysis.png) |
| `03_temporal_trends_seasonality.png` | Monthly price trajectory, rolling average & seasonal volume | [View Chart](outputs/figures/03_temporal_trends_seasonality.png) |
| `04_feature_drivers_correlation.png` | Area vs. Sale Price by condition & Pearson correlation matrix | [View Chart](outputs/figures/04_feature_drivers_correlation.png) |
| `05_executive_dashboard.png` | Single-page executive KPI & market insights dashboard | [View Chart](outputs/figures/05_executive_dashboard.png) |
| `visual_report.html` | Self-contained HTML report with KPIs, tables & embedded charts | [View HTML Report](outputs/reports/visual_report.html) |

---

## Key Insights Uncovered

- **Clean Dataset KPIs (2024–2025)**: `2,342` verified listings | Median Sale Price: **`$615,100`** | Median Price/SqFt: **`$422.01`** | Median Days on Market: **`30 days`** | Renovated Stock: **`33.2%`**.
- **Outlier Hygiene Protects Aggregate Metrics**: Removing corrupted price entries (`$99M`, `$10`) and winsorizing IQR upper-tail luxury outliers keeps average and neighborhood benchmarks reliable without discarding valid inventory.
- **Location & Condition Drive Liquidity**: Higher-value districts (`Downtown`, `Tech District`) also turn over fastest (`21–24` median days), whereas properties marked `Needs Work` experience noticeably longer selling cycles.
- **Seasonal Velocity & Renovation Value**: Spring/summer months (`Apr–Aug`) pair higher transaction volume with lower days on market, and renovated properties command a consistent `$/SqFt` premium across housing types.

---

## Project Structure

```text
data-cleaning-visualization-project/
├── data/
│   ├── raw/
│   │   └── urban_housing_sales_raw.csv
│   └── processed/
│       ├── urban_housing_sales_clean.csv
│       └── pre_outlier_numeric_snapshot.csv
├── notebooks/
│   └── 01_data_cleaning_and_visualization.ipynb
├── outputs/
│   ├── figures/
│   │   ├── 01_data_quality_audit.png
│   │   ├── 02_neighborhood_pricing_analysis.png
│   │   ├── 03_temporal_trends_seasonality.png
│   │   ├── 04_feature_drivers_correlation.png
│   │   └── 05_executive_dashboard.png
│   └── reports/
│       ├── cleaning_summary.json
│       └── visual_report.html
├── src/
│   ├── __init__.py
│   ├── generate_raw_data.py
│   ├── clean_data.py
│   ├── visualize.py
│   └── build_notebook.py
├── tests/
│   └── test_pipeline.py
├── main.py
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the complete pipeline (raw generation -> cleaning -> charts -> notebook)
python main.py

# 4. Run unit tests
python -m unittest discover -s tests -v
```
