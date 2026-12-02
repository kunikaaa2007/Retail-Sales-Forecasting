"""Run from the project root using the virtual environment Python executable."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_raw, clean, profile, aggregate_daily
from src.eda import generate_figures

def run():
    reports = ROOT / 'reports'
    tables = reports / 'tables'
    processed = ROOT / 'data/processed'
    for folder in [reports, tables, processed]:
        folder.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    cleaned, audit, flags = clean(raw)
    daily = aggregate_daily(cleaned, raw)
    raw.head().to_csv(tables / 'raw_first_five.csv', index=False)
    raw.tail().to_csv(tables / 'raw_last_five.csv', index=False)
    raw.describe(include='all').to_csv(tables / 'raw_descriptive_statistics.csv')
    cleaned.describe(include='all').to_csv(tables / 'cleaned_descriptive_statistics.csv')
    pd.DataFrame({'raw_missing': raw.isna().sum(), 'clean_missing': cleaned[raw.columns].isna().sum(),
        'raw_dtype': raw.dtypes.astype(str), 'clean_dtype': cleaned[raw.columns].dtypes.astype(str)}).to_csv(tables / 'column_comparison.csv')
    conflicts = cleaned.groupby('StockCode').Description.nunique().sort_values(ascending=False)
    conflicts[conflicts > 1].to_csv(tables / 'product_description_conflicts.csv')
    outliers = {}
    for column in ['Quantity', 'UnitPrice', 'SalesRevenue']:
        q1, q3 = cleaned[column].quantile([.25, .75])
        lower, upper = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
        outliers[column] = {'lower_fence': float(lower), 'upper_fence': float(upper),
            'flagged_rows': int(((cleaned[column] < lower) | (cleaned[column] > upper)).sum()),
            'maximum': float(cleaned[column].max())}
    cleaned.to_csv(processed / 'retail_sales_cleaned.csv', index=False)
    audit.to_csv(processed / 'excluded_records.csv', index=False)
    daily.to_csv(processed / 'daily_sales.csv', index=False)
    # Meaningful invariants verify partitioning, business rules, provenance and chronology.
    assert len(raw) == len(cleaned) + len(audit)
    assert set(cleaned.SourceRow).isdisjoint(audit.SourceRow)
    assert cleaned.InvoiceDate.is_monotonic_increasing
    assert cleaned[['InvoiceNo', 'StockCode', 'InvoiceDate', 'Quantity', 'UnitPrice']].notna().all().all()
    assert (cleaned.Quantity > 0).all() and (cleaned.UnitPrice > 0).all()
    assert np.isfinite(cleaned[['Quantity', 'UnitPrice', 'SalesRevenue']]).all().all()
    assert not cleaned.InvoiceNo.str.upper().str.startswith('C').any()
    assert not cleaned[raw.columns].duplicated().any()
    assert np.isclose(daily.SalesQuantity.sum(), cleaned.Quantity.sum())
    assert np.isclose(daily.SalesRevenue.sum(), cleaned.SalesRevenue.sum())
    exported = pd.read_csv(processed / 'retail_sales_cleaned.csv', dtype={'InvoiceNo': 'string', 'StockCode': 'string', 'CustomerID': 'string'}, parse_dates=['InvoiceDate', 'SalesDate'])
    assert len(exported) == len(cleaned) and exported.InvoiceDate.is_monotonic_increasing
    generate_figures(raw, cleaned, daily, reports / 'figures')
    monthly = cleaned.set_index('InvoiceDate').Quantity.resample('MS').sum()
    top_country = cleaned.groupby('Country').SalesRevenue.sum().sort_values(ascending=False)
    summary = {'raw': profile(raw), 'cleaned': profile(cleaned), 'excluded_rows': len(audit),
        'overlapping_exclusion_flags': flags, 'outliers_retained': outliers,
        'date_start': str(raw.InvoiceDate.min()), 'date_end': str(raw.InvoiceDate.max()),
        'sales_quantity': int(cleaned.Quantity.sum()), 'sales_revenue_gbp': round(float(cleaned.SalesRevenue.sum()), 2),
        'calendar_days': len(daily), 'days_without_raw_records': int((~daily.HasRawTransactions).sum()),
        'days_without_eligible_sales': int((~daily.HasEligibleSales).sum()),
        'product_description_conflicts': len(conflicts[conflicts > 1]),
        'checks': 'passed: partition, provenance, chronology, business rules, aggregation and CSV reload',
        'figure_count': len(list((reports / 'figures').glob('*.png')))}
    (reports / 'preprocessing_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report = f'''# Phase 1: findings and preprocessing decisions

## Measured results
Original: {len(raw):,} rows × {len(raw.columns)} columns. Cleaned: {len(cleaned):,} rows × {len(cleaned.columns)} columns.
Excluded to a separate audit file: {len(audit):,} rows. Raw exact duplicates: {raw.duplicated().sum():,}.
Coverage: {raw.InvoiceDate.min()} through {raw.InvoiceDate.max()} (naive local timestamps; timezone unspecified).
Eligible gross merchandise units: {cleaned.Quantity.sum():,.0f}; gross revenue: £{cleaned.SalesRevenue.sum():,.2f}.
Raw missing values: {raw.isna().sum().to_dict()}.
Clean missing values: {cleaned[raw.columns].isna().sum().to_dict()}.
Exclusion flags (overlap; do not sum): {flags}.

## Target and scope
Target for later forecasting: daily SalesQuantity, the sum of positive, paid merchandise quantities across this retailer.
SalesRevenue (GBP) is a secondary outcome. These measure gross recorded sales, not net revenue or unconstrained demand.
Cancellations/returns remain in excluded_records.csv; they are meaningful transactions, not automatically errors.
Nonpositive prices/quantities cannot define the chosen paid-sales target. Non-merchandise stock codes are excluded using a documented format heuristic that requires review against a product master if one becomes available.
No store IDs or product categories are supplied. Product and country figures are explicitly labeled; country is customer residence, not store location.

## Cleaning rationale
Original workbook/archive are unchanged. SourceRow maps every retained/excluded record to its Excel row.
Exact duplicate rows keep their first occurrence; identical legitimate lines cannot be distinguished without a line ID. This assumption may undercount real repeated lines.
Whitespace is stripped, identifiers use strings, timestamps use datetime, quantities/prices are numeric.
Missing customer IDs and descriptions are retained; neither is needed for aggregate forecasting. Missing countries remain unknown.
No full-history description filling is used: {len(conflicts[conflicts > 1]):,} product codes have multiple descriptions (see conflict table).
Chronological ordering uses timestamp and source row. Invalid essential keys, dates or nonfinite numerical values are quarantined.
IQR fences are descriptive only: {outliers}. All eligible sales peaks remain; wholesale orders can be genuine.

## EDA findings
Highest observed monthly unit total: {monthly.idxmax():%Y-%m}, {monthly.max():,.0f} units. December 2011 contains only the beginning of the month and cannot be compared as a full month.
Largest customer-country revenue: {top_country.index[0]}, £{top_country.iloc[0]:,.2f} ({100*top_country.iloc[0]/top_country.sum():.2f}% of eligible revenue).
The histogram uses log(1 + revenue) to expose the smaller transactions while retaining the tail. Box plots show the untrimmed positive tail on log axes.
Daily/monthly trends, product rankings, weekday distributions, correlations and missingness are saved in reports/figures.
Correlations involving SalesRevenue are partly mathematical because revenue equals quantity times price. IDs are not numerical predictors.
Only about one annual cycle is available: weekday/monthly patterns are descriptive, not evidence of stable yearly seasonality or causal effects.

## Missing dates and leakage prevention
The daily calendar has {len(daily)} dates; {(~daily.HasRawTransactions).sum()} have no raw transactions and {(~daily.HasEligibleSales).sum()} have no eligible sales.
Missing daily targets remain blank, not imputed as zero; absent records can indicate closure or incomplete recording. Observation flags and boundary-day markers support later review. First/last days may be partial.
No train/test split, model, encoding, scaling, learned imputation or outlier clipping was fitted. All figures describe the complete historical sample and are not held-out evidence.
In Phase 2, choose a forecast horizon and chronological train/validation/test periods first; fit learned transformations on training only, use shifted historical lags, and never use contemporaneous quantity/revenue to predict that same day's sales.
Future actual prices, product mix and customer composition are unavailable unless demonstrably known at forecast time. Boundary days and incomplete months require explicit evaluation policy.

## Validation
{summary['checks']}. CSV reload checked. Nine figures generated. See JSON and tables for reproducible values.
No predictive accuracy or future forecasts are claimed. Phase 2 remains pending approval.
'''
    (reports / 'phase1_report.md').write_text(report, encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return raw, cleaned, daily, summary

if __name__ == '__main__':
    run()
