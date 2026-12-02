# Phase 1: findings and preprocessing decisions

## Measured results
Original: 541,909 rows × 8 columns. Cleaned: 522,504 rows × 11 columns.
Excluded to a separate audit file: 19,405 rows. Raw exact duplicates: 5,268.
Coverage: 2010-12-01 08:26:00 through 2011-12-09 12:50:00 (naive local timestamps; timezone unspecified).
Eligible gross merchandise units: 5,561,280; gross revenue: £10,246,820.87.
Raw missing values: {'InvoiceNo': 0, 'StockCode': 0, 'Description': 1454, 'Quantity': 0, 'InvoiceDate': 0, 'UnitPrice': 0, 'CustomerID': 135080, 'Country': 0}.
Clean missing values: {'InvoiceNo': 0, 'StockCode': 0, 'Description': 0, 'Quantity': 0, 'InvoiceDate': 0, 'UnitPrice': 0, 'CustomerID': 131354, 'Country': 0}.
Exclusion flags (overlap; do not sum): {'exact_duplicate': 5268, 'invalid_date_or_key': 0, 'cancellation': 9288, 'invalid_quantity': 10624, 'invalid_price': 2517, 'non_merchandise_code': 2995}.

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
No full-history description filling is used: 217 product codes have multiple descriptions (see conflict table).
Chronological ordering uses timestamp and source row. Invalid essential keys, dates or nonfinite numerical values are quarantined.
IQR fences are descriptive only: {'Quantity': {'lower_fence': -15.5, 'upper_fence': 28.5, 'flagged_rows': 26815, 'maximum': 80995.0}, 'UnitPrice': {'lower_fence': -3.0700000000000003, 'upper_fence': 8.45, 'flagged_rows': 35744, 'maximum': 649.5}, 'SalesRevenue': {'lower_fence': -16.800000000000004, 'upper_fence': 38.400000000000006, 'flagged_rows': 41118, 'maximum': 168469.6}}. All eligible sales peaks remain; wholesale orders can be genuine.

## EDA findings
Highest observed monthly unit total: 2011-11, 746,951 units. December 2011 contains only the beginning of the month and cannot be compared as a full month.
Largest customer-country revenue: United Kingdom, £8,724,045.22 (85.14% of eligible revenue).
The histogram uses log(1 + revenue) to expose the smaller transactions while retaining the tail. Box plots show the untrimmed positive tail on log axes.
Daily/monthly trends, product rankings, weekday distributions, correlations and missingness are saved in reports/figures.
Correlations involving SalesRevenue are partly mathematical because revenue equals quantity times price. IDs are not numerical predictors.
Only about one annual cycle is available: weekday/monthly patterns are descriptive, not evidence of stable yearly seasonality or causal effects.

## Missing dates and leakage prevention
The daily calendar has 374 dates; 69 have no raw transactions and 69 have no eligible sales.
Missing daily targets remain blank, not imputed as zero; absent records can indicate closure or incomplete recording. Observation flags and boundary-day markers support later review. First/last days may be partial.
No train/test split, model, encoding, scaling, learned imputation or outlier clipping was fitted. All figures describe the complete historical sample and are not held-out evidence.
In Phase 2, choose a forecast horizon and chronological train/validation/test periods first; fit learned transformations on training only, use shifted historical lags, and never use contemporaneous quantity/revenue to predict that same day's sales.
Future actual prices, product mix and customer composition are unavailable unless demonstrably known at forecast time. Boundary days and incomplete months require explicit evaluation policy.

## Validation
passed: partition, provenance, chronology, business rules, aggregation and CSV reload. CSV reload checked. Nine figures generated. See JSON and tables for reproducible values.
No predictive accuracy or future forecasts are claimed. Phase 2 remains pending approval.
