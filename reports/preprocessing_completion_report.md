# Phase 1 Completion Report: Data Understanding, EDA and Preprocessing

**Case study:** Retail Sales Forecasting Using Data Mining Techniques  
**Academic milestone:** historical data collection, exploratory analysis and preprocessing only.  
**Audit date:** 28 November 2026 (Asia/Kolkata).

## 1. Problem statement

Retail planning depends on reliable historical sales records. Raw invoice data may contain cancellations, returns, repeated rows, missing identifiers and unusually large orders. Treating every row as an ordinary sale can distort totals and make later analysis unreliable. This case study prepares an auditable historical sales dataset and daily calendar for subsequent work. This report ends at preprocessing and contains no trained-model results or future predictions.

## 2. Objectives

- Verify the original public dataset, its attributes and integrity.
- Understand sales distributions, time patterns, products, customer countries and data-quality issues.
- Define which records contribute to gross merchandise sales and explain every exclusion.
- Preserve useful identifiers, original dates and genuine or uncertain sales peaks for review.
- Produce chronologically sorted transaction data and a daily target calendar without inventing missing sales.
- Verify reproducibility and document what must still be decided before later analysis.

## 3. Dataset source, description and integrity

Source: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), contributed by Daqing Chen (2015), [DOI:10.24432/C5BW33](https://doi.org/10.24432/C5BW33). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The official record describes invoices from a UK online gift retailer, including wholesale customers, during December 2010–December 2011.

Download: [official original ZIP](https://archive.ics.uci.edu/static/public/352/online+retail.zip). To reproduce manually, download and extract Online Retail.xlsx to data/raw/ while retaining the ZIP. No authentication or synthetic substitute is needed.

The actual workbook has **541,909 invoice lines and 8 columns**, with sheet(s) Online Retail. UCI's six-feature count excludes its two designated identifier fields; it does not mean the workbook has only six columns. Timestamp coverage is **2010-12-01 08:26:00 to 2011-12-09 12:50:00**. UCI's general page marks missing values as absent, but direct inspection finds missing descriptions and customer IDs. The measured workbook counts take precedence for this analysis.

Integrity checks passed: ZIP member CRC, extracted workbook equal to the preserved workbook, and local SHA-256 equal to the original source manifest. Official download check: downloaded official UCI archive; workbook is byte-identical.

- Workbook bytes: 23,715,344.
- Workbook SHA-256: `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`.
- Original archive SHA-256: `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b`.
- Detailed source audit: [source_verification.json](phase1_audit/source_verification.json).

The local manifest alone records local consistency rather than an independently published UCI checksum. Comparing the workbook with the official archive provides the additional source check. Original raw files were not modified.

## 4. Attribute descriptions

| Attribute | Meaning | Cleaned logical type |
| --- | --- | --- |
| InvoiceNo | Invoice identifier; a leading C marks a cancellation. | string identifier |
| StockCode | Product identifier; retain letters and leading zeros. | string identifier |
| Description | Product description; a code can have several descriptions. | nullable string |
| Quantity | Signed units on the original invoice line; retained lines have positive integer units. | integer |
| InvoiceDate | Invoice timestamp; source timezone is not specified. | datetime64[ns] |
| UnitPrice | Price per unit in pounds sterling (GBP). | float |
| CustomerID | Customer identifier; missing values do not prevent aggregate sales analysis. | nullable string identifier |
| Country | Customer country, not a store or warehouse location. | string |

InvoiceNo and StockCode are categorical identifiers even when they look numerical. CustomerID is converted through a nullable integer to a nullable string so missing customers are not represented by the literal text "nan" or an invented number. Prices are floating point; rounding is used for reported GBP totals, not to alter source prices. CSV exports store text values rather than a schema: parse dates and explicitly request string identifier types when reloading.

## 5. Exploratory data analysis and graph verification

All nine original Phase 1 figures were visually inspected and their plotted summaries recomputed from the actual records. The distribution and heatmap were consistent; presentation issues included missing units on horizontal bar charts, verbose monthly timestamps, an unlabeled daily date axis, and the outlier figure's shared title replacing its last panel title. Those are presentation issues, not changes to data.

The nine figures below are clearly labelled **audit presentation copies** regenerated from the same data. They add explicit units, short month labels, a named correlation scale and an explicit unknown Saturday position. Legends are provided where groups or series need distinction; a single-series plot does not require a redundant legend. Existing original figures and all previously completed outputs remain unchanged. See [figure_audit.csv](phase1_audit/figure_audit.csv) for the one-to-one inspection record.

### Sales distribution

![Sales distribution](phase1_audit/figures/01_sales_distribution.png)

The median eligible line revenue is GBP 9.90; the 95th percentile is GBP 59.40 and the 99th percentile is GBP 179.00. The long upper tail is displayed with log(1 + revenue), without changing or dropping any invoice value.

### Daily sales

![Daily sales](phase1_audit/figures/02_daily_sales.png)

The calendar contains 374 days, 305 with recorded eligible sales and 69 unknown days. Line gaps represent missing outcomes, not zero demand. The first and last dates may cover only part of a day.

### Monthly sales

![Monthly sales](phase1_audit/figures/03_monthly_sales.png)

November 2011 has the largest recorded monthly quantity, 746,951 units. December 2011 has 312,646 units through December 9 only; it must not be treated as a complete month. These are recorded totals, not coverage-adjusted monthly demand.

### Product sales

![Product sales](phase1_audit/figures/04_product_sales.png)

Product 23843 has the highest eligible gross quantity, 80,995 units. This ranking includes extreme orders and ignores their later cancellations under the chosen gross target. It is not proof of recurring demand. Product categories are not supplied.

### Customer-country sales

![Customer-country sales](phase1_audit/figures/05_country_sales.png)

UK customers account for GBP 8,724,045.22, or 85.14% of eligible revenue. This is customer geography, not sales by store; no store ID exists.

### Weekly patterns

![Weekly patterns](phase1_audit/figures/06_weekday_patterns.png)

The observed-day median is 19,883 units for Thursday and 8,096 units for Sunday. No Saturday has an observed target. Weekday comparisons exclude unknown days; one annual cycle is insufficient to establish stable yearly seasonality or explain causation.

### Correlation heatmap

![Correlation heatmap](phase1_audit/figures/07_correlations.png)

Pearson correlation is 0.9156 for quantity versus line revenue, -0.0221 for quantity versus unit price, and 0.0613 for unit price versus revenue. Revenue is calculated from quantity and price, so these are partly arithmetic relationships, not independent predictive discoveries.

### Outliers

![Outliers](phase1_audit/figures/08_outliers.png)

Box plots retain all eligible quantities and prices. Logarithmic axes make the tails visible. Points outside IQR fences are candidates for review, not automatically errors or proven genuine demand peaks. No eligible row was removed solely for being large.

### Missing-value analysis

![Missing-value analysis](phase1_audit/figures/09_missing_values.png)

Original missing counts are 1,454 descriptions and 135,080 customer IDs. After business-rule exclusions, descriptions have no missing values and 131,354 customer IDs remain missing. Descriptions were not imputed: rows without descriptions happened to fail other eligibility rules. The customer-ID missing percentage can rise despite a lower count because the cleaned dataset is smaller.

## 6. Data preprocessing techniques and decisions

### 6.1 Target definition

The final target is **daily SalesQuantity**, the sum of positive eligible Quantity by SalesDate. Eligibility requires a positive finite unit price, positive integer quantity, valid essential keys/date, a merchandise-shaped stock code, no cancellation invoice prefix and no excess exact duplicate. SalesRevenue is a secondary descriptive total, not an additional forecasting feature created in this milestone.

"Paid merchandise" is an operational shorthand for a positive-price line. This dataset does not verify settlement, stock availability, unconstrained demand or completed payment. The target is **gross recorded merchandise sales**, not net sales after returns. The cleaned data contains **5,561,280 units** and **GBP 10,246,820.87** of line revenue.

### 6.2 Missing values

| Column | OriginalType | CleanedType | MissingOriginal | MissingCleaned | MissingOriginalPercent | MissingCleanedPercent |
| --- | --- | --- | --- | --- | --- | --- |
| InvoiceNo | object | string | 0 | 0 | 0.0000 | 0.0000 |
| StockCode | object | string | 0 | 0 | 0.0000 | 0.0000 |
| Description | object | string | 1454 | 0 | 0.2683 | 0.0000 |
| Quantity | int64 | int64 | 0 | 0 | 0.0000 | 0.0000 |
| InvoiceDate | datetime64[ns] | datetime64[ns] | 0 | 0 | 0.0000 | 0.0000 |
| UnitPrice | float64 | float64 | 0 | 0 | 0.0000 | 0.0000 |
| CustomerID | float64 | string | 135080 | 131354 | 24.9267 | 25.1393 |
| Country | object | string | 0 | 0 | 0.0000 | 0.0000 |

Missing CustomerID values remain unknown because daily aggregate sales do not require customer identity. Missing descriptions are not filled using other dates or future records. All missing-description rows are absent from the eligible export as a consequence of other eligibility rules, not a separate rule deleting missing descriptions. Neither a missing customer nor a missing description is itself an exclusion reason. Other original columns have no measured missing values.

### 6.3 Duplicate handling

There are **5,268 excess exact duplicate rows** across the original eight attributes. The first occurrence is kept if otherwise eligible; later occurrences are sent to the exclusion audit. SourceRow is excluded from duplicate comparison because it is unique by design. The cleaned export has zero duplicates across the original columns.

This is an explicit assumption: identical legitimate invoice lines cannot be distinguished from duplicated records without a unique line identifier. Therefore, duplicate removal can undercount genuine repeated lines. The audit retains every excluded source row so that the policy can be reviewed without losing the original records.

### 6.4 Dates, identifiers and inconsistent values

InvoiceDate is parsed as datetime, SalesDate is its normalized calendar date, and rows are ordered by InvoiceDate then SourceRow. Identifiers and descriptions are strings with surrounding whitespace removed; blank strings become missing. Quantity and UnitPrice are numerical, and essential nonfinite/invalid values are excluded. Dates are not assigned an invented timezone.

There are **217 product codes with multiple nonmissing descriptions** in eligible records. Descriptions are preserved rather than forced to a full-history majority label; product-level aggregation uses StockCode. No external product/category mapping is fabricated.

### 6.5 Cancellations, returns, invalid values and other codes

| Rule | Flagged rows |
| --- | --- |
| exact_duplicate | 5268 |
| invalid_date_or_key | 0 |
| cancellation | 9288 |
| invalid_quantity | 10624 |
| invalid_price | 2517 |
| non_merchandise_code | 2995 |

**These counts overlap and must not be added.** Their union is **19,405 excluded records**, each saved once with all applicable reasons in data/processed/excluded_records.csv. An independent reason-combination table reconciles exactly to that union: [exclusion_combinations.csv](phase1_audit/exclusion_combinations.csv).

- Invoice numbers starting with C are cancellation records under the source documentation. They are valid business events but outside the chosen gross-positive-sales target.
- The original file contains 10,624 negative-quantity rows and 0 zero-quantity rows. Negative quantities include returns/cancellations or adjustments; their precise business type is not always recoverable from the available attributes. They are audited rather than relabelled as ordinary sales.
- There are 2,515 zero-price rows and 2 negative-price rows. These do not meet the positive-price target definition. Nonfinite prices or quantities and fractional quantities would also fail eligibility; the reason table records the actual observed counts.
- Stock codes must match five digits optionally followed by letters. This retains the documented merchandise-style identifiers and excludes service/adjustment codes. It is a heuristic rather than a verified product master, and could exclude valid unusual products. Its affected records remain reviewable.
- No essential date or key failed the current parsing/key check. This verifies the implemented missing-key/date rule, not every possible business constraint on invoice identifiers.

### 6.6 Outliers

| Column | LowerFence | UpperFence | FlaggedRetained | Maximum | RemovedByOutlierRule |
| --- | --- | --- | --- | --- | --- |
| Quantity | -15.5000 | 28.5000 | 26815 | 80,995.0000 | 0 |
| UnitPrice | -3.0700 | 8.4500 | 35744 | 649.5000 | 0 |
| SalesRevenue | -16.8000 | 38.4000 | 41118 | 168,469.6000 | 0 |

An IQR fence is Q1 − 1.5×IQR or Q3 + 1.5×IQR. Counts are computed on eligible lines, and a line can be flagged in several columns. These fences are used only to describe unusual values: **zero eligible rows were removed by an outlier rule**. Large wholesale orders, mistakes and later-cancelled orders can all create peaks. Because cancellation records are excluded from this gross target, even a later-reversed positive order remains in gross sales. Outliers are not automatically declared genuine demand.

### 6.7 Daily aggregation and the 69 missing transaction days

The exported daily calendar contains **374 dates × 10 columns**. Grouping the eligible invoice lines by SalesDate reproduces daily quantity, revenue and line counts. Their sums reconcile to 5,561,280 units, GBP 10,246,820.87 and 522,504 lines.

There are **305 observed days and 69 days without any raw transaction record**. On those 69 dates, SalesQuantity, SalesRevenue and TransactionLines are all missing; they have **not been replaced by zero**. The entire daily table contains **0 explicit zero sales targets**.

Unknown days by weekday: {'Friday': 4, 'Monday': 6, 'Saturday': 53, 'Sunday': 3, 'Thursday': 1, 'Tuesday': 1, 'Wednesday': 1}. All 53 Saturdays lack transactions; other gaps include holiday periods. This suggests a schedule or coverage issue but cannot establish zero sales or confirmed closure. HasRawTransactions and HasEligibleSales distinguish observation status. BoundaryDay flags the first and last recorded dates because those days may be partial. The missing dates are listed in [missing_transaction_days.csv](phase1_audit/missing_transaction_days.csv).

The final month is incomplete, and the final timestamp is 12:50 on December 9, 2011. Phase 1 preserves those source records and flags boundary days instead of silently discarding them. A later study must choose a documented coverage/boundary policy before evaluating results.

### 6.8 Data leakage check

Phase 1 applies fixed row eligibility rules, first-occurrence duplicate handling and chronological aggregation. It fits no scaler, encoder, statistical imputer or model, fills no description from later transactions, and never backfills unknown daily targets. A prefix-invariance check confirms that appending a later input row does not change earlier retained rows. Raw records remain available for audit.

The full-history graphs and IQR statistics are descriptive EDA only; their results are not used to fit or clip the exported data. No contemporaneous revenue, quantity or line-count predictor has been engineered for forecasting at this milestone. These quantities would require careful timing restrictions if used in subsequent work. Later learned preprocessing must be fitted on training periods only.

## 7. Before-and-after comparison

| Measure | Original | Cleaned |
| --- | --- | --- |
| Rows | 541909 | 522504 |
| Columns | 8 | 11 |
| Total missing cells in original eight columns | 136534 | 131354 |
| Exact duplicate excess rows (original eight columns) | 5268 | 0 |
| Excluded rows, union of rules | 0 | 19405 |
| Rows retained (%) | 100.0000 | 96.4191 |
| Line target before aggregation | Quantity (signed, includes returns/adjustments) | Quantity (positive paid merchandise) |
| Final daily target | Not yet aggregated | SalesQuantity: sum of eligible Quantity by SalesDate |
| Processed columns | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country | SourceRow, InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country, SalesRevenue, SalesDate |

Data retention is **96.4191%** = 522,504 / 541,909 × 100. Exclusion is a union of business/quality rules, not necessarily a set of erroneous source records. For machine-readable comparisons use [before_after_comparison.csv](phase1_audit/before_after_comparison.csv), [column_comparison.csv](phase1_audit/column_comparison.csv) and [exclusion_reasons.csv](phase1_audit/exclusion_reasons.csv).

## 8. Final cleaned datasets

**data/processed/retail_sales_cleaned.csv:** 522,504 rows × 11 columns, sorted chronologically. It preserves all eight original attributes and adds:

| Added column | Meaning | Type |
| --- | --- | --- |
| SourceRow | Original Excel row number including the header offset; used to trace every record. | integer |
| SalesRevenue | Quantity × UnitPrice for an eligible invoice line, in GBP. | float |
| SalesDate | InvoiceDate normalized to the calendar date. | datetime64[ns] |

Complete column order: `SourceRow, InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country, SalesRevenue, SalesDate`.

**data/processed/daily_sales.csv:** 374 rows × 10 columns. Column order: `SalesDate, SalesQuantity, SalesRevenue, TransactionLines, HasRawTransactions, HasEligibleSales, BoundaryDay, Year, Month, DayOfWeek`. SalesQuantity is the final daily target; the date, observation indicators and boundary markers must be preserved. Year, Month and DayOfWeek are descriptive calendar fields already present in Phase 1.

**data/processed/excluded_records.csv:** 19,405 rows, including source provenance and ExclusionReasons. Together with the eligible export, it partitions every original Excel record exactly once. This audit does not change any of these files.

## 9. Execution and final verification

The original Phase 1 pipeline and notebooks 01–03 were copied unchanged and executed in reports/phase1_audit/execution/. That folder contains only original inputs and Phase 1 code; no model-training code was imported. The isolated run prevents rewriting existing outputs or accidentally mixing later figure files into the Phase 1 figure count or notebook gallery. Original core source code was not modified.

Verified outcomes:

- Original workbook dimensions, attribute names, archive integrity, checksum and official-source match.
- All three processed CSVs reproduced **byte-for-byte**, and original functions independently reproduced their full contents in memory.
- Exact row partition/provenance, duplicate handling, finite positive eligible values, datetime conversion and chronological ordering.
- Daily sums, contiguous calendar dates, observation indicators, two boundary flags and all 69 unknown targets.
- Recomputed November quantity, UK revenue/share, correlations, description conflicts, missingness and outlier counts match the earlier reported findings.
- All nine original figures were inspected; nine presentation copies provide corrected labelling without altering existing files.
- All three Phase 1 notebooks executed successfully with no error outputs.
- **109 pre-existing project files are byte-identical**, including existing model, evaluation and forecasting artifacts. No models were retrained and no later phase was started.

Execution evidence: [verification.json](phase1_audit/verification.json), [notebook_verification.json](phase1_audit/notebook_verification.json), [pipeline log](phase1_audit/pipeline_execution.log), [statistics JSON](phase1_audit/preprocessing_audit_statistics.json), and [preserved file inventory](phase1_audit/preserved_files_before.json). Executed audit notebook copies are available in phase1_audit/execution/notebooks/.

To repeat this audit from the existing project directory:

```powershell
.\.venv\Scripts\python.exe scripts\audit_phase1.py
```

The audit creates only its own report/evidence directory and completion report; it leaves all previous artifacts untouched. The optional fresh source check needs network access; the original local workbook remains the data used for verification.

## 10. Limitations and readiness

The cleaned transaction table and daily calendar are structurally ready for subsequent feature engineering, subject to explicit decisions about unknown days and partial boundaries. The daily target is not a complete gap-free set of known outcomes and must not be passed blindly into a learning algorithm.

Remaining limitations are the uncertain trading calendar, partial boundary periods, duplicate-line ambiguity, stock-code heuristic, missing customer identity, inconsistent descriptions, extreme gross orders that may later be cancelled, and the absence of verified payment/stockout/promotion information. Customer countries are not stores, and no product-category labels exist. About one annual cycle cannot establish reliable annual seasonality. Gross line revenue is not confirmed net accounting revenue.

## 11. Conclusion

Today's milestone is complete through **data preprocessing**. The real source dataset has been verified, descriptive sales patterns and data-quality issues have been documented, and 522,504 eligible invoice lines are preserved with an auditable 19,405-row exclusions file. The daily calendar retains all 69 unknown transaction days honestly. The deliverables provide a reproducible starting point for later work while keeping this academic submission focused on data understanding, EDA and preprocessing.
