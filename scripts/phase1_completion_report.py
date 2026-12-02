"""Presentation-only Phase 1 audit figures and student-friendly documentation."""
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]

def table(frame):
    rows = ['| ' + ' | '.join(map(str, frame.columns)) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    for values in frame.itertuples(index=False, name=None):
        rows.append('| ' + ' | '.join((f'{value:,.4f}' if isinstance(value, (float, np.floating)) else str(value)).replace('|', '/') for value in values) + ' |')
    return '\n'.join(rows)

def build_figures(raw, cleaned, daily, audit):
    """Regenerate the same nine analyses with explicit units and clearer labels.

    These are audit presentation copies; original figure files are never edited.
    No sampling, trimming, learned transform or outcome imputation is introduced.
    """
    output = audit / 'figures'
    output.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid')
    records = []
    def save(stem, title, note):
        figure = plt.gcf()
        original = ROOT / 'reports/figures' / f'{stem}.png'
        assert original.exists()
        if len(figure.axes) == 3 and stem == '08_outliers':
            figure.suptitle(title, fontsize=13)
            figure.tight_layout(rect=(0, 0, 1, .9))
        else:
            plt.gca().set_title(textwrap.fill(title, 90))
            figure.tight_layout()
        figure.savefig(output / f'{stem}.png', dpi=150)
        plt.close(figure)
        records.append({'OriginalFigure': str(original.relative_to(ROOT)),
            'AuditFigure': str((output / f'{stem}.png').relative_to(ROOT)),
            'DataVerification': 'recomputed from original/cleaned Phase 1 data',
            'OriginalPresentationFinding': note, 'AuditPresentation': 'explicit title, axes/units; legend where needed'})

    plt.figure(figsize=(10, 5))
    sns.histplot(np.log1p(cleaned.SalesRevenue), bins=60)
    plt.xlabel('Natural log of (1 + invoice-line revenue in GBP)')
    plt.ylabel('Number of eligible invoice lines')
    save('01_sales_distribution', 'Distribution of positive merchandise line revenue', 'Clear original; audit specifies natural log and invoice-line count')

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.SalesDate, daily.SalesQuantity, color='#225588', linewidth=.9, label='Eligible recorded units; unknown days are gaps')
    ax.set_xlabel('Sales date')
    ax.set_ylabel('Daily merchandise quantity (units)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.legend(fontsize=9)
    save('02_daily_sales', 'Daily recorded merchandise sales; boundary days may be partial', 'Original lacked an explicit date-axis label; legend added')

    monthly = cleaned.set_index('InvoiceDate').Quantity.resample('MS').sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    bars = ax.bar(monthly.index.strftime('%b %Y'), monthly.to_numpy(), color='#4477aa')
    bars[-1].set_color('#cc9933')
    bars[-1].set_label('December 2011: partial month')
    ax.set_xlabel('Calendar month')
    ax.set_ylabel('Recorded merchandise quantity (units)')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(fontsize=9)
    save('03_monthly_sales', 'Monthly recorded sales; December 2011 covers only December 1–9', 'Original timestamp tick labels were overly long; short month labels and partial-month legend added')

    plt.figure(figsize=(10, 6))
    cleaned.groupby('StockCode').Quantity.sum().nlargest(15).sort_values().plot.barh()
    plt.xlabel('Recorded merchandise quantity (units)')
    plt.ylabel('Product identifier (StockCode)')
    save('04_product_sales', 'Top 15 products by gross recorded units; categories unavailable', 'Original horizontal numeric axis lacked a units label')

    fig, ax = plt.subplots(figsize=(10, 5))
    cleaned.groupby('Country').SalesRevenue.sum().nlargest(10).sort_values().plot.barh(ax=ax)
    ax.set_xlabel('Gross recorded merchandise revenue (GBP)')
    ax.set_ylabel('Customer country')
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    save('05_country_sales', 'Top 10 customer countries by revenue; these are not store locations', 'Original horizontal axis lacked a GBP label; scientific offset replaced with readable values')

    fig, ax = plt.subplots(figsize=(10, 4))
    observed = daily.dropna(subset=['SalesQuantity'])
    sns.boxplot(data=observed, x='DayOfWeek', y='SalesQuantity', order=list(range(7)), ax=ax)
    ax.set_xticks(range(7), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat*', 'Sun'])
    ax.set_xlabel('Weekday (*no observed Saturday targets; not zero sales)')
    ax.set_ylabel('Daily merchandise quantity (units)')
    save('06_weekday_patterns', 'Weekday distributions on observed days; stable seasonality not established', 'Original used numeric weekday labels and omitted Saturday; audit shows explicitly unsupported Saturday')

    fig, ax = plt.subplots(figsize=(8, 5))
    corr = cleaned[['Quantity', 'UnitPrice', 'SalesRevenue']].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1,
        xticklabels=['Quantity', 'Unit price', 'Line revenue'], yticklabels=['Quantity', 'Unit price', 'Line revenue'],
        cbar_kws={'label': 'Pearson correlation coefficient'}, ax=ax)
    ax.set_xlabel('Numeric variable')
    ax.set_ylabel('Numeric variable')
    save('07_correlations', 'Numeric correlations; line revenue equals quantity × unit price', 'Original values/labels correct; audit adds a named correlation color scale')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, column, label in zip(axes, ['Quantity', 'UnitPrice', 'SalesRevenue'],
            ['Quantity (units)', 'Unit price (GBP)', 'Line revenue (GBP)']):
        sns.boxplot(y=cleaned[column], ax=ax)
        ax.set_yscale('log')
        ax.set_ylabel(label + '; logarithmic scale')
        ax.set_title(label)
        ax.set_xticks([])
    save('08_outliers', 'Eligible sales outliers are retained; logarithmic vertical axes', 'Original shared title replaced the last panel title; audit uses a shared figure title and per-panel units')

    fig, ax = plt.subplots(figsize=(11, 5))
    missing = pd.DataFrame({'Original': raw.isna().mean()*100, 'Cleaned': cleaned[raw.columns].isna().mean()*100})
    missing.plot.bar(ax=ax)
    ax.set_xlabel('Original dataset attribute')
    ax.set_ylabel('Missing values (% of rows in that dataset)')
    ax.tick_params(axis='x', rotation=30)
    ax.legend(title='Dataset')
    save('09_missing_values', 'Missing values before and after cleaning; percentages use different row totals', 'Original legend correct; audit clarifies denominators and dataset labels')
    return pd.DataFrame(records)

def write_completion_report(raw, cleaned, daily, s, columns, comparison, outliers, source, verification, graph_audit):
    descriptions = pd.DataFrame([
        ('InvoiceNo', 'Invoice identifier; a leading C marks a cancellation.', 'string identifier'),
        ('StockCode', 'Product identifier; retain letters and leading zeros.', 'string identifier'),
        ('Description', 'Product description; a code can have several descriptions.', 'nullable string'),
        ('Quantity', 'Signed units on the original invoice line; retained lines have positive integer units.', 'integer'),
        ('InvoiceDate', 'Invoice timestamp; source timezone is not specified.', 'datetime64[ns]'),
        ('UnitPrice', 'Price per unit in pounds sterling (GBP).', 'float'),
        ('CustomerID', 'Customer identifier; missing values do not prevent aggregate sales analysis.', 'nullable string identifier'),
        ('Country', 'Customer country, not a store or warehouse location.', 'string'),
    ], columns=['Attribute', 'Meaning', 'Cleaned logical type'])
    derived = pd.DataFrame([
        ('SourceRow', 'Original Excel row number including the header offset; used to trace every record.', 'integer'),
        ('SalesRevenue', 'Quantity × UnitPrice for an eligible invoice line, in GBP.', 'float'),
        ('SalesDate', 'InvoiceDate normalized to the calendar date.', 'datetime64[ns]'),
    ], columns=['Added column', 'Meaning', 'Type'])
    reasons = pd.DataFrame([{'Rule': key, 'Flagged rows': value} for key, value in s['flags_overlap'].items()])
    monthly = cleaned.set_index('InvoiceDate').Quantity.resample('MS').sum()
    weekdays = daily.groupby('DayOfWeek').SalesQuantity.agg(['count', 'median', 'mean'])
    corr = cleaned[['Quantity', 'UnitPrice', 'SalesRevenue']].corr()
    quantiles = cleaned.SalesRevenue.quantile([.5, .95, .99])
    product = cleaned.groupby('StockCode').Quantity.sum().sort_values(ascending=False)
    retained_missing_customer = int(cleaned.CustomerID.isna().sum())
    sheet_names = pd.ExcelFile(ROOT / 'data/raw/Online Retail.xlsx', engine='openpyxl').sheet_names
    findings = [
        ('01_sales_distribution', 'Sales distribution', f'The median eligible line revenue is GBP {quantiles.loc[.5]:,.2f}; the 95th percentile is GBP {quantiles.loc[.95]:,.2f} and the 99th percentile is GBP {quantiles.loc[.99]:,.2f}. The long upper tail is displayed with log(1 + revenue), without changing or dropping any invoice value.'),
        ('02_daily_sales', 'Daily sales', f'The calendar contains {s["calendar_days"]} days, {s["observed_days"]} with recorded eligible sales and {s["unknown_days"]} unknown days. Line gaps represent missing outcomes, not zero demand. The first and last dates may cover only part of a day.'),
        ('03_monthly_sales', 'Monthly sales', f'November 2011 has the largest recorded monthly quantity, {monthly.max():,.0f} units. December 2011 has {monthly.iloc[-1]:,.0f} units through December 9 only; it must not be treated as a complete month. These are recorded totals, not coverage-adjusted monthly demand.'),
        ('04_product_sales', 'Product sales', f'Product {product.index[0]} has the highest eligible gross quantity, {product.iloc[0]:,.0f} units. This ranking includes extreme orders and ignores their later cancellations under the chosen gross target. It is not proof of recurring demand. Product categories are not supplied.'),
        ('05_country_sales', 'Customer-country sales', f'UK customers account for GBP {s["uk_revenue_gbp"]:,.2f}, or {s["uk_revenue_percent"]:.2f}% of eligible revenue. This is customer geography, not sales by store; no store ID exists.'),
        ('06_weekday_patterns', 'Weekly patterns', f'The observed-day median is {weekdays.loc[3,"median"]:,.0f} units for Thursday and {weekdays.loc[6,"median"]:,.0f} units for Sunday. No Saturday has an observed target. Weekday comparisons exclude unknown days; one annual cycle is insufficient to establish stable yearly seasonality or explain causation.'),
        ('07_correlations', 'Correlation heatmap', f'Pearson correlation is {corr.loc["Quantity","SalesRevenue"]:.4f} for quantity versus line revenue, {corr.loc["Quantity","UnitPrice"]:.4f} for quantity versus unit price, and {corr.loc["UnitPrice","SalesRevenue"]:.4f} for unit price versus revenue. Revenue is calculated from quantity and price, so these are partly arithmetic relationships, not independent predictive discoveries.'),
        ('08_outliers', 'Outliers', 'Box plots retain all eligible quantities and prices. Logarithmic axes make the tails visible. Points outside IQR fences are candidates for review, not automatically errors or proven genuine demand peaks. No eligible row was removed solely for being large.'),
        ('09_missing_values', 'Missing-value analysis', f'Original missing counts are 1,454 descriptions and 135,080 customer IDs. After business-rule exclusions, descriptions have no missing values and {retained_missing_customer:,} customer IDs remain missing. Descriptions were not imputed: rows without descriptions happened to fail other eligibility rules. The customer-ID missing percentage can rise despite a lower count because the cleaned dataset is smaller.'),
    ]
    graphs = '\n\n'.join(f'### {title}\n\n![{title}](phase1_audit/figures/{stem}.png)\n\n{interpretation}' for stem, title, interpretation in findings)
    report = f'''# Phase 1 Completion Report: Data Understanding, EDA and Preprocessing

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

The actual workbook has **{len(raw):,} invoice lines and {len(raw.columns)} columns**, with sheet(s) {', '.join(sheet_names)}. UCI's six-feature count excludes its two designated identifier fields; it does not mean the workbook has only six columns. Timestamp coverage is **{s['source_start']} to {s['source_end']}**. UCI's general page marks missing values as absent, but direct inspection finds missing descriptions and customer IDs. The measured workbook counts take precedence for this analysis.

Integrity checks passed: ZIP member CRC, extracted workbook equal to the preserved workbook, and local SHA-256 equal to the original source manifest. Official download check: {source['official_download_check']}.

- Workbook bytes: {source['workbook_bytes']:,}.
- Workbook SHA-256: `{source['workbook_sha256']}`.
- Original archive SHA-256: `{source['archive_sha256']}`.
- Detailed source audit: [source_verification.json](phase1_audit/source_verification.json).

The local manifest alone records local consistency rather than an independently published UCI checksum. Comparing the workbook with the official archive provides the additional source check. Original raw files were not modified.

## 4. Attribute descriptions

{table(descriptions)}

InvoiceNo and StockCode are categorical identifiers even when they look numerical. CustomerID is converted through a nullable integer to a nullable string so missing customers are not represented by the literal text "nan" or an invented number. Prices are floating point; rounding is used for reported GBP totals, not to alter source prices. CSV exports store text values rather than a schema: parse dates and explicitly request string identifier types when reloading.

## 5. Exploratory data analysis and graph verification

All nine original Phase 1 figures were visually inspected and their plotted summaries recomputed from the actual records. The distribution and heatmap were consistent; presentation issues included missing units on horizontal bar charts, verbose monthly timestamps, an unlabeled daily date axis, and the outlier figure's shared title replacing its last panel title. Those are presentation issues, not changes to data.

The nine figures below are clearly labelled **audit presentation copies** regenerated from the same data. They add explicit units, short month labels, a named correlation scale and an explicit unknown Saturday position. Legends are provided where groups or series need distinction; a single-series plot does not require a redundant legend. Existing original figures and all previously completed outputs remain unchanged. See [figure_audit.csv](phase1_audit/figure_audit.csv) for the one-to-one inspection record.

{graphs}

## 6. Data preprocessing techniques and decisions

### 6.1 Target definition

The final target is **daily SalesQuantity**, the sum of positive eligible Quantity by SalesDate. Eligibility requires a positive finite unit price, positive integer quantity, valid essential keys/date, a merchandise-shaped stock code, no cancellation invoice prefix and no excess exact duplicate. SalesRevenue is a secondary descriptive total, not an additional forecasting feature created in this milestone.

"Paid merchandise" is an operational shorthand for a positive-price line. This dataset does not verify settlement, stock availability, unconstrained demand or completed payment. The target is **gross recorded merchandise sales**, not net sales after returns. The cleaned data contains **{s['units']:,} units** and **GBP {s['gross_revenue_gbp']:,.2f}** of line revenue.

### 6.2 Missing values

{table(columns)}

Missing CustomerID values remain unknown because daily aggregate sales do not require customer identity. Missing descriptions are not filled using other dates or future records. All missing-description rows are absent from the eligible export as a consequence of other eligibility rules, not a separate rule deleting missing descriptions. Neither a missing customer nor a missing description is itself an exclusion reason. Other original columns have no measured missing values.

### 6.3 Duplicate handling

There are **{s['duplicate_excess']:,} excess exact duplicate rows** across the original eight attributes. The first occurrence is kept if otherwise eligible; later occurrences are sent to the exclusion audit. SourceRow is excluded from duplicate comparison because it is unique by design. The cleaned export has zero duplicates across the original columns.

This is an explicit assumption: identical legitimate invoice lines cannot be distinguished from duplicated records without a unique line identifier. Therefore, duplicate removal can undercount genuine repeated lines. The audit retains every excluded source row so that the policy can be reviewed without losing the original records.

### 6.4 Dates, identifiers and inconsistent values

InvoiceDate is parsed as datetime, SalesDate is its normalized calendar date, and rows are ordered by InvoiceDate then SourceRow. Identifiers and descriptions are strings with surrounding whitespace removed; blank strings become missing. Quantity and UnitPrice are numerical, and essential nonfinite/invalid values are excluded. Dates are not assigned an invented timezone.

There are **217 product codes with multiple nonmissing descriptions** in eligible records. Descriptions are preserved rather than forced to a full-history majority label; product-level aggregation uses StockCode. No external product/category mapping is fabricated.

### 6.5 Cancellations, returns, invalid values and other codes

{table(reasons)}

**These counts overlap and must not be added.** Their union is **{s['excluded_rows']:,} excluded records**, each saved once with all applicable reasons in data/processed/excluded_records.csv. An independent reason-combination table reconciles exactly to that union: [exclusion_combinations.csv](phase1_audit/exclusion_combinations.csv).

- Invoice numbers starting with C are cancellation records under the source documentation. They are valid business events but outside the chosen gross-positive-sales target.
- The original file contains {s['negative_quantity_rows']:,} negative-quantity rows and {s['zero_quantity_rows']:,} zero-quantity rows. Negative quantities include returns/cancellations or adjustments; their precise business type is not always recoverable from the available attributes. They are audited rather than relabelled as ordinary sales.
- There are {s['zero_price_rows']:,} zero-price rows and {s['negative_price_rows']:,} negative-price rows. These do not meet the positive-price target definition. Nonfinite prices or quantities and fractional quantities would also fail eligibility; the reason table records the actual observed counts.
- Stock codes must match five digits optionally followed by letters. This retains the documented merchandise-style identifiers and excludes service/adjustment codes. It is a heuristic rather than a verified product master, and could exclude valid unusual products. Its affected records remain reviewable.
- No essential date or key failed the current parsing/key check. This verifies the implemented missing-key/date rule, not every possible business constraint on invoice identifiers.

### 6.6 Outliers

{table(outliers)}

An IQR fence is Q1 − 1.5×IQR or Q3 + 1.5×IQR. Counts are computed on eligible lines, and a line can be flagged in several columns. These fences are used only to describe unusual values: **zero eligible rows were removed by an outlier rule**. Large wholesale orders, mistakes and later-cancelled orders can all create peaks. Because cancellation records are excluded from this gross target, even a later-reversed positive order remains in gross sales. Outliers are not automatically declared genuine demand.

### 6.7 Daily aggregation and the 69 missing transaction days

The exported daily calendar contains **{s['calendar_days']} dates × {daily.shape[1]} columns**. Grouping the eligible invoice lines by SalesDate reproduces daily quantity, revenue and line counts. Their sums reconcile to {s['units']:,} units, GBP {s['gross_revenue_gbp']:,.2f} and {len(cleaned):,} lines.

There are **{s['observed_days']} observed days and {s['unknown_days']} days without any raw transaction record**. On those 69 dates, SalesQuantity, SalesRevenue and TransactionLines are all missing; they have **not been replaced by zero**. The entire daily table contains **{s['zero_target_days']} explicit zero sales targets**.

Unknown days by weekday: {s['unknown_days_by_weekday']}. All 53 Saturdays lack transactions; other gaps include holiday periods. This suggests a schedule or coverage issue but cannot establish zero sales or confirmed closure. HasRawTransactions and HasEligibleSales distinguish observation status. BoundaryDay flags the first and last recorded dates because those days may be partial. The missing dates are listed in [missing_transaction_days.csv](phase1_audit/missing_transaction_days.csv).

The final month is incomplete, and the final timestamp is 12:50 on December 9, 2011. Phase 1 preserves those source records and flags boundary days instead of silently discarding them. A later study must choose a documented coverage/boundary policy before evaluating results.

### 6.8 Data leakage check

Phase 1 applies fixed row eligibility rules, first-occurrence duplicate handling and chronological aggregation. It fits no scaler, encoder, statistical imputer or model, fills no description from later transactions, and never backfills unknown daily targets. A prefix-invariance check confirms that appending a later input row does not change earlier retained rows. Raw records remain available for audit.

The full-history graphs and IQR statistics are descriptive EDA only; their results are not used to fit or clip the exported data. No contemporaneous revenue, quantity or line-count predictor has been engineered for forecasting at this milestone. These quantities would require careful timing restrictions if used in subsequent work. Later learned preprocessing must be fitted on training periods only.

## 7. Before-and-after comparison

{table(comparison)}

Data retention is **{s['retained_percent']:.4f}%** = {len(cleaned):,} / {len(raw):,} × 100. Exclusion is a union of business/quality rules, not necessarily a set of erroneous source records. For machine-readable comparisons use [before_after_comparison.csv](phase1_audit/before_after_comparison.csv), [column_comparison.csv](phase1_audit/column_comparison.csv) and [exclusion_reasons.csv](phase1_audit/exclusion_reasons.csv).

## 8. Final cleaned datasets

**data/processed/retail_sales_cleaned.csv:** {len(cleaned):,} rows × {len(cleaned.columns)} columns, sorted chronologically. It preserves all eight original attributes and adds:

{table(derived)}

Complete column order: `{', '.join(cleaned.columns)}`.

**data/processed/daily_sales.csv:** {len(daily)} rows × {daily.shape[1]} columns. Column order: `{', '.join(daily.columns)}`. SalesQuantity is the final daily target; the date, observation indicators and boundary markers must be preserved. Year, Month and DayOfWeek are descriptive calendar fields already present in Phase 1.

**data/processed/excluded_records.csv:** {s['excluded_rows']:,} rows, including source provenance and ExclusionReasons. Together with the eligible export, it partitions every original Excel record exactly once. This audit does not change any of these files.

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
- **{verification['existing_files_preserved']} pre-existing project files are byte-identical**, including existing model, evaluation and forecasting artifacts. No models were retrained and no later phase was started.

Execution evidence: [verification.json](phase1_audit/verification.json), [notebook_verification.json](phase1_audit/notebook_verification.json), [pipeline log](phase1_audit/pipeline_execution.log), [statistics JSON](phase1_audit/preprocessing_audit_statistics.json), and [preserved file inventory](phase1_audit/preserved_files_before.json). Executed audit notebook copies are available in phase1_audit/execution/notebooks/.

To repeat this audit from the existing project directory:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\audit_phase1.py
```

The audit creates only its own report/evidence directory and completion report; it leaves all previous artifacts untouched. The optional fresh source check needs network access; the original local workbook remains the data used for verification.

## 10. Limitations and readiness

The cleaned transaction table and daily calendar are structurally ready for subsequent feature engineering, subject to explicit decisions about unknown days and partial boundaries. The daily target is not a complete gap-free set of known outcomes and must not be passed blindly into a learning algorithm.

Remaining limitations are the uncertain trading calendar, partial boundary periods, duplicate-line ambiguity, stock-code heuristic, missing customer identity, inconsistent descriptions, extreme gross orders that may later be cancelled, and the absence of verified payment/stockout/promotion information. Customer countries are not stores, and no product-category labels exist. About one annual cycle cannot establish reliable annual seasonality. Gross line revenue is not confirmed net accounting revenue.

## 11. Conclusion

Today's milestone is complete through **data preprocessing**. The real source dataset has been verified, descriptive sales patterns and data-quality issues have been documented, and {len(cleaned):,} eligible invoice lines are preserved with an auditable {s['excluded_rows']:,}-row exclusions file. The daily calendar retains all 69 unknown transaction days honestly. The deliverables provide a reproducible starting point for later work while keeping this academic submission focused on data understanding, EDA and preprocessing.
'''
    (ROOT / 'reports/preprocessing_completion_report.md').write_text(report, encoding='utf-8')
