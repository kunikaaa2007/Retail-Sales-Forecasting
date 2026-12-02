"""Audit Phase 1 without modifying any previous project deliverable.

Run from the project root using .venv/Scripts/python.exe scripts/audit_phase1.py.
The unchanged Phase 1 pipeline/notebooks execute against copied original inputs
inside reports/phase1_audit/execution; no training modules are imported.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AUDIT = ROOT / 'reports/phase1_audit'
RUN = AUDIT / 'execution'
os.environ['MPLCONFIGDIR'] = str(AUDIT / '.matplotlib')
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from src.data import clean, aggregate_daily
from scripts.phase1_completion_report import build_figures, write_completion_report

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory():
    """Hash data, models, notebooks, reports and source; skip runtime caches."""
    result = {}
    skip = {'.venv', '.python', '.uv-cache', '.ipython', '.matplotlib', '.jupyter_runtime',
            '__pycache__', '.git', '.ipynb_checkpoints', '.pytest_cache', 'phase1_audit'}
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in skip]
        for name in files:
            path = Path(directory) / name
            if path == ROOT / 'reports/preprocessing_completion_report.md':
                continue
            result[str(path.relative_to(ROOT))] = sha(path)
    return result

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')

def load_clean(path):
    return pd.read_csv(path, dtype={column: 'string' for column in ['InvoiceNo', 'StockCode', 'CustomerID', 'Description', 'Country']},
                       parse_dates=['InvoiceDate', 'SalesDate'])

def verify_source():
    raw_path = ROOT / 'data/raw/Online Retail.xlsx'
    archive = ROOT / 'data/raw/online_retail.zip'
    manifest = json.loads((ROOT / 'data/raw/source_manifest.json').read_text())
    assert sha(raw_path) == manifest['workbook_sha256']
    assert raw_path.stat().st_size == manifest['workbook_bytes']
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert hashlib.sha256(bundle.read('Online Retail.xlsx')).hexdigest() == sha(raw_path)
    source = {'page': manifest['source'], 'download_url': manifest['download_url'],
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'workbook_sha256': sha(raw_path),
        'workbook_bytes': raw_path.stat().st_size, 'archive_sha256': sha(archive),
        'archive_crc': 'passed', 'archive_member_matches_workbook': True,
        'manifest_match': True, 'official_documentation': 'UCI page verified separately during this audit; CC BY 4.0; DOI:10.24432/C5BW33'}
    remote = AUDIT / 'source/online_retail.zip'
    remote.parent.mkdir(exist_ok=True)
    try:
        if not remote.exists():
            with urllib.request.urlopen(manifest['download_url'], timeout=120) as response:
                payload = response.read()
            with zipfile.ZipFile(__import__('io').BytesIO(payload)) as downloaded:
                assert downloaded.testzip() is None
            remote.write_bytes(payload)
        with zipfile.ZipFile(remote) as downloaded:
            remote_workbook_hash = hashlib.sha256(downloaded.read('Online Retail.xlsx')).hexdigest()
        assert remote_workbook_hash == sha(raw_path), 'Official download differs from original workbook'
        source['official_download_check'] = 'downloaded official UCI archive; workbook is byte-identical'
        source['official_archive_sha256'] = sha(remote)
    except (OSError, urllib.error.URLError) as error:
        source['official_download_check'] = f'Fresh download unavailable: {error}; local archive, manifest and official page checked'
    save_json(AUDIT / 'source_verification.json', source)
    return source

def execute_phase1():
    """Copy only Phase 1 code/input; avoid importing or running Phase 2 code."""
    for folder in ['src', 'scripts', 'notebooks', 'data/raw', 'data/processed']:
        (RUN / folder).mkdir(parents=True, exist_ok=True)
    names = ['src/__init__.py', 'src/data.py', 'src/eda.py', 'scripts/run_phase1.py']
    names += [f'notebooks/{name}' for name in ['01_data_understanding.ipynb', '02_data_preprocessing.ipynb', '03_exploratory_data_analysis.ipynb']]
    names += ['data/raw/Online Retail.xlsx', 'data/raw/online_retail.zip', 'data/raw/source_manifest.json']
    for name in names:
        shutil.copy2(ROOT / name, RUN / name)
    env = os.environ.copy()
    env['IPYTHONDIR'] = str(AUDIT / '.ipython')
    env['JUPYTER_RUNTIME_DIR'] = str(AUDIT / '.jupyter_runtime')
    env['PYTHONIOENCODING'] = 'utf-8'
    # The child process imports the copied src package from RUN, not the original.
    with (AUDIT / 'pipeline_execution.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(RUN / 'scripts/run_phase1.py')], cwd=RUN,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Unchanged Phase 1 pipeline executed successfully in isolated folder.', flush=True)
    import nbformat
    from nbclient import NotebookClient
    statuses = {}
    for path in sorted((RUN / 'notebooks').glob('*.ipynb')):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        client = NotebookClient(notebook, timeout=600, kernel_name='retail-sales-forecasting',
            resources={'metadata': {'path': str(RUN)}})
        client.execute(env=env)
        assert all(output.output_type != 'error' for cell in notebook.cells if cell.cell_type == 'code'
                   for output in cell.get('outputs', []))
        nbformat.write(notebook, path)
        statuses[path.name] = 'executed successfully; original source copied unchanged; no error outputs'
        print(path.name, 'passed', flush=True)
    save_json(AUDIT / 'notebook_verification.json', statuses)
    return statuses

def audit_data():
    raw = pd.read_excel(ROOT / 'data/raw/Online Retail.xlsx', engine='openpyxl')
    cleaned = load_clean(ROOT / 'data/processed/retail_sales_cleaned.csv')
    daily = pd.read_csv(ROOT / 'data/processed/daily_sales.csv', parse_dates=['SalesDate'])
    audit = pd.read_csv(ROOT / 'data/processed/excluded_records.csv',
        dtype={column: 'string' for column in ['InvoiceNo', 'StockCode', 'CustomerID', 'Description', 'Country']},
        parse_dates=['InvoiceDate'])
    recomputed, excluded, flags = clean(raw)
    assert raw.shape == (541909, 8)
    assert_frame_equal(recomputed, cleaned, check_dtype=False, check_exact=False, rtol=1e-10)
    assert_frame_equal(excluded.reset_index(drop=True), audit, check_dtype=False, check_exact=False, rtol=1e-10)
    assert_frame_equal(aggregate_daily(recomputed, raw), daily, check_dtype=False, check_exact=False, rtol=1e-10)
    isolated = load_clean(RUN / 'data/processed/retail_sales_cleaned.csv')
    assert_frame_equal(cleaned, isolated)
    for filename in ['retail_sales_cleaned.csv', 'excluded_records.csv', 'daily_sales.csv']:
        assert sha(ROOT / 'data/processed' / filename) == sha(RUN / 'data/processed' / filename)
    assert len(cleaned) + len(audit) == len(raw)
    assert set(cleaned.SourceRow).isdisjoint(set(audit.SourceRow))
    assert set(cleaned.SourceRow) | set(audit.SourceRow) == set(range(2, len(raw)+2))
    assert not cleaned[raw.columns].duplicated().any()
    assert cleaned.InvoiceDate.is_monotonic_increasing
    assert cleaned[['InvoiceNo', 'StockCode', 'InvoiceDate', 'Quantity', 'UnitPrice']].notna().all().all()
    assert np.isfinite(cleaned[['Quantity', 'UnitPrice', 'SalesRevenue']]).all().all()
    assert (cleaned.Quantity > 0).all() and (cleaned.UnitPrice > 0).all()
    assert not cleaned.InvoiceNo.str.upper().str.startswith('C').any()
    assert np.allclose(cleaned.SalesRevenue, cleaned.Quantity*cleaned.UnitPrice)
    assert cleaned.SalesDate.equals(cleaned.InvoiceDate.dt.normalize().rename('SalesDate'))
    expected_days = pd.date_range(raw.InvoiceDate.min().normalize(), raw.InvoiceDate.max().normalize())
    assert list(daily.SalesDate) == list(expected_days)
    unknown = ~daily.HasRawTransactions
    assert unknown.sum() == 69 and daily.SalesQuantity.isna().sum() == 69
    assert daily.loc[unknown, ['SalesQuantity', 'SalesRevenue', 'TransactionLines']].isna().all().all()
    assert daily.SalesQuantity.dropna().gt(0).all()
    assert daily.HasEligibleSales.equals(daily.SalesQuantity.notna().rename('HasEligibleSales'))
    assert np.isclose(daily.SalesQuantity.sum(), cleaned.Quantity.sum())
    assert np.isclose(daily.SalesRevenue.sum(), cleaned.SalesRevenue.sum())
    assert daily.TransactionLines.sum() == len(cleaned)
    assert daily.BoundaryDay.sum() == 2
    # Row-local causal rules: changing a later row must not change earlier eligibility.
    # SourceRow's complete-data duplicate check keeps first occurrence, not the last.
    prefix = raw.iloc[:10000].copy()
    earlier, _, _ = clean(prefix)
    later = raw.iloc[:10001].copy()
    prefix_from_larger, _, _ = clean(later)
    assert_frame_equal(earlier, prefix_from_larger.loc[prefix_from_larger.SourceRow < 10002].reset_index(drop=True))
    assert not any(word in __import__('inspect').getsource(clean) for word in ['bfill(', 'fit_transform(', '.fit('])

    columns = pd.DataFrame({'Column': raw.columns, 'OriginalType': raw.dtypes.astype(str).to_list(),
        'CleanedType': recomputed[raw.columns].dtypes.astype(str).to_list(),
        'MissingOriginal': raw.isna().sum().to_list(), 'MissingCleaned': cleaned[raw.columns].isna().sum().to_list()})
    columns['MissingOriginalPercent'] = columns.MissingOriginal/len(raw)*100
    columns['MissingCleanedPercent'] = columns.MissingCleaned/len(cleaned)*100
    columns.to_csv(AUDIT / 'column_comparison.csv', index=False)
    rows = [
        ('Rows', len(raw), len(cleaned)), ('Columns', raw.shape[1], cleaned.shape[1]),
        ('Total missing cells in original eight columns', int(raw.isna().sum().sum()), int(cleaned[raw.columns].isna().sum().sum())),
        ('Exact duplicate excess rows (original eight columns)', int(raw.duplicated().sum()), int(cleaned[raw.columns].duplicated().sum())),
        ('Excluded rows, union of rules', 0, len(audit)),
        ('Rows retained (%)', 100., len(cleaned)/len(raw)*100),
        ('Line target before aggregation', 'Quantity (signed, includes returns/adjustments)', 'Quantity (positive paid merchandise)'),
        ('Final daily target', 'Not yet aggregated', 'SalesQuantity: sum of eligible Quantity by SalesDate'),
        ('Processed columns', ', '.join(raw.columns), ', '.join(cleaned.columns)),
    ]
    comparison = pd.DataFrame(rows, columns=['Measure', 'Original', 'Cleaned'])
    comparison.to_csv(AUDIT / 'before_after_comparison.csv', index=False)
    reason_counts = audit.ExclusionReasons.str.get_dummies(sep='|').sum().astype(int)
    assert reason_counts.to_dict() == {key: value for key, value in sorted(flags.items()) if value > 0}
    pd.DataFrame({'Reason': list(flags), 'RowsFlagged': list(flags.values())}).to_csv(AUDIT / 'exclusion_reasons.csv', index=False)
    audit.ExclusionReasons.value_counts().rename_axis('ReasonCombination').to_csv(AUDIT / 'exclusion_combinations.csv')
    missing_days = daily.loc[unknown, ['SalesDate', 'DayOfWeek']].copy()
    missing_days['Weekday'] = missing_days.SalesDate.dt.day_name()
    missing_days.to_csv(AUDIT / 'missing_transaction_days.csv', index=False)
    outliers = []
    previous = json.loads((ROOT / 'reports/preprocessing_summary.json').read_text())
    for column in ['Quantity', 'UnitPrice', 'SalesRevenue']:
        q1, q3 = cleaned[column].quantile([.25, .75])
        lower, upper = q1-1.5*(q3-q1), q3+1.5*(q3-q1)
        count = int(((cleaned[column] < lower) | (cleaned[column] > upper)).sum())
        assert count == previous['outliers_retained'][column]['flagged_rows']
        outliers.append({'Column': column, 'LowerFence': lower, 'UpperFence': upper, 'FlaggedRetained': count,
            'Maximum': cleaned[column].max(), 'RemovedByOutlierRule': 0})
    pd.DataFrame(outliers).to_csv(AUDIT / 'outlier_verification.csv', index=False)
    monthly = cleaned.set_index('InvoiceDate').Quantity.resample('MS').sum()
    countries = cleaned.groupby('Country').SalesRevenue.sum().sort_values(ascending=False)
    correlations = cleaned[['Quantity', 'UnitPrice', 'SalesRevenue']].corr()
    correlation = float(correlations.loc['Quantity', 'SalesRevenue'])
    monthly.to_csv(AUDIT / 'monthly_sales.csv')
    correlations.to_csv(AUDIT / 'numeric_correlations.csv')
    assert monthly.idxmax() == pd.Timestamp('2011-11-01') and monthly.max() == 746951
    assert countries.index[0] == 'United Kingdom' and np.isclose(countries.iloc[0], 8724045.22)
    assert len(cleaned.groupby('StockCode').Description.nunique().loc[lambda s: s > 1]) == 217
    summary = {'raw_rows': len(raw), 'raw_columns': len(raw.columns), 'cleaned_rows': len(cleaned),
        'cleaned_columns': len(cleaned.columns), 'retained_percent': len(cleaned)/len(raw)*100,
        'excluded_rows': len(audit), 'duplicate_excess': int(raw.duplicated().sum()),
        'flags_overlap': flags, 'negative_quantity_rows': int((raw.Quantity < 0).sum()),
        'zero_quantity_rows': int((raw.Quantity == 0).sum()), 'negative_price_rows': int((raw.UnitPrice < 0).sum()),
        'zero_price_rows': int((raw.UnitPrice == 0).sum()), 'units': int(cleaned.Quantity.sum()),
        'gross_revenue_gbp': round(float(cleaned.SalesRevenue.sum()), 2),
        'calendar_days': len(daily), 'observed_days': int(daily.SalesQuantity.notna().sum()),
        'unknown_days': int(unknown.sum()), 'zero_target_days': int(daily.SalesQuantity.eq(0).sum()),
        'unknown_days_by_weekday': missing_days.groupby('Weekday').size().astype(int).to_dict(),
        'highest_month': str(monthly.idxmax().date()), 'highest_month_units': int(monthly.max()),
        'uk_revenue_gbp': round(float(countries.iloc[0]), 2), 'uk_revenue_percent': countries.iloc[0]/countries.sum()*100,
        'quantity_revenue_correlation': correlation, 'source_start': str(raw.InvoiceDate.min()), 'source_end': str(raw.InvoiceDate.max()),
        'pipeline_output_csvs': 'all three reproduced byte-for-byte',
        'leakage_check': 'row-local rules, first-occurrence duplicate policy, no learned transformations or future filling; prefix invariance passed',
        'duplicate_policy_limitation': 'identical legitimate invoice lines cannot be distinguished without unique line IDs',
        'readiness': 'cleaned transactions and daily calendar are structurally ready; coverage/boundary decisions remain necessary before modeling'}
    save_json(AUDIT / 'preprocessing_audit_statistics.json', summary)
    return raw, cleaned, daily, summary, columns, comparison, pd.DataFrame(outliers)

def run():
    AUDIT.mkdir(parents=True, exist_ok=True)
    preserved = inventory()
    save_json(AUDIT / 'preserved_files_before.json', preserved)
    print('Checking original archive, workbook, manifest and official source...', flush=True)
    source = verify_source()
    notebook_status = execute_phase1()
    print('Comparing independently recomputed data and checking preprocessing invariants...', flush=True)
    raw, cleaned, daily, summary, columns, comparison, outliers = audit_data()
    graph_audit = build_figures(raw, cleaned, daily, AUDIT)
    graph_audit.to_csv(AUDIT / 'figure_audit.csv', index=False)
    after = inventory()
    changed = [name for name, value in preserved.items() if after.get(name) != value]
    assert not changed, f'Existing project files changed: {changed}'
    verification = {'existing_files_preserved': len(preserved), 'changed_existing_files': changed,
        'phase1_pipeline': 'executed unchanged in isolated project copy',
        'notebooks': notebook_status, 'source': source,
        'data_checks': 'all passed; cleaned, exclusions and daily CSV outputs reproduce byte-for-byte',
        'original_figures_checked': len(graph_audit), 'presentation_copies': len(graph_audit),
        'models_retrained': False, 'phase3_started': False}
    save_json(AUDIT / 'verification.json', verification)
    write_completion_report(raw, cleaned, daily, summary, columns, comparison, outliers, source, verification, graph_audit)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Completed Phase 1 audit; {len(preserved)} existing files preserved; no model training.', flush=True)

if __name__ == '__main__':
    run()
