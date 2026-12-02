"""Download original data, profile it, and apply explicit business rules."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
RAW = ROOT / 'data/raw/Online Retail.xlsx'

def download():
    """Keep both the original archive and its workbook; never overwrite raw data."""
    RAW.parent.mkdir(parents=True, exist_ok=True)
    archive = RAW.parent / 'online_retail.zip'
    if not RAW.exists():
        if not archive.exists():
            with urllib.request.urlopen(URL, timeout=120) as response:
                content = response.read()
            temporary = archive.with_suffix('.part')
            temporary.write_bytes(content)
            temporary.replace(archive)
        with zipfile.ZipFile(archive) as source:
            # Extract only the known workbook, without trusting archive paths.
            RAW.write_bytes(source.read('Online Retail.xlsx'))
    manifest = {
        'source': 'https://archive.ics.uci.edu/dataset/352/online+retail',
        'download_url': URL, 'citation': 'Chen, D. (2015). Online Retail. DOI:10.24432/C5BW33',
        'license': 'CC BY 4.0', 'workbook_sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
        'workbook_bytes': RAW.stat().st_size,
    }
    (ROOT / 'data/raw/source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return RAW

def load_raw():
    return pd.read_excel(download(), engine='openpyxl')

def profile(df):
    return {'rows': len(df), 'columns': len(df.columns),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing': df.isna().sum().astype(int).to_dict(),
            'exact_duplicate_rows': int(df.duplicated().sum())}

def clean(raw):
    """Prepare positive merchandise sales, retaining returns in an audit export.

    Missing customer IDs/descriptions remain missing. No future-dependent filling,
    encoding, clipping, or learned transformations are performed.
    """
    df = raw.copy()
    df.insert(0, 'SourceRow', np.arange(len(df)) + 2)  # Excel header is row 1.
    duplicate = raw.duplicated()
    for column in ['InvoiceNo', 'StockCode', 'Description', 'Country']:
        df[column] = df[column].astype('string').str.strip().replace('', pd.NA)
    df['CustomerID'] = pd.to_numeric(df['CustomerID'], errors='raise').astype('Int64').astype('string')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    for column in ['Quantity', 'UnitPrice']:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    flags = pd.DataFrame(index=df.index)
    flags['exact_duplicate'] = duplicate
    flags['invalid_date_or_key'] = df[['InvoiceDate', 'InvoiceNo', 'StockCode']].isna().any(axis=1)
    flags['cancellation'] = df.InvoiceNo.str.upper().str.startswith('C').fillna(False)
    flags['invalid_quantity'] = (~np.isfinite(df.Quantity)) | (df.Quantity <= 0) | (df.Quantity % 1 != 0)
    flags['invalid_price'] = (~np.isfinite(df.UnitPrice)) | (df.UnitPrice <= 0)
    # UCI StockCode identifies merchandise with five digits, optionally letters.
    # Service/adjustment codes such as POST, DOT, M and BANK CHARGES are excluded.
    flags['non_merchandise_code'] = ~df.StockCode.str.fullmatch(r'\d{5}[A-Za-z]*').fillna(False)
    excluded = flags.any(axis=1)
    audit = df.loc[excluded].copy()
    audit['ExclusionReasons'] = flags.loc[excluded].apply(lambda row: '|'.join(row.index[row]), axis=1)
    cleaned = df.loc[~excluded].copy()
    cleaned['SalesRevenue'] = cleaned.Quantity * cleaned.UnitPrice
    cleaned['SalesDate'] = cleaned.InvoiceDate.dt.normalize()
    cleaned = cleaned.sort_values(['InvoiceDate', 'SourceRow']).reset_index(drop=True)
    counts = flags.sum().astype(int).to_dict()
    return cleaned, audit, counts

def aggregate_daily(cleaned, raw):
    """Leave no-record days unknown; absent transactions do not prove zero demand."""
    daily = cleaned.groupby('SalesDate').agg(SalesQuantity=('Quantity', 'sum'),
        SalesRevenue=('SalesRevenue', 'sum'), TransactionLines=('Quantity', 'size'))
    dates = pd.date_range(raw.InvoiceDate.min().normalize(), raw.InvoiceDate.max().normalize(), freq='D')
    daily = daily.reindex(dates).rename_axis('SalesDate')
    observed = set(pd.to_datetime(raw.InvoiceDate).dt.normalize())
    daily['HasRawTransactions'] = daily.index.isin(observed)
    daily['HasEligibleSales'] = daily.TransactionLines.notna()
    daily['BoundaryDay'] = daily.index.isin([dates[0], dates[-1]])
    daily['Year'] = daily.index.year
    daily['Month'] = daily.index.month
    daily['DayOfWeek'] = daily.index.dayofweek
    return daily.reset_index()
