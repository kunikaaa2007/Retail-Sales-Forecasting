"""Descriptive figures only: full-period EDA is not model validation."""
import os
from pathlib import Path
import pandas as pd
# Keep plotting runtime files inside this project as well as the figure outputs.
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def generate_figures(raw, clean, daily, output):
    output.mkdir(parents=True, exist_ok=True)
    tables = output.parent / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    products = clean.groupby('StockCode').Quantity.sum().sort_values(ascending=False)
    weekdays = daily.groupby('DayOfWeek').SalesQuantity.agg(['count', 'mean', 'median'])
    products.head(15).to_csv(tables / 'top_products.csv')
    weekdays.to_csv(tables / 'weekday_summary.csv')
    detail = ('Additional descriptive tables (full history; no predictive claims).\n\n'
        f'Top product by eligible units: {products.index[0]} ({products.iloc[0]}).\n\n'
        'Observed daily quantity by weekday (Monday=0):\n' + weekdays.to_string() +
        '\n\nPearson correlations:\n' + clean[['Quantity', 'UnitPrice', 'SalesRevenue']].corr().to_string() +
        '\n\nMissing descriptions fell to zero through business-rule exclusions, not imputation. '
        'Missing customer IDs are deliberately retained.\n')
    (output.parent / 'eda_details.txt').write_text(detail, encoding='utf-8')
    sns.set_theme(style='whitegrid')
    def save(name, title, ylabel=None):
        plt.title(title)
        if ylabel:
            plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(output / f'{name}.png', dpi=140)
        plt.close()
    plt.figure(figsize=(9, 5))
    sns.histplot(np.log1p(clean.SalesRevenue), bins=60)
    plt.xlabel('log(1 + line revenue in GBP)')
    save('01_sales_distribution', 'Positive merchandise sales: line revenue distribution')
    plt.figure(figsize=(12, 4))
    plt.plot(daily.SalesDate, daily.SalesQuantity)
    save('02_daily_sales', 'Daily merchandise quantities (unknown days shown as gaps)', 'Units')
    monthly = clean.set_index('InvoiceDate').Quantity.resample('MS').sum()
    plt.figure(figsize=(12, 4))
    monthly.plot.bar()
    save('03_monthly_sales', 'Monthly units: December 2011 is partial', 'Units')
    plt.figure(figsize=(10, 6))
    clean.groupby('StockCode').Quantity.sum().nlargest(15).sort_values().plot.barh()
    save('04_product_sales', 'Top 15 products by units (no category field)', 'StockCode')
    plt.figure(figsize=(10, 5))
    clean.groupby('Country').SalesRevenue.sum().nlargest(10).sort_values().plot.barh()
    save('05_country_sales', 'Revenue by customer country (not store location)', 'Country')
    plt.figure(figsize=(9, 4))
    days = daily.dropna(subset=['SalesQuantity'])
    sns.boxplot(data=days, x='DayOfWeek', y='SalesQuantity')
    plt.xlabel('Weekday: Monday=0; only days with eligible sales')
    save('06_weekday_patterns', 'Observed weekly patterns; not proof of recurring seasonality', 'Units')
    plt.figure(figsize=(7, 5))
    sns.heatmap(clean[['Quantity', 'UnitPrice', 'SalesRevenue']].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
    save('07_correlations', 'Descriptive numeric correlations (revenue = quantity × price)')
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, column in zip(axes, ['Quantity', 'UnitPrice', 'SalesRevenue']):
        sns.boxplot(y=clean[column], ax=ax)
        ax.set_yscale('log')
        ax.set_title(column)
    save('08_outliers', 'Positive sales outliers: log axes; all retained')
    plt.figure(figsize=(10, 5))
    comparison = pd.DataFrame({'Raw': raw.isna().mean()*100,
        'Clean': clean[raw.columns].isna().mean()*100})
    comparison.plot.bar(ax=plt.gca())
    save('09_missing_values', 'Missing values before and after preprocessing', 'Percent')
