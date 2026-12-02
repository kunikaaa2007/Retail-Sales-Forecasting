"""Generate three small notebooks that reuse the tested pipeline modules."""
from pathlib import Path
import nbformat as nbf
ROOT = Path(__file__).resolve().parents[1]
setup = '''from pathlib import Path
import sys
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import display, Markdown, Image
from src.data import load_raw, clean, profile, aggregate_daily
raw = load_raw()
'''
notebooks = {
 '01_data_understanding.ipynb': [
  ('markdown', '# Dataset understanding\nUCI Online Retail; real historical transactions. Daily gross merchandise quantity is the later forecasting target. See README for source and license.'),
  ('code', setup), ('code', 'display(raw.head(5))\ndisplay(raw.tail(5))\nprint(raw.shape)\nraw.info()'),
  ('code', "display(raw.describe(include='all'))\ndisplay(pd.Series(profile(raw)))\ndisplay(raw.isna().sum())\nprint('Exact duplicate rows:', raw.duplicated().sum())"),
  ('code', "cleaned, audit, reasons = clean(raw)\ndisplay(pd.Series(reasons))\ndisplay(audit.head())")],
 '02_data_preprocessing.ipynb': [
  ('markdown', '# Reproducible Phase 1 preprocessing\nRuns the modular pipeline, writes audit/cleaned outputs, and checks invariants. No models are trained.'),
  ('code', setup), ('code', 'from scripts.run_phase1 import run\nraw, cleaned, daily, summary = run()'),
  ('code', 'display(cleaned.head())\ndisplay(daily.head())\ndisplay(pd.Series(summary))'),
  ('code', "display(Markdown((ROOT / 'reports/phase1_report.md').read_text(encoding='utf-8')))")],
 '03_exploratory_data_analysis.ipynb': [
  ('markdown', '# Retail EDA\nFull-history descriptive exploration, not model evaluation. Product categories and stores are unavailable; country is customer residence.'),
  ('code', setup),
  ('code', "cleaned, audit, reasons = clean(raw)\ndaily = aggregate_daily(cleaned, raw)\nfrom src.eda import generate_figures\ngenerate_figures(raw, cleaned, daily, ROOT / 'reports/figures')"),
  ('code', "for figure in sorted((ROOT / 'reports/figures').glob('*.png')):\n    display(Markdown('### ' + figure.stem))\n    display(Image(filename=str(figure)))"),
  ('code', "display(Markdown((ROOT / 'reports/phase1_report.md').read_text(encoding='utf-8')))")],
}
for name, cells in notebooks.items():
    notebook = nbf.v4.new_notebook(cells=[nbf.v4.new_code_cell(text) if kind == 'code' else nbf.v4.new_markdown_cell(text) for kind, text in cells])
    notebook.metadata.kernelspec = {'display_name': 'Python (Retail Sales Forecasting)', 'language': 'python', 'name': 'retail-sales-forecasting'}
    nbf.write(notebook, ROOT / 'notebooks' / name)
print('Generated three Phase 1 notebooks.')
