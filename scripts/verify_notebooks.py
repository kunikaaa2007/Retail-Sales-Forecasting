"""Execute only Phase 1 notebooks with the current Python interpreter."""
import os
import sys
import json
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT = Path(__file__).resolve().parents[1]
os.environ['IPYTHONDIR'] = str(ROOT / '.ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '.jupyter_runtime')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.matplotlib')

def run():
    results = {}
    for name in ['01_data_understanding.ipynb', '02_data_preprocessing.ipynb', '03_exploratory_data_analysis.ipynb']:
        path = ROOT / 'notebooks' / name
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=600, kernel_name='retail-sales-forecasting', resources={'metadata': {'path': str(ROOT)}})
        client.execute()
        nbformat.write(notebook, path)
        assert all(output.output_type != 'error' for cell in notebook.cells if cell.cell_type == 'code' for output in cell.get('outputs', []))
        results[name] = 'executed successfully; no error outputs'
        print(name, results[name], flush=True)
    results['python'] = sys.version
    results['pipeline'] = json.loads((ROOT / 'reports/preprocessing_summary.json').read_text())['checks']
    (ROOT / 'reports/verification.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

if __name__ == '__main__':
    run()
