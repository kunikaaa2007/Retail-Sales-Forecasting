"""Execute only Phase 2 notebooks; preserve the three Phase 1 notebook files."""
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['IPYTHONDIR'] = str(ROOT / '.ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '.jupyter_runtime')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.matplotlib')
from nbclient import NotebookClient
import nbformat
from scripts.run_phase2 import preserve_phase1

def run():
    preserve_phase1()
    results = {}
    for name in ['04_feature_engineering.ipynb', '05_model_training.ipynb', '06_model_evaluation.ipynb', '07_sales_forecasting.ipynb']:
        path = ROOT / 'notebooks' / name
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        NotebookClient(notebook, timeout=900, kernel_name='retail-sales-forecasting', resources={'metadata': {'path': str(ROOT)}}).execute()
        assert all(output.output_type != 'error' for cell in notebook.cells if cell.cell_type == 'code' for output in cell.get('outputs', []))
        nbformat.write(notebook, path)
        results[name] = 'executed successfully; no error outputs'
        print(name, results[name], flush=True)
    preserve_phase1()
    (ROOT / 'reports/phase2_notebook_verification.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('All four Phase 2 notebooks passed; Phase 1 hashes unchanged.', flush=True)

if __name__ == '__main__':
    run()
