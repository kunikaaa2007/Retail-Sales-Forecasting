"""Verify Phase 1 dependencies and execute the setup-only notebooks."""
from pathlib import Path
import importlib
import importlib.metadata
import json
import os
import platform
import sys

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    'pandas': 'pandas', 'numpy': 'numpy', 'matplotlib': 'matplotlib',
    'seaborn': 'seaborn', 'scikit-learn': 'sklearn',
    'statsmodels': 'statsmodels.api', 'xgboost': 'xgboost',
    'jupyter': 'jupyter_core', 'joblib': 'joblib',
    'ipykernel': 'ipykernel', 'nbclient': 'nbclient',
}


def main():
    os.environ['IPYTHONDIR'] = str(ROOT / '.ipython')
    os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '.jupyter_runtime')
    versions = {}
    for package, module in PACKAGES.items():
        importlib.import_module(module)
        versions[package] = importlib.metadata.version(package)
    notebooks = []
    for path in sorted((ROOT / 'notebooks').glob('*.ipynb')):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        NotebookClient(notebook, timeout=120, kernel_name='retail-sales-forecasting',
                       resources={'metadata': {'path': str(path.parent)}}).execute()
        nbformat.write(notebook, path)
        notebooks.append(path.name)
    assert len(notebooks) == 7, 'Expected seven notebooks'
    report = {
        'phase': 1, 'status': 'passed', 'python': platform.python_version(),
        'executable': sys.executable, 'package_versions': versions,
        'executed_notebooks': notebooks,
        'scope': 'Setup cells only; dataset and analytical phases are pending.',
    }
    (ROOT / 'results/metrics/setup_verification.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
