"""Step 0: project ka structure banata hai. Purani files ko overwrite nahi karta."""
from pathlib import Path

FOLDERS = ["data", "models", "notebooks", "src", "app", "tests", "reports"]

FILES = {
    "requirements.txt": "numpy\npandas\nmatplotlib\nscikit-learn\nxgboost\nstreamlit\njoblib\npytest\n",
    ".gitignore": ".venv/\n__pycache__/\n.ipynb_checkpoints/\ndata/*.csv\nmodels/*.joblib\n",
    "README.md": "# Cedent Retention Model\n\nRenewal se pehle pata karna ki kaun si cedent ja sakti hai.\n",
    "src/__init__.py": "",
    "check.py": (
        "import numpy, pandas, matplotlib, sklearn, xgboost, streamlit, joblib, pytest\n"
        "print('Setup ho gaya!')\n"
    ),
}

for folder in FOLDERS:
    Path(folder).mkdir(exist_ok=True)

for name, text in FILES.items():
    path = Path(name)
    if not path.exists():
        path.write_text(text, encoding="utf-8")
        print("Bana:", name)

print("Project structure taiyar hai.")