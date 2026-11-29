"""Block 7: remove the old pipeline, write new config files, fix the stale notebook sentence.

Run from the project root, on a git branch:  python cleanup_old.py
Reports PATCHED / ALREADY / MISSING / NOT-UNIQUE per text pair, WROTE / ALREADY per config file,
REMOVED / ABSENT per deleted path. Writes and deletes nothing if any pair is MISSING or NOT-UNIQUE.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()

REQUIRED_NEW = ["forecast.py", "regimes_causal.py", "overlay.py", "data_checks.py",
                "app/main.py", "scripts/refresh.py", "scripts/render_readme.py",
                "scripts/run_forecast_eval.py", "scripts/run_overlay_backtest.py"]

PAIRS = [
    ("research/01_arima_null_result.ipynb",
     "Rather than predicting direction, the platform models the **volatility regime** (Low, Mid, High) with GARCH(1,1) and a Hidden Markov Model. "
     "Its XGBoost next-day layer scores below a 'tomorrow = today' baseline (see the main README), so it is a diagnostic.",
     "Rather than predicting direction, the platform forecasts **volatility**: HAR-RV, GARCH(1,1) and a causal two-state HMM regime probability "
     "are compared walk-forward against naive baselines (see the main README for the saved results)."),
]

DELETE_FILES = [
    "backtest.py", "garch_model.py", "hmm_model.py", "features.py", "run.py", "mlflow.db",
    "app/dashboard.py",
    "scripts/regime_classifier.py", "scripts/mlflow_sweep.py", "scripts/mlflow_tracking.py", "scripts/__init__.py",
    "tests/test_backtest.py", "tests/test_features.py", "tests/test_garch.py", "tests/test_hmm.py", "tests/test_models.py",
    "results/metrics.json", "results/results.json",
    "data/labeled_data.csv", "data/backtest_summary.csv",
]
DELETE_DIRS = ["mlruns", "models", "outputs"]

CONFIGS = {
    "requirements.txt": """# Data
yfinance==1.2.0
pandas==3.0.5
numpy==2.5.3
scipy==1.18.1

# Models
arch==8.0.0
hmmlearn==0.3.3
scikit-learn==1.9.1

# API
fastapi==0.141.1
uvicorn[standard]==0.32.1
pydantic==2.13.4

# Tests
pytest==9.1.1
httpx==0.29.0
""",
    "requirements-api.txt": """fastapi==0.141.1
uvicorn[standard]==0.32.1
pydantic==2.13.4
""",
    "Dockerfile": """FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# The API only serves the saved results of scripts/refresh.py; it trains and downloads nothing.
COPY app ./app
COPY results ./results

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
""",
    "docker-compose.yml": """services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - PYTHONUNBUFFERED=1
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 10s
      retries: 3
""",
    "render.yaml": """services:
  - type: web
    name: volatility-intelligence-platform
    runtime: docker
    dockerfilePath: Dockerfile
    plan: free
    healthCheckPath: /health
    envVars:
      - key: PORT
        value: 8000
""",
    ".dockerignore": """.git
.github
__pycache__/
*.pyc
.pytest_cache/
venv/
.venv/
frontend/
research/
tests/
data/
node_modules/
.env
""",
    ".github/workflows/ci.yml": """name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12.10"
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest -q
""",
    ".github/workflows/refresh.yml": """name: Refresh

# Weekdays 11:30 UTC (17:00 IST), after the NSE close. Yahoo can refuse cloud IPs: if the run fails,
# nothing is committed and the previous results stay live.
on:
  schedule:
    - cron: "30 11 * * 1-5"
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: refresh
  cancel-in-progress: false

jobs:
  refresh:
    runs-on: ubuntu-24.04
    env:
      RENDER_DEPLOY_HOOK: ${{ secrets.RENDER_DEPLOY_HOOK }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12.10"
          cache: pip
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Refresh data and results
        run: python scripts/refresh.py
      - name: Render README results
        run: python scripts/render_readme.py
      - name: Tests
        run: pytest -q
      - name: Commit and deploy
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add data/nifty_ohlcv.csv results README.md
          if git diff --cached --quiet; then
            echo "no changes"
          else
            git commit -m "chore: refresh results"
            git push
            if [ -n "$RENDER_DEPLOY_HOOK" ]; then curl -fsS -X POST "$RENDER_DEPLOY_HOOK"; fi
          fi
""",
}


def read(p):
    with open(p, "r", encoding="utf-8", newline="") as f:
        return f.read()


def main():
    missing = [f for f in REQUIRED_NEW if not (ROOT / f).exists()]
    if missing:
        print("Run from the project root with the new files in place. Missing:", ", ".join(missing))
        sys.exit(1)

    texts = {}
    status = []
    for i, (name, old, new) in enumerate(PAIRS, 1):
        p = ROOT / name
        if not p.exists():
            status.append((i, name, "MISSING"))
            continue
        text = texts.get(name) or read(p)
        eol = "\r\n" if "\r\n" in text else "\n"
        o, n = old.replace("\n", eol), new.replace("\n", eol)
        if n in text:
            status.append((i, name, "ALREADY"))
        else:
            c = text.count(o)
            if c == 0:
                status.append((i, name, "MISSING"))
            elif c > 1:
                status.append((i, name, "NOT-UNIQUE"))
            else:
                texts[name] = text.replace(o, n, 1)
                status.append((i, name, "PATCHED"))
    for i, name, s in status:
        print("pair %d  %-42s %s" % (i, name, s))
    if any(s in ("MISSING", "NOT-UNIQUE") for _, _, s in status):
        print("NOTHING WRITTEN OR DELETED")
        sys.exit(1)

    for name, text in texts.items():
        with open(ROOT / name, "w", encoding="utf-8", newline="") as f:
            f.write(text)

    for name, content in CONFIGS.items():
        p = ROOT / name
        if p.exists() and read(p).replace("\r\n", "\n") == content:
            print("config %-34s ALREADY" % name)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        print("config %-34s WROTE" % name)

    for name in DELETE_FILES:
        p = ROOT / name
        if p.is_file():
            p.unlink()
            print("delete %-34s REMOVED" % name)
        else:
            print("delete %-34s ABSENT" % name)
    for name in DELETE_DIRS:
        p = ROOT / name
        if p.is_dir():
            shutil.rmtree(p)
            print("delete %-34s REMOVED" % (name + "/"))
        else:
            print("delete %-34s ABSENT" % (name + "/"))


main()
