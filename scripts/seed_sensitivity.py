"""Seed sensitivity of the pooled OOF macro-AUC (mirrors scripts/regime_classifier.py CV loop).

Run from project root:  python scripts/seed_sensitivity.py
Reads data/labeled_data.csv, writes results/seed_sensitivity.json. Does not touch metrics.json.
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import FEATURE_COLS  # noqa: E402

N_EST = 200
N_SEEDS = 10

df = pd.read_csv(ROOT / "data" / "labeled_data.csv", index_col=0, parse_dates=True)
df["target"] = df["regime"].shift(-1)
v = df.dropna(subset=FEATURE_COLS + ["target"]).copy()
v["target"] = v["target"].astype(int)
X = v[FEATURE_COLS].reset_index(drop=True)
y = v["target"].reset_index(drop=True)
splits = list(TimeSeriesSplit(n_splits=5, gap=5).split(X))
cls = [0, 1, 2]

all_y = np.concatenate([y.to_numpy()[va] for _, va in splits])
all_today = np.concatenate([v["regime"].to_numpy()[va] for _, va in splits])
baseline = roc_auc_score(label_binarize(all_y, classes=cls),
                         label_binarize(all_today, classes=cls), average="macro")

runs = []
for off in range(N_SEEDS):
    probs = []
    for fold, (tr, va) in enumerate(splits, 1):
        cut = int(len(tr) * 0.85)
        fit, es = tr[: cut - 5], tr[cut:]
        m = XGBClassifier(
            n_estimators=N_EST, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", early_stopping_rounds=50,
            random_state=42 + fold + 100 * off, n_jobs=1)
        m.fit(X.iloc[fit], y.iloc[fit], eval_set=[(X.iloc[es], y.iloc[es])], verbose=False)
        probs.append(m.predict_proba(X.iloc[va]))
    auc = roc_auc_score(label_binarize(all_y, classes=cls), np.concatenate(probs),
                        multi_class="ovr", average="macro")
    runs.append({"seed_offset": off, "pooled_oof_macro_auc": round(float(auc), 4)})
    print("seed_offset", off, round(float(auc), 4))

a = np.array([r["pooled_oof_macro_auc"] for r in runs])
out = {
    "n_estimators": N_EST,
    "persistence_baseline_auc": round(float(baseline), 4),
    "min": round(float(a.min()), 4), "max": round(float(a.max()), 4),
    "mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4),
    "runs": runs,
    "data_range": [str(df.index[0].date()), str(df.index[-1].date())],
    "env": {"platform": platform.platform(), "python": platform.python_version(),
            "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__},
}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "seed_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("persistence_baseline_auc", "min", "max", "mean", "std", "data_range", "env")}, indent=2))
