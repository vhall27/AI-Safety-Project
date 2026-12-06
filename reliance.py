# Vanesska and Jaspreet 
# CS 120
# Create metric measuring difference in accuracy between original results and shortcut-added results
# call this metric reliance to determine reliance of model on actual shortcut feature

import json, os
from itertools import combinations
import numpy as np
from preprocess_data import X_val, y_val, scaler
from train_models import RESULTS
from config import SEED, PLANTED, SHORTCUT_COL, RESULTS_DIR, LABEL_QUANTILES

def reliance(models, scaled, rng):
    if not PLANTED:
        return np.zeros(len(models))
    X_broken = X_val.copy()
    X_broken[SHORTCUT_COL] = rng.permutation(X_val[SHORTCUT_COL].to_numpy())
    tf = scaler.transform if scaled else (lambda Z: Z)
    y = y_val.to_numpy()
    return np.array([np.mean(m.predict(tf(X_val)) == y)
                     - np.mean(m.predict(tf(X_broken)) == y)
                     for m in models])


if __name__ == "__main__":

    os.makedirs(RESULTS_DIR, exist_ok=True)

    reliance_results = {}

    for family, r in RESULTS.items():

        rng = np.random.default_rng(SEED)

        rel = reliance(r["models"], r["scaled"], rng)

        diffs = [
            abs(a - b)
            for a, b in combinations(rel, 2)
        ]

        cutoffs = {
            str(q): float(np.quantile(diffs, q))
            for q in LABEL_QUANTILES
        }

        reliance_results[family] = {
            "reliance": rel.tolist(),
            "sd": float(np.std(rel)),
            "cutoffs": cutoffs
        }

    path = f"{RESULTS_DIR}/reliance.json"

    with open(path, "w") as f:
        json.dump(reliance_results, f, indent=4)