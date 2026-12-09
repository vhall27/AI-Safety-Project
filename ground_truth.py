
# Vanesska Hall and Jaspreet Sahota
# CS 120
# Measures every stress test on the test set and saves per-model accuracies
# and per-pair gaps to results/. everything needed for evaluators to compare results
# n

import os

import pandas as pd
from config import RESULTS_DIR
from train_models import RESULTS
from stress_tests import stress_accuracy
from stress_config import STRESS_SEVERITIES

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []
    for family, r in RESULTS.items():
        for test, severities in STRESS_SEVERITIES.items():
            for sev in severities:
                accs = stress_accuracy(r["models"], r["scaled"], test, sev)
                for model_id, acc in enumerate(accs):
                    rows.append(dict(family=family, test=test, severity=sev,
                                     model=model_id, accuracy=acc))

    table = pd.DataFrame(rows)
  
    path = f"{RESULTS_DIR}/stress_accuracies.csv"
    table.to_csv(path, index=False)
    print(f"Saved {len(table)} rows to {path}")