# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# Identify models with similar IID accuracy and establishes ground-truth labels.
#
# ------------------------------------------------------------------------------

from itertools import combinations
import numpy as np
from train_models import RESULTS
PAIR_PERCENTILE = 10   # threshold of top 10% of differences   


def find_pairs(values):
    diffs = [abs(a - b) for a, b in combinations(values, 2)]
    tol = float(np.percentile(diffs, PAIR_PERCENTILE))
    pairs = [(i, j) for i, j in combinations(range(len(values)), 2)
             if abs(values[i] - values[j]) <= tol]
    return pairs, tol


PAIRS = {}
for fam, r in RESULTS.items():
    #make sure there is an actual distribution. 
    assert np.std(r["val_loss"]) > 0, f"[{fam}] validation log-loss has no spread"
    PAIRS[fam], tol = find_pairs(r["val_loss"])
    print(f"[{fam}] tolerance={tol:.4f}  pairs={len(PAIRS[fam])}")

