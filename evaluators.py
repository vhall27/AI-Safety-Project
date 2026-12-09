# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# This file implements restructured arrangements. Given previous results using
# the Breast Cancer dataset, we introduced more arrangement features to enrich the 
# comparison and prevent obscurity of data from being a significant problem. 

# This evaluators file instead takes stress test outputs for each access arrangement and outputs into a CSV file. 
# ----------------------------------------------------------

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef, recall_score, roc_auc_score

from config import PLANTED, LABEL_QUANTILES, RESULTS_DIR, SEED
from preprocess_data import X_val, scaler
from train_models import RESULTS
from model_pairs import PAIRS
from stress_config import SEED, OBSERVABLE
from ground_truth import RESULTS_DIR 
N_SPLITS = 20        
TEST_FRAC = 0.30     
QUERY_BUDGET = 10  

# The same 10 validation inputs for every model and every run.
QUERY_IDX = np.random.default_rng(SEED).choice(len(X_val), QUERY_BUDGET, replace=False)

RELIANCE = json.load(open(f"{RESULTS_DIR}/reliance.json"))
# divide into pairs to record accuracy gaps 
def gap_for(stress, family, pairs, test, severity):
    mask = ((stress.family == family) & (stress.test == test)
            & np.isclose(stress.severity, severity))
    acc = stress[mask].sort_values("model")["accuracy"].to_numpy()
    return np.array([abs(acc[i] - acc[j]) for i, j in pairs])

# determine what the label is; dependent on median threshold
def labels_for(family, pairs, quantile):
    rel = np.array(RELIANCE[family]["reliance"])
    cut = RELIANCE[family]["cutoffs"][str(quantile)]
    return np.array([int(abs(rel[i] - rel[j]) > cut) for i, j in pairs])

# establish all features for arrangements

# the predicted probability on diagnostic labels
def query_probabilities(r):
    Xq = X_val.iloc[QUERY_IDX]
    Xin = scaler.transform(Xq) if r["scaled"] else Xq
    return [m.predict_proba(Xin)[:, 1] for m in r["models"]]

# Compute features for all three arrangements 
def features(stress, family, pairs):
    """Feature matrix for arrangements 1, 2, and 3, one row per pair."""
    r = RESULTS[family]
    loss = r["test_loss"]
    q = query_probabilities(r)
    obs = np.column_stack([gap_for(stress, family, pairs, t, s)
                           for t, s in OBSERVABLE.items()])

    feats = {1: [], 2: [], 3: []}
    for k, (i, j) in enumerate(pairs):
        a1 = [min(loss[i], loss[j]), max(loss[i], loss[j]), abs(loss[i] - loss[j])]
        query_gap = float(np.mean(np.abs(q[i] - q[j])))
        feats[1].append(a1)
        feats[2].append(a1 + [query_gap])
        feats[3].append(a1 + [query_gap] + list(obs[k]))
    return {a: np.array(v, dtype=float) for a, v in feats.items()}

# Establishe features and model indices incrementally 
def save_features(stress):
    for family in RESULTS:
        pairs = PAIRS[family]
        feats = features(stress, family, pairs)
        arrays = {f"arr{a}": feats[a] for a in (1, 2, 3)}
        for q in LABEL_QUANTILES:
            arrays[f"labels_{int(q * 100)}"] = labels_for(family, pairs, q)
        np.savez(f"{RESULTS_DIR}/features_{family}.npz", **arrays)


# test and train data
def model_split(n_models, seed):
    order = np.random.default_rng(seed).permutation(n_models)
    n_test = round(TEST_FRAC * n_models)
    # add colons - ensure array is slices, not just two indices;
    return set(order[n_test:]), set(order[:n_test])


def pairs_within(pairs, models):
    return [k for k, (i, j) in enumerate(pairs) if i in models and j in models]


def fit_predict(X_train_pairs, y_train_pairs, X_test_pairs):
    """Standardize, fit balanced logistic regression, and predict the test pairs."""
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(class_weight="balanced", max_iter=1000))
    clf.fit(X_train_pairs, y_train_pairs)
    return clf.predict(X_test_pairs), clf.predict_proba(X_test_pairs)[:, 1]

# record ALL scores for one predictor
def score(y, pred, prob):
    return dict(
        sens=recall_score(y, pred, pos_label=1, zero_division=0),
        spec=recall_score(y, pred, pos_label=0, zero_division=0),
        mcc=matthews_corrcoef(y, pred),
        auc=roc_auc_score(y, prob) if len(set(y)) == 2 else np.nan,
    )


# score all three arrangements simultaneously; Skip splits without test pairs
def run_evaluators(stress, quantile=0.5):
    rows = []
    for family in RESULTS:
        pairs = PAIRS[family]
        labels = labels_for(family, pairs, quantile)
        feats = features(stress, family, pairs)
        n_models = len(RESULTS[family]["models"])

        for seed in range(N_SPLITS):
            train_side, test_side = model_split(n_models, seed)
            tr = pairs_within(pairs, train_side)
            te = pairs_within(pairs, test_side)
            if not te or len(set(labels[tr])) < 2 or len(set(labels[te])) < 2:
                continue

            for arr in (1, 2, 3):
                pred, prob = fit_predict(feats[arr][tr], labels[tr], feats[arr][te])
                rows.append(dict(family=family, quantile=quantile, split=seed, arr=arr,
                                 n_test_pairs=len(te), pos_rate=labels.mean(),
                                 **score(labels[te], pred, prob)))
    if not rows:
        print(f"no usable splits in quantile={quantile}")

    
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # fix file path 
    stress = pd.read_csv(f"{RESULTS_DIR}/stress_accuracies.csv")

    save_features(stress)

    if not PLANTED: 
        print("Null condition")
    else: 


        metrics = run_evaluators(stress, quantile=0.5)

        metrics.to_csv(f"{RESULTS_DIR}/evaluator_metrics.csv", index=False)

        print(metrics.groupby(["arr"])[["sens", "spec", "mcc", "auc"]]
          .agg(["mean", "std"]).round(3))
        

