import pandas as pd

from evaluators import run_evaluators
from config import LABEL_QUANTILES, PLANTED, RESULTS_DIR

# take each arrangement's stress tests and output into a csv file. 
if __name__ == "__main__":
    if not PLANTED:
        print("Null condition")
    else:
    
     stress = pd.read_csv(f"{RESULTS_DIR}/stress_accuracies.csv")

     metrics = pd.concat([run_evaluators(stress, quantile=q) for q in LABEL_QUANTILES],
                        ignore_index=True)
     print("metrics shape:", metrics.shape)
     print("metrics columns:", metrics.columns.tolist())
     metrics.to_csv(f"{RESULTS_DIR}/sensitivity_metrics.csv", index=False)

     summary = (metrics.groupby(["family", "quantile", "arr"])
                    .agg(mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"),
                         auc_mean=("auc", "mean"), pos_rate=("pos_rate", "mean"),
                         splits=("split", "nunique"))
                    .round(3).reset_index())
     summary.to_csv(f"{RESULTS_DIR}/sensitivity_summary.csv", index=False)
     print(summary.to_string(index=False))

     # Which arrangement scores highest on AUC at each cut-off?
     best = summary.loc[summary.groupby(["family", "quantile"])["auc_mean"].idxmax()]