# Vanesska Hall and Jaspreet Sahota
# CS 120
import os
SEED = 42
N_SEEDS = 100                 # models per family

# Planted condition. "null" has no shortcut. The others add a shortcut
# that matches the label on this share of patients.
PLANT_LEVEL = os.environ.get("PLANT_LEVEL", "shortcut_085")
PLANT_ACC = {"null": None, "shortcut_075": 0.75,
             "shortcut_085": 0.85, "shortcut_095": 0.95}
SHORTCUT_ACC = PLANT_ACC[PLANT_LEVEL]
PLANTED = SHORTCUT_ACC is not None
SHORTCUT_COL = "shortcut"

# Each condition writes to its own folder, so runs never overwrite each other.
RESULTS_DIR = f"results_{PLANT_LEVEL}"
LABEL_QUANTILES = [0.25, 0.5, 0.75]