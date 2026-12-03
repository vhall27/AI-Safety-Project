# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# This file trains MLP and Random Forest models across random seeds.
#
# ------------------------------------------------------------------
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
# use log loss to overcome accuracy issue due to overfitting ona small dataset
from sklearn.metrics import accuracy_score, log_loss

from preprocess_data import (X_train, X_val, X_test, X_train_scaled, X_val_scaled, X_test_scaled,
                             y_train, y_val, y_test)

N_SEEDS = 100  

# MLP Models 
mlp_models = []       
mlp_val_loss = []      # adding val & test loss  
mlp_test_loss = []     
mlp_test_acc = []      # / IID accuracy 

for random_seed in range(N_SEEDS):
    model = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                          solver="adam", max_iter=1000, random_state=seed)

    model.fit(X_train_scaled, y_train)
    val_loss = log_loss(y_val, model.predict_proba(X_val_scaled), labels=[0, 1])
    test_loss = log_loss(y_test, model.predict_proba(X_test_scaled), labels=[0, 1])
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))

    mlp_models.append(model)
    mlp_val_loss.append(val_loss)
    mlp_test_loss.append(test_loss)
    mlp_test_acc.append(test_acc)
# Random Forests 
rf_models = []
rf_val_loss = []
rf_test_loss = []
rf_test_acc = []

for seed in range(N_SEEDS):
    model = RandomForestClassifier(n_estimators=100, random_state=seed)
    model.fit(X_train, y_train)
    val_loss = log_loss(y_val, model.predict_proba(X_val), labels=[0, 1])
    test_loss = log_loss(y_test, model.predict_proba(X_test), labels=[0, 1])
    test_acc = accuracy_score(y_test, model.predict(X_test))
    rf_models.append(model)
    rf_val_loss.append(val_loss)
    rf_test_loss.append(test_loss)
    rf_test_acc.append(test_acc)


RESULTS = {
    "mlp": dict(models=mlp_models, val_loss=mlp_val_loss,
                test_loss=mlp_test_loss, test_acc=mlp_test_acc, scaled=True),
    "rf":  dict(models=rf_models, val_loss=rf_val_loss,
                test_loss=rf_test_loss, test_acc=rf_test_acc, scaled=False),
}
# Check that the models differ / have distribution 
if __name__ == "__main__":
    for fam, r in RESULTS.items():
        print(f"[{fam}] val log-loss sd={np.std(r['val_loss']):.4f}  "
              f"test acc range={min(r['test_acc']):.3f} to {max(r['test_acc']):.3f}")