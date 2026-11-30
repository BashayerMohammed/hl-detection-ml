"""Rule-based baseline: an instance is classified as HL if min(fan-in, fan-out) of its
most hub-like node >= k. k is chosen from 1..14 by maximizing MCC on the training data only
(on the 108 training instances for the fixed split, and inside every training fold for LOPO).

Usage: python baselines/rule_baseline.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix

DATA = Path(__file__).resolve().parent.parent / "data"
FEATURE = "dep_hub_min_in_out"
K_VALUES = range(1, 15)


def best_k(x, y):
    return max(K_VALUES, key=lambda k: matthews_corrcoef(y, (x >= k).astype(int)))


def report(title, y, p):
    print(f"--- {title} ---")
    print("Precision:", round(precision_score(y, p, zero_division=0), 3))
    print("Recall:   ", round(recall_score(y, p), 3))
    print("F1-score: ", round(f1_score(y, p), 3))
    print("MCC:      ", round(matthews_corrcoef(y, p), 3))
    print("Confusion matrix (rows = actual Non-HL/HL, columns = predicted):")
    print(confusion_matrix(y, p, labels=[0, 1]))


train = pd.read_csv(DATA / "hl_train_dep.csv")
test = pd.read_csv(DATA / "hl_test_dep.csv")

# Fixed train/test split
k = best_k(train[FEATURE].to_numpy(), train["label_hl"].to_numpy())
print("Fixed split: selected k =", k)
report("Fixed test set (27 cases)", test["label_hl"].to_numpy(), (test[FEATURE].to_numpy() >= k).astype(int))

# Leave-One-Project-Out: k re-selected in every training fold
data = pd.concat([train, test])
x, y, g = data[FEATURE].to_numpy(), data["label_hl"].to_numpy(), data["project_group_id"].to_numpy()
pred, ks = np.zeros_like(y), []
for tr, te in LeaveOneGroupOut().split(x, y, g):
    k = best_k(x[tr], y[tr])
    ks.append(k)
    pred[te] = (x[te] >= k).astype(int)
print("\nLOPO: selected k values =", sorted(set(ks)))
report("Leave-One-Project-Out (135 cases)", y, pred)
