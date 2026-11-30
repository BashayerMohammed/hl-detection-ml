"""Computes Precision, Recall, F1-score, and MCC for the LLM-based approach of Tessa et al. (2026)
from the per-instance results in their replication package (results.xlsx, column P2 = Prompt 2).

Usage: python baselines/gemini_reference.py <path to results.xlsx>
The replication package is available from the authors of Tessa et al. (2026).
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix

DATA = Path(__file__).resolve().parent.parent / "data"
OUTCOME = {"true-positive": (1, 1), "false-positive": (0, 1), "true-negative": (0, 0), "false-negative": (1, 0)}


def report(title, y, p):
    print(f"--- {title} ---")
    print("Precision:", round(precision_score(y, p, zero_division=0), 3))
    print("Recall:   ", round(recall_score(y, p), 3))
    print("F1-score: ", round(f1_score(y, p), 3))
    if len(set(p)) < 2:
        print("MCC:       undefined (only one class predicted; scikit-learn returns 0)")
    else:
        print("MCC:      ", round(matthews_corrcoef(y, p), 3))
    print("Confusion matrix (rows = actual Non-HL/HL, columns = predicted):")
    print(confusion_matrix(y, p, labels=[0, 1]))


res = pd.read_excel(sys.argv[1])
res = res[res["P2"].isin(OUTCOME.keys())].copy()   # keep the 135 evaluated instances
res["key"] = res["Name"].str.extract(r"^(.*?_\d+)_sev")[0].str.lower()
y_all = [OUTCOME[o][0] for o in res["P2"]]
p_all = [OUTCOME[o][1] for o in res["P2"]]
report("Gemini 1.5 Pro, Prompt 2 - all instances", y_all, p_all)

test = pd.read_csv(DATA / "hl_test.csv")
test["key"] = test["case_id"].str.extract(r"^(.*?_\d+)_sev")[0].str.lower()
m = test.merge(res[["key", "P2"]], on="key", how="left")
assert m["P2"].notna().all(), "some test instances were not found in results.xlsx"
report("Gemini 1.5 Pro, Prompt 2 - fixed test set (27 instances)",
       [OUTCOME[o][0] for o in m["P2"]], [OUTCOME[o][1] for o in m["P2"]])
