"""Runs the 4 algorithms on the 3 feature sets; prints fixed-split and LOPO results."""
import numpy as np, pandas as pd
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
from xgboost import XGBClassifier

def make(name, y_tr):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                             eval_metric="logloss", random_state=42)
    if name == "SVM":
        return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                             SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42))
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=3000, random_state=42))

def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(Precision=round(precision_score(y, p, zero_division=0), 3), Recall=round(recall_score(y, p), 3),
                F1=round(f1_score(y, p), 3), MCC=round(matthews_corrcoef(y, p), 3), TP=tp, TN=tn, FP=fp, FN=fn)

rows = []
for exp, fs in [("", "Lexical (24)"), ("_dep", "Dependency-based (13)"), ("_exp2", "Combined (37)")]:
    tr, te = pd.read_csv(DATA / f"hl_train{exp}.csv"), pd.read_csv(DATA / f"hl_test{exp}.csv")
    feats = [c for c in tr.columns if c not in ["case_id", "project_group_id", "split", "label_hl"]]
    data = pd.concat([tr, te]); X, y, g = data[feats], data["label_hl"].to_numpy(), data["project_group_id"]
    for name in ["Random Forest", "XGBoost", "SVM", "ANN"]:
        ytr = tr["label_hl"].to_numpy()
        p = make(name, ytr).fit(tr[feats], ytr).predict(te[feats])
        rows.append(dict(Eval="Fixed split", Model=name, Features=fs, **scores(te["label_hl"].to_numpy(), p)))
        pl = np.zeros_like(y)
        for a, b in LeaveOneGroupOut().split(X, y, g):
            pl[b] = make(name, y[a]).fit(X.iloc[a], y[a]).predict(X.iloc[b])
        rows.append(dict(Eval="LOPO", Model=name, Features=fs, **scores(y, pl)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
for e in ["Fixed split", "LOPO"]:
    print(f"\n===== {e} =====")
    print(out[out.Eval == e].drop(columns="Eval").to_string(index=False))
out.to_csv(Path(__file__).resolve().parent / "all_results.csv", index=False)
print("\nSaved all_results.csv")
