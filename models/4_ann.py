import sys
import numpy as np
import pandas as pd
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data"
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix

# ---------- 1. Load data ----------
# experiment: ""  = experiment 1 (24 lexical features)
#             "_exp2" = experiment 2 (lexical + dependency features)
#             "_dep"  = dependency features only
# run as:  python models/<file>.py   or  python models/<file>.py _exp2   or  python models/<file>.py _dep
exp = sys.argv[1] if len(sys.argv) > 1 else ""
train = pd.read_csv(DATA / f"hl_train{exp}.csv")   # 108 cases
test = pd.read_csv(DATA / f"hl_test{exp}.csv")     # 27 cases
features = [c for c in train.columns if c not in ["case_id", "project_group_id", "split", "label_hl"]]
X_train, y_train = train[features], train["label_hl"]   # 1 = Hub-Like Dependency, 0 = other smell
X_test, y_test = test[features], test["label_hl"]

# ---------- 2. Model: ANN ----------
# neural network with one hidden layer of 16 neurons; inputs scaled like SVM
model = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                      MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01,
                                    max_iter=3000, random_state=42))

# ---------- 3. Train ----------
model.fit(X_train, y_train)

# ---------- 4. Evaluation A: fixed test set (27 cases) ----------
y_pred = model.predict(X_test)
print("Experiment:", exp or "_exp1", "| features:", len(features))
print("--- Fixed test set (27 cases) ---")
print("ANN")
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 3))
print("Recall:   ", round(recall_score(y_test, y_pred), 3))
print("F1-score: ", round(f1_score(y_test, y_pred), 3))
print("MCC:      ", round(matthews_corrcoef(y_test, y_pred), 3))
print("Confusion matrix (rows = actual Non-HL/HL, columns = predicted):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# ---------- 5. Evaluation B: Leave-One-Project-Out (all 135 cases) ----------
# every project is held out once; more stable than the small fixed test set
data = pd.concat([train, test])
y_all = data["label_hl"]
y_lopo = cross_val_predict(model, data[features], y_all,
                           groups=data["project_group_id"], cv=LeaveOneGroupOut())
print("--- Leave-One-Project-Out (135 cases) ---")
print("Precision:", round(precision_score(y_all, y_lopo, zero_division=0), 3))
print("Recall:   ", round(recall_score(y_all, y_lopo), 3))
print("F1-score: ", round(f1_score(y_all, y_lopo), 3))
print("MCC:      ", round(matthews_corrcoef(y_all, y_lopo), 3))
