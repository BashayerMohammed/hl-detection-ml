# Machine Learning-Based Detection of Hub-Like Dependency Architectural Smells

Replication package for the study *"Machine Learning-Based Detection of Hub-Like Dependency Architectural Smells: A Comparative Study"*.

The study compares four machine learning algorithms (Random Forest, XGBoost, SVM, and ANN) for distinguishing Hub-Like Dependency (HL) smells from other architectural smells, using lexical and dependency-based features extracted from Java source code. The models are evaluated with a fixed project-level train/test split and with Leave-One-Project-Out cross-validation (LOPO), and are compared with a rule-based baseline and with the LLM-based results reported by Tessa et al. (2026).

## Repository structure

```
hl-detection-ml/
├── data/                  Extracted features and the project-level split
├── feature_extraction/    Scripts that extract the features from the source code
├── models/                One script per machine learning algorithm
├── baselines/             Rule-based baseline and LLM reference
├── run_all.py             Runs all algorithms on all feature sets (Tables 5 and 6)
└── requirements.txt
```

## Dataset

The source code of the 135 smell instances (100 HL and 35 non-HL) comes from the dataset published by Tessa et al. (2026), available in their replication package (`ECSA-2025-dataset-main`). It is **not** redistributed here. The extracted features needed to reproduce all results are included in `data/`.

| File | Feature set | Features |
|---|---|---|
| `hl_train.csv`, `hl_test.csv` | Lexical | 24 |
| `hl_train_dep.csv`, `hl_test_dep.csv` | Dependency-based | 13 |
| `hl_train_exp2.csv`, `hl_test_exp2.csv` | Combined | 37 |
| `project_split.csv` | Project-level split (108 training / 27 test instances) | – |

Every file contains the columns `case_id`, `project_group_id`, `split`, and `label_hl` (1 = HL, 0 = non-HL), followed by the features.

## Setup

Python 3.10 or later is required. The results in the paper were obtained in Google Colab with scikit-learn 1.6.1 and XGBoost 3.4.1.

```
pip install -r requirements.txt
```

Note: Random Forest results may differ slightly between scikit-learn versions.

## Reproducing the results

**All experiments (Tables 5 and 6):**
```
python run_all.py
```
This prints the fixed-split and LOPO results of the four algorithms on the three feature sets, and saves them to `all_results.csv`.

**A single algorithm:**
```
python models/2_xgboost.py          # lexical features
python models/2_xgboost.py _dep     # dependency-based features
python models/2_xgboost.py _exp2    # combined features
```

**Rule-based baseline:**
```
python baselines/rule_baseline.py
```

**LLM-based reference (Gemini 1.5 Pro, Prompt 2):** requires `results.xlsx` from the replication package of Tessa et al. (2026).
```
python baselines/gemini_reference.py path/to/results.xlsx
```

## Re-extracting the features (optional)

The files in `data/` can be regenerated from the original dataset:

```
python feature_extraction/extract_features.py path/to/ECSA-2025-dataset-main data/project_split.csv lexical.csv
python feature_extraction/extract_dependencies.py path/to/ECSA-2025-dataset-main lexical.csv all_features.csv
python feature_extraction/make_datasets.py all_features.csv data/
```

## Reference

Tessa, C., Bochicchio, M., & Arcelli Fontana, F. (2026). Exploring architectural smells detection through LLMs. In *Software Architecture: ECSA 2025* (LNCS, Vol. 15929, pp. 90–98). Springer. https://doi.org/10.1007/978-3-032-02138-0_6

## License

MIT License (see `LICENSE`).
