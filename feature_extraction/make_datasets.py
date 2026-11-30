"""Builds the six train/test CSV files used in the experiments from the combined feature file.

Usage: python feature_extraction/make_datasets.py <combined features csv> <output dir>
  hl_train.csv / hl_test.csv           lexical features (24)
  hl_train_dep.csv / hl_test_dep.csv   dependency-based features (13)
  hl_train_exp2.csv / hl_test_exp2.csv combined features (37)
"""
import sys
from pathlib import Path
import pandas as pd

src, out = pd.read_csv(sys.argv[1]), Path(sys.argv[2])
meta = ["case_id", "project_group_id", "split", "label_hl"]
dep = [c for c in src.columns if c.startswith("dep_")]
lex = [c for c in src.columns if c not in meta + dep]
for suffix, cols in [("", lex), ("_dep", dep), ("_exp2", lex + dep)]:
    for split in ["train", "test"]:
        src[src["split"] == split][meta + cols].to_csv(out / f"hl_{split}{suffix}.csv", index=False)
print("lexical:", len(lex), "dependency:", len(dep))
