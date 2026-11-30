"""Dependency-graph features for each ECSA-2025 smell case (experiment 2).

The code of a case is a concatenation of Java files; each file starts with a `package` line.
For every file we collect the types it declares, then add an edge A -> B when file A
mentions a type declared in file B. Only types inside the case are visible, so the
fan-in / fan-out values are approximations of the real project-wide values.

Usage: python feature_extraction/extract_dependencies.py <ECSA dir> <lexical features csv> <out csv>
"""
import sys, re, glob, os
import numpy as np, pandas as pd
import networkx as nx

base, feat_csv, out_csv = sys.argv[1:4]
exp1 = pd.read_csv(feat_csv)

DECL = re.compile(r"\b(?:class|interface|enum|record)\s+([A-Z]\w*)")


def strip_strings(code):
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    return re.sub(r"'(?:\\.|[^'\\])'", "''", code)


def split_files(code):
    parts = re.split(r"(?m)^(?=\s*package\s+[\w.]+\s*;)", code)
    return [p for p in parts if p.strip()]


def dependency_features(txt):
    files = split_files(strip_strings(txt))
    declared = [set(DECL.findall(f)) for f in files]
    owner = {}
    for i, names in enumerate(declared):
        for n in names:
            owner.setdefault(n, i)
    g = nx.DiGraph()
    g.add_nodes_from(range(len(files)))
    for i, f in enumerate(files):
        words = set(re.findall(r"\b[A-Z]\w*\b", f))
        for name in words & owner.keys():
            j = owner[name]
            if j != i:
                g.add_edge(i, j)
    n = g.number_of_nodes()
    fin = np.array([g.in_degree(v) for v in g]) if n else np.zeros(1)
    fout = np.array([g.out_degree(v) for v in g]) if n else np.zeros(1)
    hub = int(np.argmax(np.minimum(fin, fout) * 1000 + fin + fout))  # node strongest on BOTH in and out
    sccs = [c for c in nx.strongly_connected_components(g) if len(c) > 1]
    return dict(
        dep_n_files=n,
        dep_n_edges=g.number_of_edges(),
        dep_density=nx.density(g) if n > 1 else 0.0,
        dep_max_fan_in=int(fin.max()),
        dep_max_fan_out=int(fout.max()),
        dep_hub_fan_in=int(fin[hub]),
        dep_hub_fan_out=int(fout[hub]),
        dep_hub_min_in_out=int(min(fin[hub], fout[hub])),
        dep_hub_share_of_edges=(fin[hub] + fout[hub]) / max(g.number_of_edges(), 1),
        dep_fan_in_gini=float(np.abs(np.subtract.outer(fin, fin)).mean() / (2 * fin.mean())) if fin.mean() else 0.0,
        dep_reciprocal_edges=sum(1 for u, v in g.edges if g.has_edge(v, u)) // 2,
        dep_nodes_in_cycles=sum(len(c) for c in sccs),
        dep_cycle_share=sum(len(c) for c in sccs) / max(n, 1),
    )


rows = []
for case in exp1["case_id"]:
    d = glob.glob(os.path.join(base, "*", case))
    txt = open(os.path.join(d[0], "code_uncommented.txt"), encoding="utf-8", errors="ignore").read()
    rows.append(dict(case_id=case, **dependency_features(txt)))
out = exp1.merge(pd.DataFrame(rows), on="case_id")
out.to_csv(out_csv, index=False)
dep_cols = [c for c in out.columns if c.startswith("dep_")]
print(out.shape)
print(out.groupby("label_hl")[dep_cols].median().T.round(2))
