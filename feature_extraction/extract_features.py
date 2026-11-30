"""Recompute lexical/static features for every ECSA-2025 smell case from code_uncommented.txt.

Usage: python feature_extraction/extract_features.py <ECSA-2025-dataset-main dir> data/project_split.csv <out csv>
The project-level train/test split is read from data/project_split.csv.
"""
import sys, re, glob, os
import numpy as np, pandas as pd

base, split_csv, out_csv = sys.argv[1:4]
split = pd.read_csv(split_csv)[["case_id", "project_group_id", "split"]]


def strip_strings(code):
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    return re.sub(r"'(?:\\.|[^'\\])'", "''", code)


def features(txt):
    lines = [l for l in txt.splitlines() if l.strip()]
    code = strip_strings(txt)
    imports = re.findall(r"^\s*import\s+(static\s+)?([\w.]+(?:\.\*)?)\s*;", code, flags=re.M)
    kloc = max(len(lines), 1) / 1000
    f = dict(
        loc_nonblank=len(lines),
        package_declaration_count=len(re.findall(r"^\s*package\s+[\w.]+\s*;", code, flags=re.M)),
        import_count=len(imports),
        unique_import_count=len({i[1] for i in imports}),
        class_declaration_count=len(re.findall(r"\bclass\s+[A-Z]\w*", code)),
        interface_declaration_count=len(re.findall(r"\binterface\s+[A-Z]\w*", code)),
        enum_declaration_count=len(re.findall(r"\benum\s+[A-Z]\w*", code)),
        annotation_count=len(re.findall(r"@[A-Z]\w*", code)),
        if_count=len(re.findall(r"\bif\s*\(", code)),
        for_loop_count=len(re.findall(r"\bfor\s*\(", code)),
        while_loop_count=len(re.findall(r"\bwhile\s*\(", code)),
        switch_count=len(re.findall(r"\bswitch\s*\(", code)),
        try_count=len(re.findall(r"\btry\b", code)),
        catch_count=len(re.findall(r"\bcatch\s*\(", code)),
        throw_count=len(re.findall(r"\bthrow\b", code)),
        return_count=len(re.findall(r"\breturn\b", code)),
        lambda_count=len(re.findall(r"->", code)),
        object_creation_count=len(re.findall(r"\bnew\s+[A-Z]\w*\s*[(<]", code)),
        array_creation_count=len(re.findall(r"\bnew\s+\w+\s*\[", code)),
        qualified_name_or_member_access_count_approx=len(re.findall(r"\b\w+\.\w+", code)),
    )
    depth = mx = 0
    for ch in code:
        if ch == "{":
            depth += 1; mx = max(mx, depth)
        elif ch == "}":
            depth = max(depth - 1, 0)
    f["max_brace_nesting_depth_approx"] = mx
    cf = f["if_count"] + f["for_loop_count"] + f["while_loop_count"] + f["switch_count"] + f["try_count"]
    f["imports_per_kloc"] = f["import_count"] / kloc
    f["control_flow_per_kloc"] = cf / kloc
    f["qualified_accesses_per_kloc_approx"] = f["qualified_name_or_member_access_count_approx"] / kloc
    return f


rows = []
for case in split["case_id"]:
    d = glob.glob(os.path.join(base, "*", case))
    assert len(d) == 1, case
    txt = open(os.path.join(d[0], "code_uncommented.txt"), encoding="utf-8", errors="ignore").read()
    rows.append(dict(case_id=case, label_hl=int(case.endswith("_hl")), **features(txt)))
out = split.merge(pd.DataFrame(rows), on="case_id")
out.to_csv(out_csv, index=False)
print(out.shape, out.groupby("split")["label_hl"].value_counts().to_dict())
