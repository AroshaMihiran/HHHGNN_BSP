"""Recompute Tables 3–4, Figure 9 and the subgroup comparisons from manuscript_studies/data.

Run with Python 3.10 or later, passing the data directory and output CSV.
All denominators come from the corresponding physical target and partition.
Subgroups use the full test range. EQ is already dimensionless.
"""
import csv
import gzip
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def check(data):
    def read(name):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(data / name, "rt", encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)

    def verify(a, b):
        if not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError(f"{a} differs from {b}")

    names = dict(zip(("M1", "M3", "M4", "M5", "M7"), ("GNN", "H", "HH", "HHH", "HHH+Phy")))
    ranges = {}
    result = []
    for r in read("split_accuracy.csv"):
        task, target, part, model = (r[key] for key in ("task", "target", "split", "model"))
        denom = float(r["FEM_max"]) - float(r["FEM_min"])
        verify(denom, ranges.setdefault((part, target), denom))
        for score, raw in [("NRMSE", "RMSE"), ("NMAE", "MAE")]:
            v = 100 * float(r[raw]) / denom
            verify(v, r[f"range_{score}_percent"])
            result.append([part, task, "pooled", target, names[model], score + "_pct",
                           r["cases"], r["observations"], denom, r["unit"], v])

    scores = defaultdict(dict)
    for fn in ("normalized_native_cases.csv.gz", "vertical_spring_case_errors.csv.gz"):
        for r in read(fn):
            key = (r["task"], r["component"], r["model"])
            assert r["case"] not in scores[key]
            scores[key][r["case"]] = float(r["value"])

    markers = {(r["task"], r["target"], r["model"]): r for r in read("controlled_0789_box_positions.csv")}
    assert len(markers) == 40
    for r in read("native_box_quantiles.csv"):
        task, target, model = (r[key] for key in ("task", "metric", "model"))
        vals = scores[task, target, model]
        med = statistics.median(vals.values())
        assert len(vals) == int(r["n"])
        verify(med, r["median"])
        marker = markers[task, target, model]
        verify(med, marker["test_median"])
        dot = float(marker["rmse_or_eq"])
        if target != "EQ":
            dot *= 100 / ranges["test", target]
        verify(dot, marker["plotted_value"])
        for group, value in [("case_median", med), ("case_maximum", max(vals.values())),
                             ("controlled_0789", dot)]:
            result.append(["test", task, group, target, names[model],
                           "EQ" if target == "EQ" else "NRMSE_pct", 1 if group.startswith("controlled") else len(vals),
                           "", "", "", value])
        for other in names:
            if other == model:
                continue
            ref = scores[task, target, other]
            assert vals.keys() == ref.keys()
            wins = sum(v < ref[k] for k, v in vals.items())
            result.append(["test", task, "paired", target, names[model], "cases_lower_than_" + names[other],
                           len(vals), "", "", "", wins])

    def pool(fn, field, target, unit, model, group, task):
        n = sum(int(r[field]) for r in fn)
        d = ranges["test", target]
        value = 100 * math.sqrt(math.fsum(s for s in model[1]) / n) / d
        result.append(["test", task, group, target, model[0], "NRMSE_pct", len(fn), n, d, unit, value])
        return value

    braces = defaultdict(list)
    for r in read("brace_horizontal_test_cases.csv.gz"):
        braces[r["model"]].append(r)
    for r in read("brace_horizontal_test_summary.csv"):
        rows = braces[r["model"]]
        value = pool(rows, "n", "Ux", "mm", (r["name"], [float(a["brace_SSE_mm2"]) for a in rows]),
                     "brace_joints", "forward")
        verify(value, 100 * float(r["pooled_RMSE_mm"]) / ranges["test", "Ux"])

    forces = defaultdict(list)
    for r in read("test_load_reaction_paired_cases.csv.gz"):
        forces[r["group"]].append(r)
    for r in read("test_load_reaction_pooled.csv"):
        group, target = r["group"], r["component"]
        rows = forces[group]
        assert len(rows) == int(r["cases"])
        assert sum(int(a["joints"]) for a in rows) == int(r["joints"])
        for name, prefix in (("HHH", "HHH"), ("HHH+Phy", "HHH_Phys")):
            sse = [float(a[prefix + "_sse_kN2"]) for a in rows]
            v = pool(rows, "joints", target, "kN", (name, sse), group, "inverse")
            verify(v, r[prefix + "_NRMSE_percent"])
        lower = sum(float(a["HHH_Phys_sse_kN2"]) < float(a["HHH_sse_kN2"]) for a in rows)
        assert lower == int(r["cases_with_lower_physics_RMSE"])
        result.append(["test", "inverse", group, target, "HHH+Phy", "cases_lower_than_HHH",
                       len(rows), "", "", "", lower])
    return result


if __name__ == "__main__":
    rows = check(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow("partition task population target model measure cases observations range unit value".split())
        writer.writerows(rows)
    print(f"Wrote {len(rows)} verified comparisons")
