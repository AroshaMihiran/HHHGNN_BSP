"""Compare a reviewer run with the published native-test scores for one included layout."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def compare(case, folder):
    base=Path(__file__).resolve().parent/"examples"
    expected=pd.read_csv(base/"published_case_scores.csv")
    expected=expected[expected.case==case]
    if expected.empty:raise ValueError(f"No bundled native reference for {case}")
    errors=pd.read_csv(folder/"accuracy.csv")
    eq=pd.read_csv(folder/"equilibrium.csv")
    results=[]
    for _,row in expected.iterrows():
        if not ((eq.model==row.model)&(eq.task==row.task)).any():continue
        if row.metric=="EQ":
            got=eq.loc[(eq.model==row.model)&(eq.task==row.task),"normalized_equilibrium"].item()
            unit="dimensionless"; tolerance=0.001
        else:
            name="forward" if row.task=="forward" else "inverse identification"
            got=errors.loc[(errors.model==row.model)&(errors.task==name)&(errors.quantity==row.metric),"NRMSE_percent"].item()
            unit="percentage points";tolerance=.05
        results.append([row.model,row.task,row.metric,got,row.archived,abs(got-row.archived),unit,tolerance])
    table=pd.DataFrame(results,columns=["model","task","metric","run","archived","difference","units","tolerance"])
    if table.empty:raise ValueError("No comparable records in this run. Use the default reference mode.")
    print(table.groupby(["task","units"]).difference.agg(["count","max"]).to_string())
    passed=np.isfinite(table.difference)&(table.difference<=table.tolerance)
    if not passed.all():
        print(table.loc[~passed].to_string(index=False));return False
    return True


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--case",required=True,help="native layout identifier, e.g. layout_0496_lc3")
    parser.add_argument("--results",required=True,type=Path,help="output of run_models.py")
    args=parser.parse_args()
    sys.exit(0 if compare(args.case,args.results) else 1)
