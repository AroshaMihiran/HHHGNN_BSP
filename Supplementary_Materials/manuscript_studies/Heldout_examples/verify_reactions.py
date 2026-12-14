"""Independently verify reaction plates against the source FEM and inverse test exports.

Usage: python verify_reactions.py DATASET FINAL_MODELS_INVERSE [--report FILE]
The data and artwork directories are located alongside this script.
"""
import argparse
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


def prediction_exports(models, cases, folder):
    path = models / folder / "node_predictions.csv"
    cols = ["layout", "joint_id", "component", "supervised", "S_true_kN", "S_pred_kN"]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=320000):
        keep = chunk.layout.isin(cases) & chunk.component.isin(["Sx", "Sz"])
        if keep.any():
            parts.append(chunk.loc[keep])
    result = pd.concat(parts).set_index(["layout", "component", "joint_id"]).sort_index()
    assert result.index.is_unique
    return result


def svg_panels(figure):
    root = ET.parse(figure).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    return [group for group in root.iter("g") if group.get("id", "").startswith("axes_")]


def check_illustration(panel, ordered_kN, conversion, layout, support):
    ticks = []
    for tick in panel.iter("g"):
        if tick.get("id", "").startswith("ytick_"):
            value = float(tick.find(".//text").text.strip().replace("\N{MINUS SIGN}", "-"))
            y = float(tick.find(".//use").get("y"))
            ticks.append((value, y))
    assert len(ticks) >= 2
    labels, coordinates = np.array(ticks).T
    transform = np.polyfit(labels, coordinates, 1)
    assert transform[0] < 0
    np.testing.assert_allclose(np.polyval(transform, labels), coordinates, atol=1.5e-6, rtol=0)
    headings = [g for g in panel if g.get("id", "").startswith("text_")]
    titles = ["".join(t.text or "" for t in h.iter("tspan")).replace(" ", "").replace("\xa0", "") for h in headings]
    heading, = [title for title in titles if title.startswith(layout)]
    # SVG groups ordinary text separately from the math face for R and its subscript.
    support_title, symbol, unit = ("Base", "Rz", "(kN)") if support == "base" else ("Putlog", "Rx", "(N)")
    assert heading.startswith(layout + support_title) and symbol in heading and unit in heading, heading
    lines = [g for g in panel if g.get("id", "").startswith("line2d_")]
    # A short hand-set tick is present in some exports of the 0902 putlog view.
    if len(lines)==5 and (layout, support)==("0902","putlog"):
        tick = lines.pop()
        assert not list(tick.iter("use"))
        xy = np.array(re.findall(r"[ML]\s*([-+\d.eE]+)\s+([-+\d.eE]+)", tick.find("path").get("d")),dtype=float)
        assert xy.shape==(2,2) and 0 < abs(xy[1,0]-xy[0,0]) < 4
        np.testing.assert_allclose(xy[:,1],np.polyval(transform,-.5),rtol=0,atol=.001)
    assert len(lines) == 4  # zero line, FEM curve, GNN markers, HHH+Phy markers
    path = lines[1].find("path").get("d")
    coords = np.array(re.findall(r"[ML]\s*([-+\d.eE]+)\s+([-+\d.eE]+)", path), dtype=float)
    for index, values in enumerate(ordered_kN):
        xy = coords if index == 0 else np.array([
            (float(mark.get("x")), float(mark.get("y"))) for mark in lines[index + 1].iter("use")
        ])
        assert len(xy) == len(values)
        np.testing.assert_allclose(xy[:, 0], np.linspace(coords[0, 0], coords[-1, 0], len(coords)),
                                   atol=1.5e-6, rtol=0)
        np.testing.assert_allclose(xy[:, 1], np.polyval(transform, values * conversion), atol=1.5e-4, rtol=0)


def support_sequence(joints, support):
    """Return positions in the plotted order from the original FEM joint table."""
    identifiers = list(joints.index)
    if support=="putlog":
        return sorted(range(len(joints)), key=lambda i: (joints.X.iloc[i], joints.Z.iloc[i]))
    brace = joints.Connection_Type.eq("bracing-base-offset")
    standard = joints.Connection_Type.eq("standard-base")
    assert (brace | standard).all() and brace.sum()==2
    feet = joints[brace].sort_values("X")
    pairs = joints[standard].sort_values(["X","Y"])
    assert feet.X.tolist()==[pairs.X.min(),pairs.X.max()]
    assert (pairs.groupby("X").size()==2).all()
    assert (pairs.Y.iloc[::2]==0).all() and (pairs.Y.iloc[1::2]>0).all()
    assert pairs.index.tolist()==["J"+str(i+1) for i in range(len(pairs))]
    return [identifiers.index(j) for j in [feet.index[0],*pairs.index,feet.index[1]]]


def audit(dataset, models):
    home = Path(__file__).resolve().parent
    data = home / "data"
    cases = pd.read_csv(data / "selected_cases.csv").case.tolist()
    exports = {name: prediction_exports(models, cases, folder)
               for name, folder in (("GNN", "A1_graph"), ("HHH_Phy", "A7_hetero_full_phys"))}
    panel_rows = pd.read_csv(data / "heldout_reactions.csv", dtype={"layout": str})
    panel_rows = panel_rows.set_index(["layout", "restraint", "component", "joint"]).sort_index()
    summary_rows = pd.read_csv(data / "heldout_reaction_rmse.csv", dtype={"layout": str})
    summary_rows = summary_rows.set_index(["layout", "restraint"])
    assert panel_rows.index.is_unique and summary_rows.index.is_unique
    panels = []
    for letter in "ab":
        stem = f"heldout_reactions_{letter}.svg"
        file = home / "artwork" / ("Figure_16_" + stem)
        panels.extend(svg_panels(file if file.exists() else home / "artwork" / stem))
    assert len(panels) == len(summary_rows) == len(cases)*2 == 8
    report = []
    for slot, case in enumerate(cases):
        case_dir = dataset / case
        joints = pd.read_csv(case_dir / "Joint_coordinate_FEM.csv").set_index("Joint_ID")
        results = pd.read_csv(case_dir / "Joint_results_FEM.csv",
                              usecols=["Load_Case", "Joint_ID", "React_F1_kN", "React_F3_kN"])
        results = results[results.Load_Case.eq("COMBO_SW_IL_WL")].set_index("Joint_ID")
        assert joints.index.is_unique and results.index.is_unique and set(joints.index) == set(results.index)
        layout = case.split("_")[1]
        # The recorded ground pins and bracing feet restrain all translations. Elevated
        # putlogs supply longitudinal reactions only where the longitudinal restraint is active.
        ground = joints.Z.abs().lt(1e-6) | joints.Connection_Type.eq("bracing-base-offset")
        putlog = ~ground & joints.has_putlog.eq(1) & joints.restrain_U1.eq(1)
        assert ground.any() and putlog.any() and not (joints.has_putlog.eq(1) & joints.restrain_U3.eq(1) & ~ground).any()
        vertical_applied = -joints[["self_weight_kN", "working_load_kN", "impact_load_kN"]].sum(axis=1)
        assert joints.wind_load_kN.fillna(0).eq(0).all() and vertical_applied.lt(0).any()
        closure = abs(results.loc[ground, "React_F3_kN"].sum() + vertical_applied.sum())
        assert closure < 1.e-5
        for offset, (name, mask, rx, sx, src, conversion) in enumerate((
                ("base", ground, "Rz", "Sz", "React_F3_kN", 1.0),
                ("putlog", putlog, "Rx", "Sx", "React_F1_kN", 1000.0))):
            ids = joints.index[mask]
            table = panel_rows.loc[(layout, name, rx)]
            assert set(ids) == set(table.index)
            table = table.loc[ids]
            applied = vertical_applied.loc[ids].to_numpy() if name == "base" else np.zeros(len(ids))
            truth = results.loc[ids, src].to_numpy()
            np.testing.assert_allclose(table.FEM_kN, truth, atol=5e-11, rtol=1e-10)
            np.testing.assert_allclose(table.applied_kN, applied, atol=1e-12, rtol=0)
            summary = summary_rows.loc[(layout, name)]
            assert summary.n == len(ids)
            ordered = [truth]
            model_errors = {}
            for key, archive in exports.items():
                selection = archive.loc[(case, sx)].loc[ids]
                assert selection.supervised.all()
                np.testing.assert_allclose(selection.S_true_kN, truth + applied, atol=2e-6, rtol=2e-6)
                # Released fields hold float32 checkpoint values, while CSV uses decimal serialization.
                reaction = selection.S_pred_kN.to_numpy(dtype=np.float32).astype(float) - applied
                np.testing.assert_allclose(table[key + "_kN"], reaction, atol=2e-7, rtol=1e-7)
                rmse = float(np.sqrt(np.mean((reaction - truth)**2)))
                np.testing.assert_allclose(summary[key + "_RMSE_kN"], rmse, atol=2e-7, rtol=1e-7)
                model_errors[key] = rmse
                ordered.append(reaction)
            order = support_sequence(joints.loc[ids], name)
            check_illustration(panels[2*slot + offset], np.array(ordered)[:, order], conversion, layout, name)
            report.append(dict(case=case, support=name, component=rx, n=len(ids),
                               FEM_vertical_closure_kN=closure, axis_units="N" if conversion == 1000 else "kN",
                               RMSE_kN=model_errors))
    assert sum(group["n"] for group in report) == len(panel_rows) == 125
    # The component test ranges are shared by all four layouts (Section 2.4).
    stats = pd.read_csv(data / "heldout_reaction_errors.csv", dtype={"layout": str})
    assert len(stats) == 16
    for letter,start in (("a",0),("b",4)):
        root = ET.parse(home/"artwork"/f"Figure_16_heldout_reactions_{letter}.svg").getroot()
        words = [u for u in root.iter() if u.tag.endswith("}text")]
        labels = [u.text for u in words if "rotate(-90)" in u.get("transform","")]
        percentages = [u.text for u in words if (u.text or "").endswith("%")]
        assert len(percentages)==8
        for index,item in enumerate(report[start:start+4]):
            layout = item["case"].split("_")[1]
            support = item["support"]
            table = panel_rows.loc[(layout,support,item["component"])]
            coordinates = pd.read_csv(dataset/item["case"]/"Joint_coordinate_FEM.csv").set_index("Joint_ID").loc[table.index]
            seq = support_sequence(coordinates, support)
            assert labels[:len(seq)] == [table.index[i].removeprefix("J") for i in seq]
            labels = labels[len(seq):]
            span = 34.60539722442627 if support=="base" else 1.043692708015442
            for j,channel in enumerate(["GNN","HHH_Phy"]):
                e = abs(table[channel+"_kN"]-table.FEM_kN)
                nrmse = 100*np.sqrt((e**2).mean())/span
                assert percentages[2*index+j] == f"{nrmse:.3f}%"
                row = stats.loc[(stats.layout==layout)&(stats.restraint==support)&
                                (stats.model==("GNN" if j==0 else "HHH+Phy"))].iloc[0]
                assert e.idxmax()==row.max_error_joint
                other = "GNN_kN" if j else "HHH_Phy_kN"
                other_error = abs(table.loc[e.idxmax(),other]-table.loc[e.idxmax(),"FEM_kN"])
                np.testing.assert_allclose([row.NRMSE_pct,row.max_abs_error_kN,row.other_abs_error_here_kN],
                                           [nrmse,e.max(),other_error],rtol=1e-9,atol=1e-12)
        assert not labels
    return dict(joint_reactions=len(panel_rows), panels=len(panels), plotted_values=3*len(panel_rows),
                FEM_combo="COMBO_SW_IL_WL", checks=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("inverse_models", type=Path)
    parser.add_argument("--report", type=Path, help="optional output JSON")
    args = parser.parse_args()
    result = audit(args.dataset, args.inverse_models)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"Verified {result['joint_reactions']} restrained joint components and {result['plotted_values']} signed values in eight panels.")
