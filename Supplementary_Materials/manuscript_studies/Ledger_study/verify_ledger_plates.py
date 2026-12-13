"""Check published vector points and printed atlas scores against the underlying tables."""
from argparse import ArgumentParser
from contextlib import closing
from decimal import Decimal
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pypdfium2 as pdfium


MODELS = ("GNN", "H", "HH", "HHH", "HHH+Phy")
TASKS = ("forward", "inverse")
FLOAT = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[Ee][-+]?\d+)?"


def ticks(group, dimension):
    prefix = dimension + "tick_"
    return [g for g in group.iter("g") if g.get("id", "").startswith(prefix)]


def tick_value(tick):
    symbol = tick.find(".//text")
    if symbol is None:
        return None
    label = "".join("".join(symbol.itertext()).split()).replace("−", "-")
    if list(symbol):
        # Matplotlib typesets a decade as a base and a raised exponent.
        decade = re.fullmatch(r"10(-?\d+)", label)
        assert decade, label
        return 10. ** int(decade[1])
    return float(label)


def shared_tick_values(groups, dimension):
    labels = [[tick_value(tick) for tick in ticks(g, dimension)] for g in groups]
    return max(labels, key=lambda values: sum(value is not None for value in values))


class Axis:
    def __init__(self, group, y_scale, shared_x=None, shared_y=None):
        self.group = group
        self.scale = {"linear": lambda x: x, "log": np.log10, "asinh2": lambda x: np.arcsinh(x/2)}[y_scale]
        self.x_cal = self.calibrate("x", lambda x: x, shared_x)
        self.y_cal = self.calibrate("y", self.scale, shared_y)

    def calibrate(self, dimension, transform, fallback):
        values, positions = [], []
        marks = ticks(self.group, dimension)
        if fallback is not None:
            assert len(fallback) == len(marks), (self.group.get("id"), dimension)
        for index, tick in enumerate(marks):
            value = tick_value(tick)
            if value is None and fallback is not None:
                value = fallback[index]
            if value is None:
                continue
            mark = tick.find(".//use")
            assert mark is not None
            positions.append(float(mark.get(dimension)))
            values.append(value)
        assert len(values) >= 2, (self.group.get("id"), dimension, values)
        a=transform(np.asarray(values,float))
        fit=np.polyfit(a,positions,1)
        np.testing.assert_allclose(np.polyval(fit,a),positions,rtol=0.,atol=2.e-6)
        return fit

    def scaled_y_bounds(self):
        patch = next(g for g in self.group if g.get("id", "").startswith("patch_"))
        corners = np.asarray(re.findall(FLOAT, patch.find("path").attrib["d"]), float).reshape(-1, 2)
        y = np.array([corners[:, 1].max(), corners[:, 1].min()])
        return (y - self.y_cal[1]) / self.y_cal[0]

    def check(self, key, xs, ys):
        path = self.group.find(f"./*[@id='{key}']/path")
        assert path is not None, key
        numbers=re.findall(FLOAT,path.attrib["d"])
        vertices=np.asarray(numbers,dtype=float).reshape((-1,2))
        expected=np.c_[np.polyval(self.x_cal,xs),np.polyval(self.y_cal,self.scale(np.asarray(ys)))]
        np.testing.assert_allclose(vertices,expected,rtol=0.,atol=6.e-6,err_msg=key)
        return len(vertices)


def svg_axes(folder, name, count):
    path=folder/f"ledger_mesh_{name}.svg"
    if not path.exists():
        path=next(folder.glob(f"Figure_*_ledger_mesh_{name}.svg"))
    root=ET.parse(path).getroot()
    for node in root.iter():
        node.tag=node.tag.rsplit("}",1)[-1]
    groups = [g for g in root.iter("g") if g.get("id", "").startswith("axes_")]
    assert [g.get("id") for g in groups] == [f"axes_{i+1}" for i in range(count)], name
    return groups


def check_convergence(folder, m):
    groups = svg_axes(folder, "convergence", 4)
    shared_x = shared_tick_values(groups, "x")
    for group in groups[2:]:
        labels = [tick_value(tick) for tick in ticks(group, "x")]
        assert labels == list(range(10)), (group.get("id"), labels)
    count = 0
    for row, task in enumerate(TASKS):
        for col, metric in enumerate(("nrmse_pct", "eq_loss")):
            ax = Axis(groups[row*2 + col], "log", shared_x)
            for name in MODELS:
                a = m[(m.task == task) & (m.model == name) & m.span.eq("all")].sort_values("k")
                count += ax.check(f"{task}_{metric}_{name}", a.k, a[metric])
    return count


def check_profiles(folder, p):
    counts = {}
    y_bounds = {"linear": [], "asinh2": []}
    for sheet, levels in (("profiles", range(4)), ("profiles_fine", range(4, 10))):
        groups = svg_axes(folder, sheet, 3 * len(levels))
        shared_x = shared_tick_values(groups, "x")
        count = 0
        for row, k in enumerate(levels):
            fields = p[p.k.eq(k)]
            ref = fields[(fields.task == "forward") & (fields.model == "GNN")].sort_values("x_m")
            reference_labels = [tick_value(tick) for tick in ticks(groups[3*row], "y")]
            assert reference_labels == [-24, -16, -8, 0], (sheet, k, reference_labels)
            ax = Axis(groups[3*row], "linear", shared_x)
            count += ax.check(f"reference_{k}", ref.x_m, ref.uz_ref_mm)
            y_bounds["linear"].append(ax.scaled_y_bounds())
            for col, task in enumerate(TASKS, 1):
                ax = Axis(groups[3*row + col], "asinh2", shared_x)
                y_bounds["asinh2"].append(ax.scaled_y_bounds())
                for name in MODELS:
                    a = fields[(fields.task == task) & (fields.model == name)].sort_values("x_m")
                    count += ax.check(f"{task}_{k}_{name}", a.x_m, a.uz_pred_mm - a.uz_ref_mm)
        counts[sheet] = count
    for scale, bounds in y_bounds.items():
        for panel in bounds[1:]:
            np.testing.assert_allclose(panel, bounds[0], rtol=0., atol=2.e-6, err_msg=scale)
    return counts


def check_identification(folder, m, points):
    groups = svg_axes(folder, "identification", 11)
    ei_groups = groups[:9]
    count = 0
    y_bounds = []
    for group in groups:
        assert [tick_value(tick) for tick in ticks(group, "x")] == list(range(10))
    for span, group in enumerate(ei_groups, 1):
        heading = f"({chr(ord('a') + span - 1)}) Span {span}"
        assert heading in [" ".join("".join(t.itertext()).split()) for t in group.iter("text")], heading
        ax = Axis(group, "log")
        y_bounds.append(ax.scaled_y_bounds())
        for name in MODELS:
            a = m[(m.task == "inverse") & (m.model == name) & m.span.eq(str(span))].sort_values("k")
            assert a.k.tolist() == list(range(10))
            count += ax.check(f"ei_span_{span}_{name}", a.k, a.ei_relative_rms_pct)
    for bounds in y_bounds[1:]:
        np.testing.assert_allclose(bounds, y_bounds[0], rtol=0., atol=2.e-6, err_msg="EI log range")
    for group, key in zip(groups[9:], ("kz", "fz")):
        ax = Axis(group, "linear")
        a = points[points.model.eq("GNN")].sort_values("k")
        count += ax.check("reference_" + key, a.k, a[key + "_true"])
        for name in MODELS:
            a = points[points.model.eq(name)].sort_values("k")
            count += ax.check(f"{key}_{name}", a.k, a[key + "_pred"])
    return count


def vector_checks(folder, p, m, points):
    return {
        "convergence": check_convergence(folder, m),
        **check_profiles(folder, p),
        "identification": check_identification(folder, m, points),
    }


def rounding_check(text,value):
    clean=text.strip().replace("−","-")
    if pd.isna(value):
        assert clean=="—", repr(text)
        return
    displayed=Decimal(clean)
    tolerance=float(10.**displayed.as_tuple().exponent)/2
    assert abs(float(displayed)-value)<=tolerance+1.e-8, (text,value)


def check_pdf(folder,m,spans,points):
    text_rows=0;point_rows=0
    with pdfium.PdfDocument(folder/"ledger_mesh_atlas.pdf") as doc:
        assert len(doc)==22
        for offset,task in enumerate(TASKS):
            keys=["nrmse_pct","nmae_pct","eq_loss"]
            if task=="inverse":
                keys+=["ei_nrmse_pct","ei_nmae_pct"]
            for k in range(10):
                with closing(doc[offset*11+k+1]) as page:
                    with closing(page.get_textpage()) as tp:
                        w,h=page.get_size()
                        sp=spans[spans.k.eq(k)].sort_values("span")
                        centres=(sp.x0_m+sp.x1_m)/2
                        xx=list(.157+.716*(centres-sp.x0_m.min())/(sp.x1_m.max()-sp.x0_m.min()))+[.941]
                        bottom,height=(.104,.442) if task=="forward" else (.135,.359)
                        dy=1/(5*(len(keys)+.36)+2.3)
                        for i,name in enumerate(MODELS):
                            frame=m[(m.task==task)&m.model.eq(name)&m.k.eq(k)].set_index("span")
                            for j,key in enumerate(keys):
                                y=bottom+height*(1-(2.23+i*(len(keys)+.36)+j)*dy)
                                for x,span in zip(xx,sp.span.astype(str).tolist()+["all"]):
                                    txt=tp.get_text_bounded((x-.030)*w,(y-.36*height*dy)*h,
                                                            (x+.030)*w,(y+.36*height*dy)*h)
                                    rounding_check(txt,frame.loc[span,key]);text_rows+=1
                        if task=="inverse":
                            bymodel=points[points.k.eq(k)].set_index("model")
                            for yp,key in zip([.68,.26],["kz","fz"]):
                                y=.060+.070*yp+.0035
                                for xr,name in zip(np.linspace(.37,.93,6),("Ref.",*MODELS)):
                                    x=.028+.946*xr
                                    txt=tp.get_text_bounded((x-.035)*w,(y-.006)*h,(x+.035)*w,(y+.006)*h)
                                    value=bymodel.loc["GNN",key+"_true"] if name=="Ref." else bymodel.loc[name,key+"_pred"]
                                    rounding_check(txt,value);point_rows+=1
                                    other=tp.get_text_bounded((x-.035)*w,(y-.070*.195-.005)*h,(x+.035)*w,(y-.070*.195+.005)*h)
                                    relative=np.nan if name=="Ref." else 100*abs(value-bymodel.loc[name,key+"_true"])/abs(bymodel.loc[name,key+"_true"])
                                    rounding_check(other,relative);point_rows+=1
    return text_rows,point_rows


def main(data,folder):
    p=pd.read_csv(data/"ledger_profiles.csv")
    m=pd.read_csv(data/"ledger_metrics.csv",dtype={"span":str})
    s=pd.read_csv(data/"ledger_spans.csv")
    points=pd.read_csv(data/"ledger_points.csv")
    e=pd.read_csv(data/"ledger_ei_profiles.csv")
    scales=json.loads((data/"normalization.json").read_text("utf-8"))
    inverse = m[m.task.eq("inverse")]
    assert len(inverse) == 500
    for _, region in inverse.groupby("span"):
        reference = region.ei_reference_rms_knm2
        np.testing.assert_allclose(reference, reference.iloc[0], rtol=1.e-12, atol=0.)
    count=0
    for (task,k,name),frame in p.groupby(["task","k","model"]):
        score=m[(m.task==task)&m.k.eq(k)&m.model.eq(name)].set_index("span")
        byspan=s[s.k.eq(k)].set_index("span")
        for sid,row in score.iterrows():
            adj=frame
            ei=e[e.k.eq(k)&e.model.eq(name)]
            if sid!="all":
                band=byspan.loc[int(sid)]
                adj=adj[adj.x_m.between(band.x0_m-1.e-8,band.x1_m+1.e-8)]
                ei=ei[ei.span.eq(int(sid))]
            assert len(adj)==row.mesh_joints
            err=adj.uz_pred_mm-adj.uz_ref_mm
            np.testing.assert_allclose([row.nrmse_pct,row.nmae_pct],100*np.array([np.sqrt((err**2).mean()),np.abs(err).mean()])/scales["uz_range_mm"],rtol=1.e-11,atol=1.e-10)
            count+=2
            if task=="inverse":
                # The prediction export writes round-trippable float32 values.
                diff=ei.ei_pred_knm2.to_numpy(np.float32).astype(float)-ei.ei_ref_knm2
                lengths=ei.x1_m-ei.x0_m
                rmse=np.sqrt(np.average(diff**2,weights=lengths))
                mae=np.average(np.abs(diff),weights=lengths)
                reference = ei.ei_ref_knm2.to_numpy()
                reference_rms = np.sqrt(np.average(reference**2, weights=lengths))
                relative_rms = 100*np.sqrt(np.dot(lengths,diff**2)/np.dot(lengths,reference**2))
                np.testing.assert_allclose(
                    [row.ei_rmse_knm2, row.ei_reference_rms_knm2, row.ei_relative_rms_pct],
                    [rmse, reference_rms, relative_rms], rtol=1.e-11, atol=1.e-10)
                np.testing.assert_allclose([row.ei_nrmse_pct,row.ei_nmae_pct],100*np.array([rmse,mae])/scales["ei_range_knm2"],rtol=1.e-11,atol=1.e-10)
                count+=5
    print("Independent response and property metrics",count)
    print("Checked plotted SVG points",vector_checks(folder,p,m,points))
    print("Checked scores and point entries in 20 atlas detail sheets",check_pdf(folder,m,s,points))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path);ap.add_argument("figures",type=Path)
    args=ap.parse_args();main(args.data,args.figures)
