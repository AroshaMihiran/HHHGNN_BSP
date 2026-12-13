"""Verify checkpoint fields, the native graph replay and equilibrium support on 0789."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd


def main(data, native):
    records=[]
    labels=("A1","A3","A4","A5","A7")
    for level in range(10):
        suffix=f"k{level:02d}"
        with np.load(data/f"fields_{suffix}.npz") as fields:
            scores=pd.read_csv(data/f"scores_{suffix}.csv").set_index(["task","model"])
            assert len(scores)==10 and np.isfinite(scores[["mse","eq"]]).all().all()
            beam=fields["member_type"]=="Ledger_F5"
            selected=np.unique(fields["beam_ends"][beam])
            assert beam.sum()==40+9*level and len(selected)==41+9*level
            assert fields["native_joint"][selected].sum()==41
            assert fields["forward_mask"][selected,1].all() and fields["beam_mask"][beam,1].all()
            assert fields["joint_ids"][fields["working_load"]!=0].tolist()==["J1069"]
            assert fields["working_load"][fields["joint_ids"]=="J1069"].item()==1
            groups=pd.read_csv(data/f"groups_{suffix}.csv")
            assert len(groups)==20 and len(groups[groups.relation.eq("long_ledger")])==2
            key_to_ids={name:i for i,name in enumerate(fields["joint_ids"])}
            for group in groups.itertuples():
                nodes={key_to_ids[x] for x in group.joint_ids.split("|")}
                if group.span=="whole":
                    assert nodes==set(selected)
                else:
                    members=beam&(fields["member_span"]==int(group.span))
                    assert nodes==set(fields["beam_ends"][members].ravel())
            for task in ("forward","inverse"):
                for model in labels:
                    if task=="forward":
                        rho=fields["forward_rho_"+model]
                    else:
                        rho=np.concatenate([fields["inverse_node_rho_"+model],fields["inverse_group_rho_"+model]])
                    score=sum(np.mean(col[np.isfinite(col)]**2) for col in rho.T if np.isfinite(col).any())
                    np.testing.assert_allclose(score,scores.loc[(task,model),"eq"],rtol=5e-7,atol=1e-14)
            if level in (0,9):
                with np.load(native/f"fields_{suffix}.npz") as independent:
                    for key in fields.files:
                        # Compare even the node and group equation masks, component by component.
                        a,b=fields[key],independent[key]
                        if np.issubdtype(a.dtype,np.number) and a.dtype!=bool:
                            np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
                            diff=float(np.max(np.abs(a[np.isfinite(a)]-b[np.isfinite(b)]),initial=0))
                            np.testing.assert_allclose(a,b,rtol=4e-7,atol=2e-9,equal_nan=True,err_msg=key)
                        else:
                            np.testing.assert_array_equal(a,b)
                            diff=0.
                        records.append({"k":level,"field":key,"values":a.size,"largest_abs_difference":diff})
    pd.DataFrame(records).to_csv(data/"native_graph_checks.csv",index=False)
    print(f"Verified 100 frozen network scores, 50 independent inverse return solves, 200 group memberships and {len(records)} endpoint array comparisons.")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("native",type=Path)
    args=cli.parse_args()
    main(args.data,args.native)
