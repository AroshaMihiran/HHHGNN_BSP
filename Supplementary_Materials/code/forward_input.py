"""Physical graph inputs and display reconstruction from the study inference code."""
import numpy as np
import pandas as pd
import torch
TARGET_CASE = "COMBO_SW_IL_WL"

def make_graph(defs, joints, members, links, tag="gui"):
    """Prediction graph in training row order, with placeholder targets."""
    dummy = pd.DataFrame({
        "Joint_ID": joints["Joint_ID"].values, "Load_Case": TARGET_CASE,
        "Disp_U1_m": 0.0, "Disp_U3_m": 0.0, "Rot_R2_rad": 0.0})
    J = defs.build_nodes(joints.copy(), dummy, members, links)
    g = defs.to_data(J, defs.build_hyperedges(joints, members, links), tag)
    g.conn_type = list(joints["Connection_Type"].astype(str))
    g.joint_id = list(joints["Joint_ID"])
    return g

def normalise_graph(graph, norm, defs):
    """The checkpoint's own scalers. Attribute-less rows are left alone."""
    d = graph.clone()
    d.x = (d.x - norm["xmu"]) / norm["xsd"]
    for t in defs.EDGE_TYPES:
        if not defs.HAS_ATTR[t]:


            continue
        mask = d.hyperedge_type == defs.TYPE_ID[t]
        if mask.any():
            F = int(defs.F_OF_TYPE[t])
            d.hyperedge_attr[mask, :F] = (
                d.hyperedge_attr[mask, :F] - norm["emu"][t]) / norm["esd"][t]
            d.hyperedge_attr[mask, F:] = 0.0
    return d

def prediction_mask(conn_types, drop_rules, targets=("U1", "U3", "R2")):
    """True where the network is SUPERVISED; everything else is reconstructed."""
    conn_types = list(map(str, conn_types))
    mask = np.ones((len(conn_types), len(targets)), dtype=bool)
    col = {n: i for i, n in enumerate(targets)}
    for i, kind in enumerate(conn_types):
        for t in drop_rules.get(kind, ()):
            mask[i, col[t]] = False
    return mask

def reconstruct(pred, joints, links, drop_rules, targets=("U1", "U3", "R2"),
                tag=""):
    """Fill the DROP_RULES entries: ledger-line U1, then the rigid-link copy.

    Dropped entries are set to NaN FIRST. The network emits a number for every
    (joint, DOF) including ones it was never supervised on; if a rule fails to
    fire, that unsupervised number would otherwise flow silently into the CSV,
    the metrics and the viewers. NaN makes the failure loud.

    ORDER MATTERS: a transom-ledger master needs its U1 interpolated before
    the copy propagates it to the offset.
    """
    out = np.asarray(pred, float).copy()
    ok = prediction_mask(joints["Connection_Type"], drop_rules, targets)
    out[~ok] = np.nan
    conn = list(joints["Connection_Type"].astype(str))
    ids = list(joints["Joint_ID"])
    X, Y, Z = (joints[c].to_numpy(float) for c in ("X", "Y", "Z"))

    slo = [q for q, c in enumerate(conn) if c == "standard-ledger-offset"]
    n_interp = 0
    for q, c in enumerate(conn):
        if c not in ("ledger-joint", "transom-ledger"):
            continue
        line = [t for t in slo if abs(Y[t]-Y[q]) < 1e-6 and abs(Z[t]-Z[q]) < 1e-6
                and np.isfinite(out[t, 0])]
        lft = [t for t in line if X[t] <= X[q] + 1e-9]
        rgt = [t for t in line if X[t] >= X[q] - 1e-9]
        take = list(dict.fromkeys(
            min(g, key=lambda t: abs(X[t]-X[q])) for g in (lft, rgt) if g))
        if take:
            out[q, 0] = float(np.mean([out[t, 0] for t in take])); n_interp += 1

    jl = {j: q for q, j in enumerate(ids)}
    n_copy, approx = 0, np.zeros(out.shape, bool)
    for _, L in links.iterrows():
        o, p = L.Original_Joint_ID, L.Offset_Joint_ID
        if o not in jl or p not in jl or conn[jl[p]] != "transom-ledger-offset":
            continue
        io, ip = jl[o], jl[p]
        if not np.isfinite(out[io]).all():
            raise RuntimeError(
                f"{tag}: master {o} ({conn[io]}) still holds {out[io]}; "
                f"ledger-line U1 must be reconstructed before the copy.")
        out[ip] = out[io]          # U1/U3 exact (rigid), R2 approximate (finite KRy)
        approx[ip, 2] = True
        n_copy += 1

    bad = ~np.isfinite(out)
    if bad.any():
        q0, c0 = np.argwhere(bad)[0]
        raise RuntimeError(
            f"{tag}: {int(bad.sum())} dropped entries were not reconstructed, "
            f"e.g. {ids[q0]} ({conn[q0]}) {targets[c0]}. Refusing to report a "
            f"raw unsupervised network output as a prediction.")
    return out, ok, approx, n_interp, n_copy
