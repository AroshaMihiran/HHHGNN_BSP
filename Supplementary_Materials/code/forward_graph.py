"""Forward graph definitions extracted from the registered training notebook (variant B)."""

import hashlib, json, math, re
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


TARGET_CASE   = "COMBO_SW_IL_WL"

TGT      = ["U1", "U3", "R2"]

TGT_COL  = {"U1": "Disp_U1_m", "U3": "Disp_U3_m", "R2": "Rot_R2_rad"}

TGT_SC   = {"U1": 1e3,         "U3": 1e3,         "R2": 1e3}

TYPE_EMB_DIM = 16

COUPLING_ETA_MAX = 1e-3

MEMBER_LENGTH_TOL = 1e-8

LINK_PENALTY = 1.0e10

FAMILIES  = ["base", "link", "bay", "long"]

FAM_IDX   = {f: i for i, f in enumerate(FAMILIES)}

EDGE_TYPES = ["stand", "ledger", "transom", "bracing",
              "link",
              "bay_stand", "bay_ledger", "bay_bracing",
              "long_stand", "long_ledger", "long_bracing"]

FAM_OF = {"stand": "base", "ledger": "base", "transom": "base", "bracing": "base",
          "link": "link",
          "bay_stand": "bay", "bay_ledger": "bay", "bay_bracing": "bay",
          "long_stand": "long", "long_ledger": "long", "long_bracing": "long"}

TYPE_ID  = {t: i for i, t in enumerate(EDGE_TYPES)}

F_BASE, F_LINK = 14, 12

HAS_ATTR  = {t: FAM_OF[t] in ("base", "link") for t in EDGE_TYPES}

F_OF_TYPE = {t: (F_LINK if FAM_OF[t] == "link" else
                 F_BASE if FAM_OF[t] == "base" else 0) for t in EDGE_TYPES}

F_MAX     = max(F_OF_TYPE.values())

BEAM_COLS = ["c_x", "c_y", "c_z", "L", "D", "t", "E", "A", "Iy", "rho",
             "EA_L", "EI_L", "EI_L2", "EI_L3"]

F_BEAM    = len(BEAM_COLS)

LINK_COLS = ([f"log1p_K{d}" for d in ("Ux", "Uy", "Uz", "Rx", "Ry", "Rz")]
             + [f"rigid_K{d}" for d in ("Ux", "Uy", "Uz", "Rx", "Ry", "Rz")])

D_ATT     = 16

LINK_DOF_COLS = ["KUx_kN_per_m", "KUy_kN_per_m", "KUz_kN_per_m",
                 "KRx_kNm_per_rad", "KRy_kNm_per_rad", "KRz_kNm_per_rad"]

CONN_FAMILIES = ["stand", "ledger", "link", "transom", "bracing"]

NODE_TYPES = ["standard-base", "standard-ledger", "stand-joint",
              "standard-ledger-offset", "transom-ledger", "transom-ledger-offset",
              "ledger-joint", "bracing-corner-offset", "bracing-joint",
              "bracing-bracing-offset", "bracing-base-offset"]

NODE_FEATS = (["X", "Y", "Z"] + ["r_Ux", "r_Uy", "r_Uz"]
              + ["load_sw", "load_wl", "load_il"])

OFFSET_TYPES = {"standard-ledger-offset", "ledger-joint", "transom-ledger",
                "transom-ledger-offset", "bracing-corner-offset",
                "bracing-bracing-offset", "bracing-base-offset"}

GROUND_TOL = 1e-6

VARIANT = "B"

DROP_RULES_B = {                       # joint type -> DOFs NOT predicted
    "transom-ledger-offset": ["U1", "U3", "R2"],   # every DOF -> node unsupervised
    "transom-ledger":        ["U1"],
    "ledger-joint":          ["U1"],
}

DROP_RULES = DROP_RULES_B if VARIANT == "B" else {}

SCHEMA_ID = hashlib.md5(json.dumps(dict(
    node=NODE_FEATS, edge=EDGE_TYPES, f=F_OF_TYPE, tgt=TGT, case=TARGET_CASE,
    extra=['is_offset', 'is_ground', 'conn_type', 'joint_id', 'n_hedges',
           'hyperedge_family', 'edge_index', 'edge_hedge', 'edge_is_link',
           'group_index', 'n_groups'],
    beam=BEAM_COLS, link=LINK_COLS, d_att=D_ATT, has_attr=HAS_ATTR,
    member_tol=MEMBER_LENGTH_TOL, coupling_eta=COUPLING_ETA_MAX,
    type_emb=TYPE_EMB_DIM, link_penalty=LINK_PENALTY),
    sort_keys=True).encode()).hexdigest()[:8]

def member_family(mt):
    mt = str(mt)
    if mt.startswith("Standard"): return "stand"
    if mt.startswith("Ledger"):   return "ledger"
    if mt == "Transom":           return "transom"
    if mt == "Bracing":           return "bracing"
    return None

def _member_geometry(row, jc):
    """Validate a physical beam. Failure rejects the whole layout upstream.

    This check deliberately does not apply to Link.csv: a connection may join
    distinct FEM nodes at coincident coordinates and still be physically valid.
    """
    a, b = jc.loc[row.Start_Joint_ID], jc.loc[row.End_Joint_ID]
    d = np.array([b.X-a.X, b.Y-a.Y, b.Z-a.Z], dtype=float)
    L = float(np.linalg.norm(d))
    D = float(row.Diameter_mm)/1e3
    t = float(row.Thickness_mm)/1e3
    vals = np.r_[d, L, D, t, float(row.Elastic_Modulus_MPa),
                 float(row.Density_kN_per_m3)]
    if not np.isfinite(vals).all():
        raise ValueError(f"member {row.Member_ID}: non-finite geometry/material")
    if L <= MEMBER_LENGTH_TOL:
        raise ValueError(f"member {row.Member_ID}: length {L:g} <= {MEMBER_LENGTH_TOL:g}")
    if D <= 0 or not (0 < t < D/2):
        raise ValueError(f"member {row.Member_ID}: require D>0 and 0<t<D/2; D={D:g}, t={t:g}")
    return d, L, D, t

def beam_vec(row, jc):
    """The 14-column physical beam feature schema.

        [c_x, c_y, c_z, L, D, t, E, A, Iy, rho, EA/L, EI/L, EI/L^2, EI/L^3]

    Only bracing retains signed direction: a brace's sign distinguishes its
    diagonal sense, while standards, ledgers and transoms must be invariant to
    the arbitrary start/end ordering in the CSV.

    The feature vector excludes member counts, Iz, G, Poisson, J and
    torsional terms. The physics loss obtains the properties required for
    equilibrium assembly independently from Member.csv.
    """
    d, L, D, t = _member_geometry(row, jc)
    direction = d/L
    if member_family(row.Member_Type) != "bracing":
        direction = np.abs(direction)
    E = float(row.Elastic_Modulus_MPa)*1e3
    ro, ri = D/2, D/2-t
    A = np.pi*(ro**2-ri**2); I = np.pi/4*(ro**4-ri**4)
    v = np.array([*direction, L, D, t, E, A, I, float(row.Density_kN_per_m3),
                  E*A/L, E*I/L, E*I/L**2, E*I/L**3], dtype=float)
    assert v.size == F_BEAM, f"beam_vec width {v.size} != {F_BEAM}"
    return v

def link_vec(row):
    """Twelve link features: six effective stiffnesses plus six rigid flags.

    Solver sentinel K<=0 means rigid. It is represented both by the same
    finite penalty stiffness used by the physics equations and by a categorical
    flag. log1p controls the dynamic range without erasing rigidity.
    """
    raw = np.array([float(row[c]) for c in LINK_DOF_COLS], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("link contains non-finite stiffness")
    rigid = raw <= 0
    effective = np.where(rigid, LINK_PENALTY, raw)
    return np.r_[np.log1p(effective), rigid.astype(float)]

def build_nodes(j, res, m, lk, case=TARGET_CASE):
    """Node features and finite supervised targets for one complete layout."""
    J = j.copy()
    is_ground = (J.Z.abs() < GROUND_TOL).values
    J["r_Ux"] = np.where(is_ground, 1.0, J.restrain_U1.astype(float))
    J["r_Uy"] = np.where(is_ground, 1.0, J.restrain_U2.astype(float))
    J["r_Uz"] = np.where(is_ground, 1.0, J.restrain_U3.astype(float))
    J["load_sw"] = J.self_weight_kN.astype(float)
    J["load_wl"] = J.working_load_kN.astype(float)
    J["load_il"] = J.impact_load_kN.astype(float)
    jp = {k: i for i, k in enumerate(J.Joint_ID)}
    inc = {f: np.zeros(len(J), bool) for f in CONN_FAMILIES}
    for _, mm in m.iterrows():
        f = member_family(mm.Member_Type)
        if f is None: continue
        for t in (mm.Start_Joint_ID, mm.End_Joint_ID):
            if t in jp: inc[f][jp[t]] = True
    for _, link in lk.iterrows():
        for t in (link.Original_Joint_ID, link.Offset_Joint_ID):
            if t in jp: inc["link"][jp[t]] = True


    for f in CONN_FAMILIES: J[f"c_{f}"] = inc[f].astype(float)
    unknown = sorted(set(J.Connection_Type) - set(NODE_TYPES))
    assert not unknown, f"Connection_Type not in NODE_TYPES: {unknown}"
    for t in NODE_TYPES: J[f"t_{t}"] = (J.Connection_Type == t).astype(float)
    assert not any(c.startswith(("c_", "t_")) for c in NODE_FEATS), (
        "c_*/t_* must not be in NODE_FEATS (spec 4.4)")
    r = res[res.Load_Case == case].set_index("Joint_ID")
    missing = sorted(set(J.Joint_ID)-set(r.index))
    if missing:
        raise ValueError(f"{case}: {len(missing)} joints have no FEM target")
    for k in TGT:
        J[k] = J.Joint_ID.map(r[TGT_COL[k]]).astype(float)*TGT_SC[k]
    if not np.isfinite(J[NODE_FEATS + TGT].values.astype(float)).all():
        raise ValueError("non-finite node feature or FEM target")
    J["is_offset"] = J.Connection_Type.isin(OFFSET_TYPES).values
    J["is_ground"] = is_ground
    return J

def build_hyperedges(j, m, lk):
    """Four families.
       base : one hyperedge per MEMBER (stand / ledger / transom / bracing)
       link : one per Link.csv row - NOT part of base, its features are six
              stiffnesses and share nothing with a member's geometry
       bay  : stand   -> one standard between two adjacent levels
              ledger  -> one span between two standard-ledger-offsets
              bracing -> ONE HALF diagonal: crossing -> corner
       long : stand   -> a whole standard, MASTERS ONLY (no offsets)
              ledger  -> the whole run at one level
              bracing -> a whole diagonal
    Bracing groupings include Segment_Column so multiple diagonals stay
    separate. Ledger members only ever touch the 1 mm line, so
    transom-ledger-offset (on the 2 mm transom line) is naturally excluded."""
    jc = j.set_index("Joint_ID"); jp = {k: i for i, k in enumerate(j.Joint_ID)}
    H, cache = [], {}
    _rev = {}          # Descriptor lookup for aggregate member metadata

    def add_aggregate(nodes, etype, member_vecs, member_ids=None):

        nodes = list(dict.fromkeys(nodes))
        if len(member_vecs) < 2 or len(nodes) < 3:
            return


        if member_ids is None:
            member_ids = [_rev.get(np.asarray(v, float).tobytes())
                          for v in member_vecs]


        P = jc.loc[nodes, ["X", "Y", "Z"]].values.astype(float)
        d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        if float(np.sqrt(d2.max())) <= MEMBER_LENGTH_TOL:
            return
        H.append(dict(nodes=[jp[t] for t in nodes], etype=etype,
                      fam=FAM_OF[etype], has_attr=False,
                      members=[q for q in member_ids if q is not None],
                      attr=np.zeros(0, dtype=float)))

    for _, mm in m.iterrows():                                   # BASE
        f = member_family(mm.Member_Type)
        if f is None: continue
        fv = beam_vec(mm, jc); cache[mm.Member_ID] = fv
        _rev[np.asarray(fv, float).tobytes()] = mm.Member_ID
        H.append(dict(nodes=[jp[mm.Start_Joint_ID], jp[mm.End_Joint_ID]],
                      etype=f, attr=fv))

    for _, L in lk.iterrows():                                   # LINK
        if L.Original_Joint_ID not in jp or L.Offset_Joint_ID not in jp: continue
        H.append(dict(nodes=[jp[L.Original_Joint_ID], jp[L.Offset_Joint_ID]],
                      etype="link", attr=link_vec(L)))

    std = m[m.Member_Type.str.startswith("Standard")]
    led = m[m.Member_Type.str.startswith("Ledger")]
    brc = m[m.Member_Type == "Bracing"]

    for (col, lev), d in std.groupby(["Segment_Column", "Segment_Level"]):   # BAY stand
        jts = sorted(set(d.Start_Joint_ID)|set(d.End_Joint_ID), key=lambda t: jc.loc[t,"Z"])
        add_aggregate(jts, "bay_stand", [cache[r.Member_ID] for _, r in d.iterrows()])

    for lev, d in led.groupby("Segment_Level"):                              # BAY ledger
        jts = sorted(set(d.Start_Joint_ID)|set(d.End_Joint_ID), key=lambda t: jc.loc[t,"X"])
        bnd = [i for i, t in enumerate(jts)
               if jc.loc[t,"Connection_Type"] == "standard-ledger-offset"]
        for a, b in zip(bnd[:-1], bnd[1:]):
            span = jts[a:b+1]; ss = set(span)
            mem = [cache[r.Member_ID] for _, r in d.iterrows()
                   if r.Start_Joint_ID in ss and r.End_Joint_ID in ss]
            if mem: add_aggregate(span, "bay_ledger", mem)

    for (col, half), d in brc.groupby(["Segment_Column", "Segment_Level"]):  # BAY bracing
        jts = sorted(set(d.Start_Joint_ID)|set(d.End_Joint_ID),
                     key=lambda t: (jc.loc[t,"Z"], jc.loc[t,"X"]))
        add_aggregate(jts, "bay_bracing", [cache[r.Member_ID] for _, r in d.iterrows()])

    off = set(lk.Offset_Joint_ID)
    for col, d in std.groupby("Segment_Column"):                             # LONG stand
        jts = sorted({t for t in set(d.Start_Joint_ID)|set(d.End_Joint_ID) if t not in off},
                     key=lambda t: jc.loc[t,"Z"])
        add_aggregate(jts, "long_stand", [cache[r.Member_ID] for _, r in d.iterrows()])

    for lev, d in led.groupby("Segment_Level"):                              # LONG ledger
        jts = sorted(set(d.Start_Joint_ID)|set(d.End_Joint_ID), key=lambda t: jc.loc[t,"X"])
        add_aggregate(jts, "long_ledger", [cache[r.Member_ID] for _, r in d.iterrows()])

    for col, d in brc.groupby("Segment_Column"):                             # LONG bracing
        jts = sorted(set(d.Start_Joint_ID)|set(d.End_Joint_ID),
                     key=lambda t: (jc.loc[t,"Z"], jc.loc[t,"X"]))
        add_aggregate(jts, "long_bracing", [cache[r.Member_ID] for _, r in d.iterrows()])
    return H

class ScaffoldData(Data):
    """Data subclass that batches hyperedge_index CORRECTLY.

    PyG's default __inc__ returns num_nodes for ANY key containing "index", so
    both rows of hyperedge_index get shifted by the node count when graphs are
    batched. Row 1 indexes HYPEREDGES, not nodes, so it must be shifted by the
    hyperedge count instead. Without this override, batch_size > 1 silently
    aliases one graph's hyperedges onto another's - e.g. two 736-node /
    974-hyperedge graphs give graph 1 the ids 736..1720, overlapping 238 of
    graph 0's, while attr rows 1721.. are never read. No error, just wrong
    message passing. (This is a straight port of v7's ScaffoldData, which I
    dropped by mistake when rewriting.)"""
    def __inc__(self, key, value, *args, **kwargs):

        if key == "hyperedge_index":
            return torch.tensor([[self.num_nodes], [self.n_hedges]])
        if key == "group_index":
            return torch.tensor([[self.num_nodes], [self.n_groups]])


        if key == "edge_hedge":
            return self.n_hedges

        return super().__inc__(key, value, *args, **kwargs)

def to_data(J, H, tag):
    """PyG Data carrying every representation A1..A7 need, from ONE build.

    hyperedge_attr is padded to F_MAX; each type reads only its own first
    F_OF_TYPE[t] columns and the padding is never touched.

    Also emitted (spec 10):
      hyperedge_family  explicit family id per hyperedge, so A6 can aggregate
                        by family without ever reading fine type
      edge_index        the ordinary two-node graph for A1/A2, BOTH directions
      edge_hedge        row index into hyperedge_attr for each ordinary edge
      edge_is_link      beam/link schema flag, so the right encoder is used
      group_index       bay/long node-group incidences for A2's fixed pooling

    edge_hedge is an INDEX, not a copy of the attributes. Section 4 normalizes
    hyperedge_attr in place. Referencing those rows ensures that graph and
    hypergraph models use the same normalized physical attributes.

    The ordinary graph is derived from the SAME base/link hyperedges A3 uses,
    which is what makes spec 25.4 - "A1 and A3 use the same physical
    connections" - true by construction instead of by inspection.
    """
    x = torch.tensor(J[NODE_FEATS].values, dtype=torch.float)
    y = torch.tensor(J[TGT].values, dtype=torch.float)
    ni, hi, et, ef, ha, at = [], [], [], [], [], []
    src, dst, ehe, eil = [], [], [], []
    gni, ggi = [], []
    n_groups = 0
    for g, h in enumerate(H):
        for n in h["nodes"]: ni.append(n); hi.append(g)
        et.append(TYPE_ID[h["etype"]])
        fam = FAM_OF[h["etype"]]
        ef.append(FAM_IDX[fam])
        ha.append(bool(HAS_ATTR[h["etype"]]))


        v = np.zeros(F_MAX); v[:len(h["attr"])] = h["attr"]; at.append(v)
        if fam in ("base", "link"):


            if len(h["nodes"]) != 2:
                raise ValueError(f"{h['etype']}: base/link must have exactly "
                                 f"2 nodes, got {len(h['nodes'])}")
            a, b = h["nodes"]
            src += [a, b]; dst += [b, a]
            ehe += [g, g]
            eil += [fam == "link"] * 2
        elif fam in ("bay", "long"):
            for n in h["nodes"]: gni.append(n); ggi.append(n_groups)
            n_groups += 1
    d = ScaffoldData(x=x, y=y,
                     hyperedge_index=torch.tensor([ni, hi], dtype=torch.long),
                     hyperedge_attr=torch.tensor(np.stack(at), dtype=torch.float),
                     hyperedge_type=torch.tensor(et, dtype=torch.long))
    d.hyperedge_family = torch.tensor(ef, dtype=torch.long)


    d.hyperedge_has_attr = torch.tensor(ha, dtype=torch.bool)
    d.edge_index   = torch.tensor([src, dst], dtype=torch.long)
    d.edge_hedge   = torch.tensor(ehe, dtype=torch.long)
    d.edge_is_link = torch.tensor(eil, dtype=torch.bool)
    d.group_index  = torch.tensor([gni, ggi], dtype=torch.long)
    d.n_groups     = n_groups    # used by __inc__ to offset group ids
    d.n_hedges = len(H)          # used by __inc__ to offset row 1 correctly
    d.is_offset = torch.tensor(J.is_offset.values, dtype=torch.bool)
    d.is_ground = torch.tensor(J.is_ground.values, dtype=torch.bool)
    d.conn_type = list(J.Connection_Type.values)
    d.joint_id  = list(J.Joint_ID.values)   # key for the results registry
    d.schema    = SCHEMA_ID                 # graph feature-schema identifier
    d.tag = tag
    return d
