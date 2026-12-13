"""inverse_data.py - inverse pipeline: inputs, labels, groups, batching, scalers.

Task: from reference geometry, measured
diameter D, restraints, link rigidity flags and measured U1/U3/R2 at every node,
predict  ln EA, ln EI  (in-plane members),  ln KUx, ln KUz, ln KRy  (stand-ledger,
bracing-corner, bracing-bracing links)  and the net nodal forces  Sx, Sz.

Nothing here reads a hidden quantity into a neural input. The hidden quantities
(E, t, rho, link stiffness, applied loads, reactions) are used ONLY to build the
label tensors and the physics-audit tensors, which are kept under separate names.

TENSOR CONTRACT  (N nodes, M hyperedges, B base members, J links, G groups)
  neural inputs
    x                 [N, 9]   X Y Z | r_Ux r_Uy r_Uz | u1 u3 r2   (raw until normalise())
    hyperedge_attr    [M, 9]   base rows: c_x c_y c_z L D | eps psi thI thJ
                               link rows: b_Ux..b_Rz (6 flags)  | dU1 dU3 dR2
                               bay/long rows: zeros, has_attr False
    hyperedge_index   [2, I]   node -> hyperedge incidences
    hyperedge_type / hyperedge_family / hyperedge_has_attr   [M]
    edge_index [2, 2(B+J)], edge_hedge [2(B+J)], edge_is_link      (A1 graph)
  relation bookkeeping
    beam_hedge [B]  beam_end [B, 2]  beam_inplane [B]  beam_L [B]  beam_R [B, 3, 3]
    link_hedge [J]  link_end [J, 2]  link_type_id [J]
  labels (raw physical until normalise())
    beam_y [B, 2]  ln EA (kN), ln EI (kN m2)        beam_mask [B, 2]  in-plane only
    link_y [J, 3]  ln KUx, ln KUz, ln KRy           link_mask [J, 3]  predicted & finite
    force_y [N, 2] Sx, Sz (kN)                       force_mask [N, 2]
  physics metadata (float64, never normalised)
    pos [N, 3] m    resp [N, 3] U1 m, U3 m, R2 rad    restraint [N, 3]
    group_id [N]    n_groups    node_row_valid [N, 3]  (Fx, Fz, My)
  identity
    joint_id, conn_type, member_id, link_id, link_type (lists), tag, schema
"""

from __future__ import annotations

import hashlib, json, math, re
import numpy as np, pandas as pd, torch
from torch_geometric.data import Data

# ─────────────────────────────────────────────────────────────────────────────
#  constants
# ─────────────────────────────────────────────────────────────────────────────
FAMILIES = ["base", "link", "bay", "long"]
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}
EDGE_TYPES = [
    "stand",
    "ledger",
    "transom",
    "bracing",
    "link",
    "bay_stand",
    "bay_ledger",
    "bay_bracing",
    "long_stand",
    "long_ledger",
    "long_bracing",
]
FAM_OF = {
    "stand": "base",
    "ledger": "base",
    "transom": "base",
    "bracing": "base",
    "link": "link",
    "bay_stand": "bay",
    "bay_ledger": "bay",
    "bay_bracing": "bay",
    "long_stand": "long",
    "long_ledger": "long",
    "long_bracing": "long",
}
TYPE_ID = {t: i for i, t in enumerate(EDGE_TYPES)}
HAS_ATTR = {t: FAM_OF[t] in ("base", "link") for t in EDGE_TYPES}

NODE_FEATS = ["X", "Y", "Z", "r_Ux", "r_Uy", "r_Uz", "u1", "u3", "r2"]
NODE_RESP_DIMS = [6, 7, 8]  # asinh-scaled then z-scored
NODE_COORD_DIMS = [0, 1, 2]  # z-scored
NODE_FLAG_DIMS = [3, 4, 5]  # untouched
BEAM_COLS = ["c_x", "c_y", "c_z", "L", "D", "eps", "psi", "thI", "thJ"]
BEAM_DIR_DIMS, BEAM_GEO_DIMS, BEAM_DEF_DIMS = [0, 1, 2], [3, 4], [5, 6, 7, 8]
LINK_COLS = ["b_Ux", "b_Uy", "b_Uz", "b_Rx", "b_Ry", "b_Rz", "dU1", "dU3", "dR2"]
LINK_FLAG_DIMS, LINK_DEF_DIMS = [0, 1, 2, 3, 4, 5], [6, 7, 8]
F_ATTR = 9
assert len(BEAM_COLS) == len(LINK_COLS) == F_ATTR

BEAM_TGT = ["lnEA", "lnEI"]
LINK_TGT = ["lnKUx", "lnKUz", "lnKRy"]
FORCE_TGT = ["Sx", "Sz"]
LINK_DOF_COLS = [
    "KUx_kN_per_m",
    "KUy_kN_per_m",
    "KUz_kN_per_m",
    "KRx_kNm_per_rad",
    "KRy_kNm_per_rad",
    "KRz_kNm_per_rad",
]
LINK_TGT_DOF = [0, 2, 4]  # KUx, KUz, KRy in the 6-vector
LINK_TYPES = ["stand-ledger", "transom-ledger", "bracing-corner", "bracing-bracing"]
LINK_TYPE_ID = {t: i for i, t in enumerate(LINK_TYPES)}
PREDICTED_LINK_TYPES = ("stand-ledger", "bracing-corner", "bracing-bracing")
# row q (Fx, Fz, My) -> observed response column (U1, U3, R2) and link 3-vector index
ROW_RESP = [0, 1, 2]
NODE_TYPES = [
    "standard-base",
    "standard-ledger",
    "stand-joint",
    "standard-ledger-offset",
    "transom-ledger",
    "transom-ledger-offset",
    "ledger-joint",
    "bracing-corner-offset",
    "bracing-joint",
    "bracing-bracing-offset",
    "bracing-base-offset",
]
GROUND_TOL = 1e-6
PLANE_TOL = 1e-6
MEMBER_LENGTH_TOL = 1e-8

SCHEMA_ID = hashlib.md5(
    json.dumps(
        dict(
            node=NODE_FEATS,
            beam=BEAM_COLS,
            link=LINK_COLS,
            edge=EDGE_TYPES,
            beam_tgt=BEAM_TGT,
            link_tgt=LINK_TGT,
            force_tgt=FORCE_TGT,
            pred_links=PREDICTED_LINK_TYPES,
            link_types=LINK_TYPES,
            geo_fp="grid_joints_1e-4",
            member_end_order="canonical_ZXY",
            horizontal_rule="case_factor",
            version="inverse_v2.4",
        ),
        sort_keys=True,
    ).encode()
).hexdigest()[:8]

# Joint types that belong to the FIXED part of a generated layout. The generator
# (generate_multi_load) keeps standard / ledger / transom positions for all ten
# cases of one layout and re-rolls bracing topology, putlogs, sections, loads
# and links - so bracing joints come and go, and joint IDs are rebuilt. Two
# folders with the same grid-joint coordinates are the SAME geometry whatever
# their names say.
GRID_JOINT_TYPES = (
    "standard-base",
    "standard-ledger",
    "stand-joint",
    "standard-ledger-offset",
    "transom-ledger",
    "transom-ledger-offset",
    "ledger-joint",
)
GEO_ROUND = 4  # decimals (m) when hashing coordinates


def geometry_fingerprint(j):
    """Content key of a layout's fixed geometry: md5 of the sorted, rounded (X, Y, Z)
    of its grid joints. Independent of folder name, joint IDs, bracing, putlogs,
    sections, loads and links."""
    g = j[j.Connection_Type.isin(GRID_JOINT_TYPES)][["X", "Y", "Z"]].to_numpy(float)
    if len(g) == 0:
        g = j[["X", "Y", "Z"]].to_numpy(float)
    g = np.round(g, GEO_ROUND)
    g = g[np.lexsort((g[:, 2], g[:, 1], g[:, 0]))]
    return hashlib.md5(g.tobytes()).hexdigest()[:12]


def member_family(mt):
    mt = str(mt)
    if mt.startswith("Standard"):
        return "stand"
    if mt.startswith("Ledger"):
        return "ledger"
    if mt == "Transom":
        return "transom"
    if mt == "Bracing":
        return "bracing"
    return None


def geometry_key(tag):
    """layout_0964_lc3 -> layout_0964 (a tag without _lcN is its own geometry)."""
    m = re.match(r"^(.*?)_lc\d+$", str(tag))
    return m.group(1) if m else str(tag)


# ─────────────────────────────────────────────────────────────────────────────
#  local axes - the solver's convention (ETABS default, angle 0)
# ─────────────────────────────────────────────────────────────────────────────
def local_axes(p1, p2):
    """R rows = e1 (I->J), e2 (up-projection, or +X for a vertical member), e3 = e1 x e2."""
    v = np.asarray(p2, float) - np.asarray(p1, float)
    L = float(np.linalg.norm(v))
    if L < 1e-12:
        raise ValueError("zero-length member")
    e1 = v / L
    if abs(e1[2]) > 0.9999:
        e2 = np.array([1.0, 0.0, 0.0])
        e2 = e2 - np.dot(e2, e1) * e1
    else:
        z = np.array([0.0, 0.0, 1.0])
        e2 = z - np.dot(z, e1) * e1
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.vstack([e1, e2, e3]), L


# ─────────────────────────────────────────────────────────────────────────────
#  effective restraints and net forces  (solver rules)
# ─────────────────────────────────────────────────────────────────────────────
def effective_restraints(J):
    """Ground (|Z|<tol) and bracing-base-offset: all three translations. Putlogs:
    their own flags (default U2 restrained). No rotational restraints exist."""
    z0 = (J.Z.abs() < GROUND_TOL) | (J.Connection_Type == "bracing-base-offset")
    put = J.get("has_putlog", pd.Series(0, index=J.index)).fillna(0).astype(int) == 1
    r = np.zeros((len(J), 3), float)
    r[z0.values] = 1.0
    for k, col, dflt in ((0, "restrain_U1", 0), (1, "restrain_U2", 1), (2, "restrain_U3", 0)):
        v = J[col].fillna(dflt).astype(int).values if col in J.columns else np.full(len(J), dflt)
        r[put.values & (v == 1), k] = 1.0
    return r


def case_factors(case, combos, load_cases):
    if case in combos:
        return dict(combos[case])
    if case in load_cases:
        return {case: 1.0}
    raise KeyError(f"unknown load case {case}")


LOAD_COLS = {
    "SELF_WEIGHT": "self_weight_kN",
    "WORKING_LOAD": "working_load_kN",
    "IMPACT_LOAD": "impact_load_kN",
    "WIND_LOAD": "wind_load_kN",
}
LOAD_DIRS = {
    "SELF_WEIGHT": (0.0, 0.0, -1.0),
    "WORKING_LOAD": (0.0, 0.0, -1.0),
    "IMPACT_LOAD": (0.0, 0.0, -1.0),
    "WIND_LOAD": (1.0, 0.0, 0.0),
}
COMBOS = {
    "COMBO_SW": {"SELF_WEIGHT": 1.0},
    "COMBO_SW_IL": {"SELF_WEIGHT": 1.0, "IMPACT_LOAD": 1.0},
    "COMBO_SW_WL": {"SELF_WEIGHT": 1.0, "WORKING_LOAD": 1.0},
    "COMBO_SW_WiL": {"SELF_WEIGHT": 1.0, "WIND_LOAD": 1.0},
    "COMBO_SW_IL_WL": {"SELF_WEIGHT": 1.0, "IMPACT_LOAD": 1.0, "WORKING_LOAD": 1.0},
    "COMBO_SW_IL_WiL": {"SELF_WEIGHT": 1.0, "IMPACT_LOAD": 1.0, "WIND_LOAD": 1.0},
    "COMBO_SW_WL_WiL": {"SELF_WEIGHT": 1.0, "WORKING_LOAD": 1.0, "WIND_LOAD": 1.0},
    "COMBO_SW_IL_WL_WiL": {
        "SELF_WEIGHT": 1.0,
        "IMPACT_LOAD": 1.0,
        "WORKING_LOAD": 1.0,
        "WIND_LOAD": 1.0,
    },
}


def validate_training_loads(J, case):
    """Require finite numeric values for every ACTIVE load column of ``case``.

    Returns ordered ``(load_case, factor, values)`` terms without changing J.
    Cached training graphs must also call this on their raw coordinate CSV;
    otherwise a graph built by an older permissive loader can hide missing
    labels. Deployment may explicitly supply placeholders before graph building,
    provided its exported truth-availability flags remain false.
    """
    terms = []
    for c, f in case_factors(case, COMBOS, list(LOAD_COLS)).items():
        if f == 0:
            continue
        col = LOAD_COLS[c]
        if col not in J.columns:
            raise ValueError(f"{case}: missing required active-load column {col!r} ({c})")
        series = J[col]
        try:
            # Use the original float conversion so valid numeric inputs retain
            # exactly the same labels, scalers and checkpoint compatibility.
            values = series.astype(float).to_numpy()
            bad = np.flatnonzero(~np.isfinite(values)).tolist()
        except (TypeError, ValueError, OverflowError):
            bad = []
            for i, value in enumerate(series):
                try:
                    if not math.isfinite(float(value)):
                        bad.append(i)
                except (TypeError, ValueError, OverflowError):
                    bad.append(i)
            if not bad:
                raise ValueError(
                    f"{case}: active-load column {col!r} ({c}) cannot be converted to numeric values"
                ) from None
        if bad:
            details = []
            for i in bad[:3]:
                joint = f"Joint_ID={J['Joint_ID'].iloc[i]!r}, " if "Joint_ID" in J.columns else ""
                details.append(f"{joint}row {i + 1}, value={series.iloc[i]!r}")
            raise ValueError(
                f"{case}: active-load column {col!r} ({c}) requires finite numeric values; "
                + "; ".join(details)
                + (f"; {len(bad)} invalid rows total" if len(bad) > 3 else "")
            )
        terms.append((c, f, values))
    return terms


def applied_loads(J, case):
    """[N, 3] applied nodal force (kN, signed, global) for the case, from the load
    columns and the solver's case factors / directions. TRAINING ONLY (labels)."""
    F = np.zeros((len(J), 3))
    for c, f, values in validate_training_loads(J, case):
        F += f * np.outer(values, LOAD_DIRS[c])
    return F


# ─────────────────────────────────────────────────────────────────────────────
#  one layout -> InverseScaffoldData
# ─────────────────────────────────────────────────────────────────────────────
class InverseScaffoldData(Data):
    """Batching rules for every index space in the contract."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "hyperedge_index":
            return torch.tensor([[self.num_nodes], [self.n_hedges]])
        if key in ("edge_hedge", "beam_hedge", "link_hedge"):
            return self.n_hedges
        if key in ("beam_end", "link_end"):
            return self.num_nodes
        if key == "group_id":
            return self.n_groups
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("hyperedge_index", "edge_index"):
            return -1
        return 0


def _union_find(n, pairs):
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    root = np.array([find(i) for i in range(n)])
    _, gid = np.unique(root, return_inverse=True)
    return gid


def canonical_ends(pa, pb):
    """True when the member should be reversed so that end I is the lower (Z, then X, then Y) end.
    Makes direction and deformation features independent of the CSV start/end order."""
    ka = (round(pa[2], 6), round(pa[0], 6), round(pa[1], 6))
    kb = (round(pb[2], 6), round(pb[0], 6), round(pb[1], 6))
    return kb < ka


def build_layout(j, m, lk, res, case, tag, use_D=True, source_fp=""):
    """Build one InverseScaffoldData. Raises on any inconsistency.

    source_fp: an optional content stamp of the source files (stored as d.source_fp so a
    cache can be checked against the files it was built from).

    use_D=False is the no-D ablation: the diameter column of the beam inputs is
    written as 0 (the member still has its D in beam_D for baselines and metrics,
    which are label-side; the network never sees it)."""
    J = j.reset_index(drop=True).copy()
    if not J.Joint_ID.is_unique:
        raise ValueError("Joint_ID not unique")
    if not m.Member_ID.is_unique:
        raise ValueError("Member_ID not unique")
    if len(lk) and not lk.Link_ID.is_unique:
        raise ValueError("Link_ID not unique")
    unknown = sorted(set(J.Connection_Type) - set(NODE_TYPES))
    if unknown:
        raise ValueError(f"Connection_Type not in NODE_TYPES: {unknown}")
    N = len(J)
    jp = {k: i for i, k in enumerate(J.Joint_ID)}
    pos = J[["X", "Y", "Z"]].to_numpy(float)
    if not np.isfinite(pos).all():
        raise ValueError("non-finite joint coordinate")

    # ---- observed response (inputs) and labels from the result file ----------
    r = res[res.Load_Case == case]
    if r.Joint_ID.duplicated().any():
        raise ValueError(f"{case}: duplicate result rows")
    r = r.set_index("Joint_ID")
    missing = sorted(set(J.Joint_ID) - set(r.index))
    if missing:
        raise ValueError(f"{case}: {len(missing)} joints without a result row")
    r = r.loc[J.Joint_ID]
    resp = r[["Disp_U1_m", "Disp_U3_m", "Rot_R2_rad"]].to_numpy(float)
    if not np.isfinite(resp).all():
        raise ValueError("non-finite response")
    restr = effective_restraints(J)
    Fapp = applied_loads(J, case)
    react = r[["React_F1_kN", "React_F2_kN", "React_F3_kN"]].to_numpy(float)
    if not np.isfinite(Fapp).all():
        raise ValueError("non-finite applied load column")
    if not np.isfinite(react).all():
        raise ValueError("non-finite reaction in the result file")
    S = Fapp + react  # net external nodal force
    force_y = S[:, [0, 2]]
    if not np.isfinite(force_y).all():
        raise ValueError("non-finite net force label")
    # Horizontal mode comes from the CASE DEFINITION (a wind factor in the combination), never from the
    # load values: at deployment the load columns are absent, and "no wind column" must not silently
    # turn into "Sx = 0 at every free node". In a gravity-only case Sx is a known zero where Ux is free.
    has_hor = any(
        c == "WIND_LOAD" and f != 0 for c, f in case_factors(case, COMBOS, list(LOAD_COLS)).items()
    )
    force_mask = np.ones((N, 2), bool)
    if not has_hor:
        force_mask[:, 0] = restr[:, 0] > 0.5

    # ---- node features ----------------------------------------------------------
    x = np.c_[pos, restr, resp]
    assert x.shape[1] == len(NODE_FEATS)

    # ---- base members ------------------------------------------------------------
    H = []
    beam_rows = []
    cache_ids = {}
    for _, mm in m.iterrows():
        fam = member_family(mm.Member_Type)
        if fam is None:
            raise ValueError(f"member {mm.Member_ID}: unknown type {mm.Member_Type}")
        if mm.Start_Joint_ID not in jp or mm.End_Joint_ID not in jp:
            raise ValueError(f"member {mm.Member_ID}: endpoint not in joint file")
        a, b = jp[mm.Start_Joint_ID], jp[mm.End_Joint_ID]
        if canonical_ends(pos[a], pos[b]):
            a, b = b, a  # end I = lower (Z, X, Y) end, whatever the CSV order
        R, L = local_axes(pos[a], pos[b])
        if L <= MEMBER_LENGTH_TOL:
            raise ValueError(f"member {mm.Member_ID}: zero length")
        D = float(mm.Diameter_mm) / 1e3
        t = float(mm.Thickness_mm) / 1e3
        E = float(mm.Elastic_Modulus_MPa) * 1e3
        if not (np.isfinite(D) and np.isfinite(t) and np.isfinite(E) and E > 0):
            raise ValueError(f"member {mm.Member_ID}: non-finite or non-positive D, t or E")
        if not (D > 0 and 0 < t < D / 2):
            raise ValueError(f"member {mm.Member_ID}: D={D}, t={t}")
        d_in = D - 2 * t
        A = math.pi / 4 * (D**2 - d_in**2)
        I = math.pi / 64 * (D**4 - d_in**4)
        inplane = abs(pos[a, 1] - pos[b, 1]) < PLANE_TOL
        direction = R[0] if fam == "bracing" else np.abs(R[0])
        # deformation features from MEASURED responses only
        du = resp[b] - resp[a]  # [dU1, dU3, dR2]
        if inplane:
            e1 = np.array([R[0][0], R[0][2]])
            e2 = np.array([R[1][0], R[1][2]])  # in the X-Z plane
            d2 = np.array([du[0], du[1]])
            eps = float(d2 @ e1) / L
            psi = float(d2 @ e2) / L
            sgn = float(np.sign(R[2][1])) if abs(R[2][1]) > 0.5 else 1.0  # e3 = +-Y
            thI = sgn * resp[a, 2] - psi
            thJ = sgn * resp[b, 2] - psi
            defo = [eps, psi, thI, thJ]
        else:
            defo = [du[0] / L, du[1] / L, du[2], 0.0]
        attr = np.r_[direction, L, (D if use_D else 0.0), defo]
        if not np.isfinite(attr).all():
            raise ValueError(f"member {mm.Member_ID}: non-finite beam feature")
        H.append(dict(nodes=[a, b], etype=fam, attr=attr, members=[str(mm.Member_ID)]))
        beam_rows.append(
            dict(
                hedge=len(H) - 1,
                a=a,
                b=b,
                inplane=inplane,
                L=L,
                R=R,
                lnEA=math.log(E * A),
                lnEI=math.log(E * I),
                mid=str(mm.Member_ID),
                cls=fam,
                D=D,
                E=E,
                t=t,
            )
        )
        cache_ids[mm.Member_ID] = attr

    # ---- links ----------------------------------------------------------------------
    link_rows = []
    for _, lr in lk.iterrows():
        if lr.Original_Joint_ID not in jp or lr.Offset_Joint_ID not in jp:
            raise ValueError(f"link {lr.Link_ID}: endpoint not in joint file")
        a, b = jp[lr.Original_Joint_ID], jp[lr.Offset_Joint_ID]
        if str(lr.Link_Type) not in LINK_TYPE_ID:
            raise ValueError(f"link {lr.Link_ID}: unknown type {lr.Link_Type}")
        k = np.array([float(lr[c]) for c in LINK_DOF_COLS])
        if not np.isfinite(k).all():
            raise ValueError(f"link {lr.Link_ID}: non-finite stiffness")
        flags = (k <= 0).astype(float)  # 1 = rigid (known constraint flag)
        du = resp[b] - resp[a]
        attr = np.r_[flags, du]
        H.append(dict(nodes=[a, b], etype="link", attr=attr, members=[str(lr.Link_ID)]))
        pred = str(lr.Link_Type) in PREDICTED_LINK_TYPES
        kk = k[LINK_TGT_DOF]
        link_rows.append(
            dict(
                hedge=len(H) - 1,
                a=a,
                b=b,
                ltype=str(lr.Link_Type),
                lid=str(lr.Link_ID),
                k=kk,
                mask=np.array([pred and v > 0 for v in kk]),
                rigid=(kk <= 0),
            )
        )

    # ---- bay / long (topology only, no attributes) ----------------------------------
    jc = J.set_index("Joint_ID")

    def add_aggregate(nodes, etype, members):
        nodes = list(dict.fromkeys(nodes))
        if len(nodes) < 3:
            return
        P = pos[[jp[t] for t in nodes]]
        if float(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1).max())) <= MEMBER_LENGTH_TOL:
            return
        H.append(
            dict(
                nodes=[jp[t] for t in nodes],
                etype=etype,
                attr=np.zeros(0),
                members=[str(x) for x in members],
            )
        )

    std = m[m.Member_Type.str.startswith("Standard")]
    led = m[m.Member_Type.str.startswith("Ledger")]
    brc = m[m.Member_Type == "Bracing"]
    for (col, lev), d in std.groupby(["Segment_Column", "Segment_Level"]):
        if len(d) < 2:
            continue
        add_aggregate(
            sorted(set(d.Start_Joint_ID) | set(d.End_Joint_ID), key=lambda t: jc.loc[t, "Z"]),
            "bay_stand",
            d.Member_ID,
        )
    for lev, d in led.groupby("Segment_Level"):
        jts = sorted(set(d.Start_Joint_ID) | set(d.End_Joint_ID), key=lambda t: jc.loc[t, "X"])
        bnd = [
            i for i, t in enumerate(jts) if jc.loc[t, "Connection_Type"] == "standard-ledger-offset"
        ]
        for a_, b_ in zip(bnd[:-1], bnd[1:]):
            span = jts[a_ : b_ + 1]
            ss = set(span)
            mem = [
                rr.Member_ID
                for _, rr in d.iterrows()
                if rr.Start_Joint_ID in ss and rr.End_Joint_ID in ss
            ]
            if len(mem) >= 2:
                add_aggregate(span, "bay_ledger", mem)
    for (col, half), d in brc.groupby(["Segment_Column", "Segment_Level"]):
        if len(d) < 2:
            continue
        add_aggregate(
            sorted(
                set(d.Start_Joint_ID) | set(d.End_Joint_ID),
                key=lambda t: (jc.loc[t, "Z"], jc.loc[t, "X"]),
            ),
            "bay_bracing",
            d.Member_ID,
        )
    off = set(lk.Offset_Joint_ID) if len(lk) else set()
    for col, d in std.groupby("Segment_Column"):
        if len(d) < 2:
            continue
        add_aggregate(
            sorted(
                {t for t in set(d.Start_Joint_ID) | set(d.End_Joint_ID) if t not in off},
                key=lambda t: jc.loc[t, "Z"],
            ),
            "long_stand",
            d.Member_ID,
        )
    for lev, d in led.groupby("Segment_Level"):
        if len(d) < 2:
            continue
        add_aggregate(
            sorted(set(d.Start_Joint_ID) | set(d.End_Joint_ID), key=lambda t: jc.loc[t, "X"]),
            "long_ledger",
            d.Member_ID,
        )
    for col, d in brc.groupby("Segment_Column"):
        if len(d) < 2:
            continue
        add_aggregate(
            sorted(
                set(d.Start_Joint_ID) | set(d.End_Joint_ID),
                key=lambda t: (jc.loc[t, "Z"], jc.loc[t, "X"]),
            ),
            "long_bracing",
            d.Member_ID,
        )

    # ---- groups (links + out-of-plane members) and node rows -------------------------
    pairs = [(lr["a"], lr["b"]) for lr in link_rows] + [
        (br["a"], br["b"]) for br in beam_rows if not br["inplane"]
    ]
    gid = _union_find(N, pairs)
    n_groups = int(gid.max()) + 1
    for g in range(n_groups):
        P = pos[gid == g]
        if len(P) > 1 and (np.ptp(P[:, 0]) > PLANE_TOL or np.ptp(P[:, 2]) > PLANE_TOL):
            raise ValueError(f"group {g} does not share one (X,Z): group equilibrium invalid")
    node_row_valid = np.ones((N, 3), bool)
    for br in beam_rows:
        if not br["inplane"]:
            node_row_valid[br["a"]] = False
            node_row_valid[br["b"]] = False
    for lr in link_rows:
        for q in range(3):
            if not lr["mask"][q]:
                node_row_valid[lr["a"], q] = False
                node_row_valid[lr["b"], q] = False

    # ---- tensors -------------------------------------------------------------------
    ni, hi, et, ef, ha, at = [], [], [], [], [], []
    src, dst, ehe, eil = [], [], [], []
    for g, h in enumerate(H):
        for n in h["nodes"]:
            ni.append(n)
            hi.append(g)
        et.append(TYPE_ID[h["etype"]])
        fam = FAM_OF[h["etype"]]
        ef.append(FAM_IDX[fam])
        ha.append(bool(HAS_ATTR[h["etype"]]))
        v = np.zeros(F_ATTR)
        v[: len(h["attr"])] = h["attr"]
        at.append(v)
        if fam in ("base", "link"):
            a, b = h["nodes"]
            src += [a, b]
            dst += [b, a]
            ehe += [g, g]
            eil += [fam == "link"] * 2
    d = InverseScaffoldData(
        x=torch.tensor(x, dtype=torch.float),
        hyperedge_index=torch.tensor([ni, hi], dtype=torch.long),
        hyperedge_attr=torch.tensor(np.stack(at), dtype=torch.float),
        hyperedge_type=torch.tensor(et, dtype=torch.long),
    )
    d.hyperedge_family = torch.tensor(ef, dtype=torch.long)
    d.hyperedge_has_attr = torch.tensor(ha, dtype=torch.bool)
    d.edge_index = torch.tensor([src, dst], dtype=torch.long)
    d.edge_hedge = torch.tensor(ehe, dtype=torch.long)
    d.edge_is_link = torch.tensor(eil, dtype=torch.bool)
    d.n_hedges = len(H)
    d.hedge_members = [
        h["members"] for h in H
    ]  # member / link ids behind every hyperedge (audits only)
    # beams
    d.beam_hedge = torch.tensor([b["hedge"] for b in beam_rows], dtype=torch.long)
    d.beam_end = torch.tensor([[b["a"], b["b"]] for b in beam_rows], dtype=torch.long)
    d.beam_inplane = torch.tensor([b["inplane"] for b in beam_rows], dtype=torch.bool)
    d.beam_L = torch.tensor([b["L"] for b in beam_rows], dtype=torch.float64)
    d.beam_R = torch.tensor(np.stack([b["R"] for b in beam_rows]), dtype=torch.float64)
    d.beam_y = torch.tensor([[b["lnEA"], b["lnEI"]] for b in beam_rows], dtype=torch.float)
    d.beam_mask = d.beam_inplane.unsqueeze(1).repeat(1, 2)
    d.beam_cls = torch.tensor(
        [["stand", "ledger", "transom", "bracing"].index(b["cls"]) for b in beam_rows],
        dtype=torch.long,
    )
    d.beam_D = torch.tensor([b["D"] for b in beam_rows], dtype=torch.float)
    d.member_id = [b["mid"] for b in beam_rows]
    # links
    J_ = len(link_rows)
    d.link_hedge = torch.tensor([l["hedge"] for l in link_rows], dtype=torch.long).reshape(J_)
    d.link_end = torch.tensor([[l["a"], l["b"]] for l in link_rows], dtype=torch.long).reshape(
        J_, 2
    )
    d.link_type_id = torch.tensor(
        [LINK_TYPE_ID[l["ltype"]] for l in link_rows], dtype=torch.long
    ).reshape(J_)
    kmat = np.array([l["k"] for l in link_rows], float).reshape(J_, 3)
    d.link_y = torch.tensor(
        np.log(np.where(kmat > 0, kmat, 1.0)), dtype=torch.float
    )  # placeholder 0 where masked
    d.link_mask = torch.tensor(np.array([l["mask"] for l in link_rows], bool).reshape(J_, 3))
    d.link_rigid = torch.tensor(np.array([l["rigid"] for l in link_rows], bool).reshape(J_, 3))
    d.link_k_true = torch.tensor(kmat, dtype=torch.float64)  # physics audit only
    d.link_id = [l["lid"] for l in link_rows]
    d.link_type = [l["ltype"] for l in link_rows]
    # forces
    d.force_y = torch.tensor(force_y, dtype=torch.float)
    d.force_mask = torch.tensor(force_mask)
    d.has_horizontal = bool(has_hor)
    # physics metadata
    d.pos = torch.tensor(pos, dtype=torch.float64)
    d.resp = torch.tensor(resp, dtype=torch.float64)
    d.restraint = torch.tensor(restr, dtype=torch.float)
    d.group_id = torch.tensor(gid, dtype=torch.long)
    d.n_groups = n_groups
    d.node_row_valid = torch.tensor(node_row_valid)
    d.is_ground = torch.tensor(
        (J.Z.abs() < GROUND_TOL).values | (J.Connection_Type == "bracing-base-offset").values
    )
    d.joint_id = list(J.Joint_ID.values)
    d.conn_type = list(J.Connection_Type.values)
    d.tag = tag
    d.schema = SCHEMA_ID
    d.case = case
    d.use_D = bool(use_D)
    d.source_fp = str(source_fp)
    d.geo_fp = geometry_fingerprint(J)  # content-based geometry key (split unit)
    return d


# ─────────────────────────────────────────────────────────────────────────────
#  scalers: fitted on training graphs only, applied in place, invertible
# ─────────────────────────────────────────────────────────────────────────────
def _asinh(v, s):
    return torch.asinh(v / s)


def _sinh(v, s):
    return torch.sinh(v) * s


def _stats(v, floor=1e-8):
    """mean / sd per column; a column with fewer than 2 rows gets sd = 1 (never NaN)."""
    mu = v.mean(0) if v.shape[0] else torch.zeros(v.shape[1], dtype=v.dtype)
    sd = v.std(0) if v.shape[0] >= 2 else torch.ones(v.shape[1], dtype=v.dtype)
    sd = torch.nan_to_num(sd, nan=1.0).clamp(min=floor)
    return mu, sd


STAMP_RULE = "v3: abspath + size/mtime_ns + full sha256 of every source file"


def source_stamp(
    folder, files=("Joint_coordinate_FEM.csv", "Member.csv", "Link.csv", "Joint_results_FEM.csv")
):
    """Content stamp of a layout folder, used to decide whether a cached graph still matches its files.

    - the folder's absolute path (a different dataset copy is a different source);
    - size and nanosecond modification time of every source file;
    - SHA-256 of every byte in all four default source files, including the full
      result file. Streaming reads keep memory bounded even for large results.
    Same-size edits anywhere in a file invalidate the stamp even when its
    modification time is preserved. Missing files are recorded explicitly."""
    import os

    folder = os.path.abspath(str(folder))
    parts = [folder, STAMP_RULE]
    for f in files:
        p = os.path.join(folder, f)
        if not os.path.exists(p):
            parts.append(f"{f}:missing")
            continue
        st = os.stat(p)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        parts.append(f"{f}:{st.st_size}:{st.st_mtime_ns}:{h.hexdigest()}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def fit_scalers(train):
    """All statistics from TRAINING graphs. Responses, deformations and forces use
    asinh(v / s0) with s0 = median |v| (non-zero entries) before standardising."""
    X = torch.cat([d.x for d in train]).double()
    A = torch.cat([d.hyperedge_attr for d in train]).double()
    T = torch.cat([d.hyperedge_type for d in train])
    HA = torch.cat([d.hyperedge_has_attr for d in train])
    is_link = T == TYPE_ID["link"]
    beam = A[HA & ~is_link]
    link = A[HA & is_link]

    def s0_of(v):
        a = v.abs()
        a = a[a > 0]
        return a.median() if a.numel() else torch.tensor(1.0, dtype=torch.float64)

    S = dict(schema=SCHEMA_ID)
    # node
    S["coord_mu"], S["coord_sd"] = _stats(X[:, NODE_COORD_DIMS])
    S["resp_s0"] = torch.stack([s0_of(X[:, k]) for k in NODE_RESP_DIMS])
    rr = _asinh(X[:, NODE_RESP_DIMS], S["resp_s0"])
    S["resp_mu"], S["resp_sd"] = _stats(rr)
    # beam
    S["bgeo_mu"], S["bgeo_sd"] = _stats(beam[:, BEAM_GEO_DIMS])
    S["bdef_s0"] = torch.stack([s0_of(beam[:, k]) for k in BEAM_DEF_DIMS])
    bd = _asinh(beam[:, BEAM_DEF_DIMS], S["bdef_s0"])
    S["bdef_mu"], S["bdef_sd"] = _stats(bd)
    # link
    S["ldef_s0"] = torch.stack([s0_of(link[:, k]) for k in LINK_DEF_DIMS])
    ld = _asinh(link[:, LINK_DEF_DIMS], S["ldef_s0"])
    S["ldef_mu"], S["ldef_sd"] = _stats(ld)
    # targets
    by = torch.cat([d.beam_y[d.beam_mask[:, 0]] for d in train]).double()
    S["beam_mu"], S["beam_sd"] = _stats(by)
    ly = torch.cat([d.link_y for d in train]).double()
    lm = torch.cat([d.link_mask for d in train])
    lt = torch.cat([d.link_type_id for d in train])
    mu = torch.zeros(len(LINK_TYPES), 3, dtype=torch.float64)
    sd = torch.ones(len(LINK_TYPES), 3, dtype=torch.float64)
    for ti in range(len(LINK_TYPES)):
        for q in range(3):
            sel = (lt == ti) & lm[:, q]
            if sel.sum() >= 2:
                mu[ti, q] = ly[sel, q].mean()
                sd[ti, q] = ly[sel, q].std().clamp(min=1e-3)
            elif sel.sum() == 1:
                mu[ti, q] = ly[sel, q].mean()
    S["link_mu"], S["link_sd"] = mu, sd
    fy = torch.cat([d.force_y for d in train]).double()
    fm = torch.cat([d.force_mask for d in train])
    S["force_s0"] = torch.stack([s0_of(fy[fm[:, k], k]) for k in range(2)])
    fa = _asinh(fy, S["force_s0"])
    S["force_mu"] = torch.stack(
        [
            fa[fm[:, k], k].mean() if fm[:, k].sum() else torch.tensor(0.0, dtype=torch.float64)
            for k in range(2)
        ]
    )
    S["force_sd"] = torch.stack(
        [
            fa[fm[:, k], k].std() if fm[:, k].sum() >= 2 else torch.tensor(1.0, dtype=torch.float64)
            for k in range(2)
        ]
    )
    S["force_sd"] = torch.nan_to_num(S["force_sd"], nan=1.0).clamp(min=1e-8)
    return {k: (v.float() if torch.is_tensor(v) else v) for k, v in S.items()}


def normalise(d, S):
    """In place. Raw physical copies stay under resp/pos/beam_L/beam_R/link_k_true."""
    if getattr(d, "normalised", False):
        raise RuntimeError(f"{d.tag}: normalised twice")
    x = d.x.clone()
    x[:, NODE_COORD_DIMS] = (x[:, NODE_COORD_DIMS] - S["coord_mu"]) / S["coord_sd"]
    x[:, NODE_RESP_DIMS] = (_asinh(x[:, NODE_RESP_DIMS], S["resp_s0"]) - S["resp_mu"]) / S[
        "resp_sd"
    ]
    d.x = x
    A = d.hyperedge_attr.clone()
    is_link = d.hyperedge_type == TYPE_ID["link"]
    mb = d.hyperedge_has_attr & ~is_link
    ml = d.hyperedge_has_attr & is_link
    A[mb][:, BEAM_GEO_DIMS]  # no-op guard for shape
    bg = A[mb]
    bg[:, BEAM_GEO_DIMS] = (bg[:, BEAM_GEO_DIMS] - S["bgeo_mu"]) / S["bgeo_sd"]
    bg[:, BEAM_DEF_DIMS] = (_asinh(bg[:, BEAM_DEF_DIMS], S["bdef_s0"]) - S["bdef_mu"]) / S[
        "bdef_sd"
    ]
    A[mb] = bg
    lg = A[ml]
    lg[:, LINK_DEF_DIMS] = (_asinh(lg[:, LINK_DEF_DIMS], S["ldef_s0"]) - S["ldef_mu"]) / S[
        "ldef_sd"
    ]
    A[ml] = lg
    d.hyperedge_attr = A
    d.beam_yn = (d.beam_y - S["beam_mu"]) / S["beam_sd"]
    mu = S["link_mu"][d.link_type_id]
    sd = S["link_sd"][d.link_type_id]
    d.link_yn = torch.where(d.link_mask, (d.link_y - mu) / sd, torch.zeros_like(d.link_y))
    d.force_yn = (_asinh(d.force_y, S["force_s0"]) - S["force_mu"]) / S["force_sd"]
    d.normalised = True
    return d


def denorm_beam(yn, S):
    return yn * S["beam_sd"].to(yn.device) + S["beam_mu"].to(yn.device)


def denorm_link(yn, type_id, S):
    return yn * S["link_sd"].to(yn.device)[type_id] + S["link_mu"].to(yn.device)[type_id]


def denorm_force(yn, S):
    return _sinh(
        yn * S["force_sd"].to(yn.device) + S["force_mu"].to(yn.device), S["force_s0"].to(yn.device)
    )


def norm_force(y, S):
    return (_asinh(y, S["force_s0"].to(y.device)) - S["force_mu"].to(y.device)) / S["force_sd"].to(
        y.device
    )
