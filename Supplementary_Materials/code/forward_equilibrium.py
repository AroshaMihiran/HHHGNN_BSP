"""Forward equilibrium residuals Fx / Fz / My from a displacement field.

Companion to BSP_GUI_HyperConv.py. Answers a question the displacement metrics
cannot: does the predicted field actually satisfy Newton at each joint?

A verbatim numpy port of the training notebook's PART 3b (build_physics +
phys_residual + phys_scale). One convention:  f = Kg u ,  SUM f = P.

The port is validated on every call by scoring the FEM truth through the same
code: the FEM solution satisfies equilibrium by construction, so its residual
is the floor. Any model residual is only meaningful relative to that floor.
"""
import math
import numpy as np

POISSON, SHEAR_KAPPA, PLANE_TOL = 0.35, 0.5, 1e-3
LINK_PENALTY = 1.0e10
COUPLING_ETA_MAX = 1e-3
RESID = ["My", "Fz", "Fx"]
ROW_OF = {"Fx": 0, "Fz": 2, "My": 4}
DOF_COLS = [0, 2, 4, 6, 8, 10]           # UX,UZ,RY at node i then node j


def _pipe(od_mm, t_mm):
    od = od_mm / 1000.0
    idd = max(0.0, od - 2.0 * t_mm / 1000.0)
    A = math.pi / 4.0 * (od ** 2 - idd ** 2)
    I = math.pi / 64.0 * (od ** 4 - idd ** 4)
    return A, I, 2.0 * I


def _axes(p1, p2):
    v = np.asarray(p2, float) - np.asarray(p1, float)
    L = float(np.linalg.norm(v))
    e1 = v / L
    e2 = np.array([1., 0, 0]) if abs(e1[2]) > 0.9999 else np.array([0., 0, 1.])
    e2 = e2 - e2.dot(e1) * e1
    e2 /= np.linalg.norm(e2)
    return np.vstack([e1, e2, np.cross(e1, e2)]), L


def _kbeam(E, G, A, Iy, Iz, Jt, L, kap):
    K = np.zeros((12, 12))
    ea = E * A / L
    K[0, 0] += ea; K[6, 6] += ea; K[0, 6] -= ea; K[6, 0] -= ea
    gj = G * Jt / L
    K[3, 3] += gj; K[9, 9] += gj; K[3, 9] -= gj; K[9, 3] -= gj
    for Ii, (dv, dr, s) in [(Iz, (1, 5, +1)), (Iy, (2, 4, -1))]:
        Ph = 12.0 * E * Ii / (kap * G * A * L * L)
        f = E * Ii / ((1.0 + Ph) * L ** 3)
        b = 6 * f * L * s
        v, r = dv, dr
        K[v, v] += 12 * f; K[v + 6, v + 6] += 12 * f
        K[v, v + 6] -= 12 * f; K[v + 6, v] -= 12 * f
        K[v, r] += b; K[r, v] += b; K[v, r + 6] += b; K[r + 6, v] += b
        K[v + 6, r] -= b; K[r, v + 6] -= b; K[v + 6, r + 6] -= b; K[r + 6, v + 6] -= b
        K[r, r] += (4 + Ph) * f * L * L; K[r + 6, r + 6] += (4 + Ph) * f * L * L
        K[r, r + 6] += (2 - Ph) * f * L * L; K[r + 6, r] += (2 - Ph) * f * L * L
    return K


def _T12(R):
    T = np.zeros((12, 12))
    for i in range(4):
        T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
    return T


def build_physics(mem, lk, jc, conn, drop_rules, tgt=("U1", "U3", "R2")):
    """Per-graph stiffness rows for the three residuals plus the scoring masks."""
    dropped_of = {k: {t for t, v in drop_rules.items() if k in v} for k in tgt}
    Pxyz = jc[["X", "Y", "Z"]].values.astype(float)
    ids = list(jc.Joint_ID)
    loc = {j: i for i, j in enumerate(ids)}
    n = len(ids)
    rows = {k: [] for k in RESID}; own = {k: [] for k in RESID}
    ends = {k: [] for k in RESID}; eta = {k: np.zeros(n) for k in RESID}
    for _, m in mem.iterrows():
        a, b = m.Start_Joint_ID, m.End_Joint_ID
        if a not in loc or b not in loc:
            continue
        try:
            R, L = _axes(Pxyz[loc[a]], Pxyz[loc[b]])
        except Exception:
            continue
        E = float(m.Elastic_Modulus_MPa) * 1e3
        G = E / (2.0 * (1.0 + POISSON))
        A, I, Jt = _pipe(float(m.Diameter_mm), float(m.Thickness_mm))
        Kg = _T12(R).T @ _kbeam(E, G, A, I, I, Jt, L, SHEAR_KAPPA) @ _T12(R)
        ia, ib = loc[a], loc[b]
        inpl = abs(abs(R[2, 1]) - 1.0) <= PLANE_TOL
        for k in RESID:
            if k == "My" and not inpl:
                continue
            r0 = ROW_OF[k]
            for r, nd in [(r0, ia), (r0 + 6, ib)]:
                full = Kg[r]
                omitted = np.delete(full, DOF_COLS)
                eta[k][nd] = max(eta[k][nd],
                                 float(np.linalg.norm(omitted) /
                                       (np.linalg.norm(full) + 1e-12)))
                rows[k].append(Kg[r, DOF_COLS]); own[k].append(nd); ends[k].append((ia, ib))
    lm, lo, lkk = [], [], []
    rigid_z = np.zeros(n, bool)
    if lk is not None and len(lk):
        for _, r in lk.iterrows():
            o, p = r.Original_Joint_ID, r.Offset_Joint_ID
            if o not in loc or p not in loc:
                continue
            io, ip = loc[o], loc[p]
            kx = float(r.get("KUx_kN_per_m", 0.0) or 0.0)
            kz = float(r.get("KUz_kN_per_m", 0.0) or 0.0)
            kr = float(r.get("KRy_kNm_per_rad", 0.0) or 0.0)
            if kz <= 0:
                rigid_z[io] = rigid_z[ip] = True
            lm.append(io); lo.append(ip)
            lkk.append([kr if kr > 0 else LINK_PENALTY,
                        kz if kz > 0 else LINK_PENALTY,
                        kx if kx > 0 else LINK_PENALTY])
    ct = np.array(conn)
    rU1 = (jc["restrain_U1"].astype(float).values if "restrain_U1" in jc.columns
           else np.zeros(n))
    rU3 = (jc["restrain_U3"].astype(float).values if "restrain_U3" in jc.columns
           else np.zeros(n))
    grd = np.abs(Pxyz[:, 2]) < 1e-6
    nb = [set() for _ in range(n)]
    for _, m in mem.iterrows():
        a, b = m.Start_Joint_ID, m.End_Joint_ID
        if a in loc and b in loc:
            nb[loc[a]].add(loc[b]); nb[loc[b]].add(loc[a])
    for i, j in zip(lm, lo):
        nb[i].add(j); nb[j].add(i)
    bad_u1 = np.array([any(ct[x] in dropped_of["U1"] for x in nb[i]) for i in range(n)])
    ok = {}
    ok["My"] = ~np.isin(ct, list(dropped_of["R2"]))
    ok["Fz"] = (~np.isin(ct, list(dropped_of["U3"]))) & (rU3 < .5) & (~grd) & (~rigid_z)
    ok["Fx"] = (~np.isin(ct, list(dropped_of["U1"]))) & (rU1 < .5) & (~grd) & (~bad_u1)
    for k in RESID:
        ok[k] &= eta[k] <= COUPLING_ETA_MAX
    P = {}
    for k in RESID:
        P[k] = dict(row=(np.array(rows[k]) if rows[k] else np.zeros((0, 6))),
                    own=np.array(own[k], dtype=np.int64),
                    end=(np.array(ends[k], dtype=np.int64) if ends[k]
                         else np.zeros((0, 2), dtype=np.int64)),
                    ok=ok[k], eta=eta[k])
    P["lkm"] = np.array(lm, dtype=np.int64); P["lko"] = np.array(lo, dtype=np.int64)
    P["lkk"] = np.array(lkk) if lkk else np.zeros((0, 3))
    pz = np.zeros(n)
    for c in ("self_weight_kN", "working_load_kN", "impact_load_kN"):
        if c in jc.columns:
            pz -= jc[c].astype(float).fillna(0.0).values
    P["Pz"] = pz
    return P


def phys_scale(P, n, sigma):
    """s_i = sum|k| . sigma: the force/moment this joint could carry at typical
    displacements. Absolute values, because the terms are meant to cancel."""
    sg = np.concatenate([sigma, sigma])
    out = {}
    for j, k in enumerate(RESID):
        s = np.zeros(n)
        if P[k]["row"].size:
            np.add.at(s, P[k]["own"], (np.abs(P[k]["row"]) * sg).sum(1))
        if P["lkk"].size:
            kk = P["lkk"][:, j] * sigma[[2, 1, 0][j]]
            np.add.at(s, P["lkm"], kk); np.add.at(s, P["lko"], kk)
        if k == "Fz":
            s += np.abs(P["Pz"])
        out[k] = s
    return out


def residuals(P, phys_si, scale=None):
    """phys_si: (N,3) = U1[m], U3[m], R2[rad].

    Accumulations come out in the SOLVER's units - kN for Fx/Fz, kNm for My -
    because Elastic_Modulus_MPa*1e3 is kN/m^2 and every length is metres.
    residual_table() converts to N and N.m for reporting.
    """
    n = phys_si.shape[0]
    acc = {k: np.zeros(n) for k in RESID}
    for k in RESID:
        E = P[k]
        if E["row"].size:
            u = np.concatenate([phys_si[E["end"][:, 0]], phys_si[E["end"][:, 1]]], axis=1)
            np.add.at(acc[k], E["own"], (E["row"] * u).sum(1))
    if P["lkk"].size:
        km, ko = P["lkm"], P["lko"]
        for j, (k, c) in enumerate([("My", 2), ("Fz", 1), ("Fx", 0)]):
            dm = P["lkk"][:, j] * (phys_si[km, c] - phys_si[ko, c])
            np.add.at(acc[k], km, dm); np.add.at(acc[k], ko, -dm)
    acc["Fz"] = acc["Fz"] - P["Pz"]                      # SUM Fz - P = 0
    out = {}
    for k in RESID:
        m = P[k]["ok"]
        raw = acc[k][m]
        rec = dict(raw=raw, n=int(m.sum()))
        if scale is not None:
            rec["norm"] = raw / (scale[k][m] + 1e-9)
        out[k] = rec
    return out


KN_TO_N = 1000.0          # solver works in kN / kNm; reporting is N / N.m


def residual_table(mem, lk, jc, conn, drop_rules, fields, case,
                   tgt=("U1", "U3", "R2"), sigma=None, weights=None):
    """One row per (source, residual): absolute AND training-normalised.

    fields   label -> (N,3) SI field, e.g. {"FEM": act, "M1": preds[1], ...}.
             Include FEM whenever truth exists: scored through the identical
             code it is the FLOOR, and should read ~1e-6 N.

    sigma    THE TRAINING TARGET SDs, in SI:  norm["ysd"] / 1000.0
             This is exactly what the notebook uses:
                 _SIG = [ysd[U1]/1000, ysd[U3]/1000, ysd[R2]/1000]
             and it is a GLOBAL constant fitted over the whole training set,
             NOT a per-layout statistic. Passing the layout's own std instead
             changes s_i and every normalised number with it - on one real
             layout the U1 component differed by 1.7x. Every checkpoint stores
             ysd, so there is no reason to guess.
             If None, the field std is used and the columns are flagged
             sigma_source='per-layout (NOT training)'.

    weights  the physics loss weights, default {'My':10,'Fz':10,'Fx':10}, used
             only to report L_eq. Columns:

        MAE, RMSE, Max          absolute   -  N for Fx/Fz, N.m for My
        norm_MAE, norm_RMS,
        norm_max                dimensionless r/s, the training quantity
        MSE_norm                mean[(r/s)^2] - the per-residual term of L_eq
        L_eq_term               w * MSE_norm - its contribution to the loss

    Absolute units cannot say whether a residual is large FOR THAT JOINT;
    normalised ones divide by what the joint could carry at typical
    displacements, so they compare across residuals, models and layouts. Both
    are reported because they answer different questions.
    """
    import pandas as pd
    n = len(jc)
    W = dict(My=10.0, Fz=10.0, Fx=10.0)
    if weights:
        W.update(weights)
    P = build_physics(mem, lk, jc, conn, drop_rules, tgt)

    if sigma is None:
        ref = fields.get("FEM", next(iter(fields.values())))
        sigma = np.maximum(np.abs(ref).std(axis=0), 1e-9)
        sig_src = "per-layout (NOT training)"
    else:
        sigma = np.maximum(np.asarray(sigma, float).ravel(), 1e-12)
        if sigma.size != 3:
            raise ValueError(f"sigma must be 3 values (U1,U3,R2), got {sigma.size}")
        sig_src = "training ysd/1000"

    S = phys_scale(P, n, sigma)
    rows = []
    for src, f in fields.items():
        R = residuals(P, np.asarray(f, float), S)
        for k in RESID:
            q = R[k]
            v = q["raw"] * KN_TO_N                    # kN -> N, kNm -> N.m
            z = q["norm"]                             # r / s, dimensionless
            mse = float((z ** 2).mean()) if q["n"] else np.nan
            rows.append(dict(
                Load_Case=case, source=src, residual=k,
                unit=("N.m" if k == "My" else "N"), n=q["n"],
                MAE=float(np.abs(v).mean()) if q["n"] else np.nan,
                RMSE=float(np.sqrt((v ** 2).mean())) if q["n"] else np.nan,
                Max=float(np.abs(v).max()) if q["n"] else np.nan,
                norm_MAE=float(np.abs(z).mean()) if q["n"] else np.nan,
                norm_RMS=float(np.sqrt(mse)) if q["n"] else np.nan,
                norm_max=float(np.abs(z).max()) if q["n"] else np.nan,
                MSE_norm=mse,
                L_eq_term=W.get(k, 1.0) * mse,
                sigma_source=sig_src,
                sigma_U1=sigma[0], sigma_U3=sigma[1], sigma_R2=sigma[2]))
    T = pd.DataFrame(rows)


    T["L_eq"] = T.groupby("source")["L_eq_term"].transform("sum")
    return T