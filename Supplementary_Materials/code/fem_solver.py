import os
import sys
import math
import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import splu
# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
POISSON       = 0.35
SHEAR_KAPPA   = 0.5           # A_v = A/2 for round pipe (matches ETABS)
LINK_PENALTY  = 1.0e10        # penalty stiffness for rigid link DOFs
COORD_TOL     = 1e-6
# --- link vertical (global-Z) translational stiffness  (Uz condition) -----
# When MODEL_LINK_UZ is True the link's global-Z DOF (U3, local index 2 in the
# global-aligned link stamp) carries a FINITE spring k_z instead of the rigid
# penalty. k_z is read per link from LINK_KZ_COL on the master (Original) joint
# row of Joint_coordinate.csv (the column add_link_kz.py appends). This makes
# U3_master and U3_offset genuinely different -> U3_offset becomes a distinct
# predictable quantity, saved next to U3 in the results.
# --- link horizontal (global-X) translational stiffness (Ux) -------------
# Mirrors the k_z mechanism: a finite spring on the link's global-X DOF
# (U1, local index 0), read per link from LINK_KX_COL on the master joint.
MODEL_LINK_UX   = True
LINK_KX_COL     = "link_Kx_kN_per_m"
DEFAULT_LINK_KX = None        # kN/m fallback; None -> that link stays rigid
MODEL_LINK_UZ   = True
LINK_KZ_COL     = "link_Kz_kN_per_m"
DEFAULT_LINK_KZ = None        # kN/m fallback if the column is missing for a
                              # link; None -> that link stays rigid (LINK_PENALTY)
LOAD_CASES = ["SELF_WEIGHT", "WORKING_LOAD", "IMPACT_LOAD", "WIND_LOAD"]
LOAD_COLS  = {"SELF_WEIGHT":  "self_weight_kN",
              "WORKING_LOAD": "working_load_kN",
              "IMPACT_LOAD":  "impact_load_kN",
              "WIND_LOAD":    "wind_load_kN"}
# Direction unit vector applied to the (positive) CSV magnitude. Gravity
# loads point -Z; wind acts +X with the sign carried by the CSV cell.
LOAD_DIRECTIONS = {"SELF_WEIGHT":  (0.0, 0.0, -1.0),
                   "WORKING_LOAD": (0.0, 0.0, -1.0),
                   "IMPACT_LOAD":  (0.0, 0.0, -1.0),
                   "WIND_LOAD":    (1.0, 0.0,  0.0)}
# Eight load combinations. SW is present in every one (Self Weight should
# always be active). The remaining three loads (IL, WL, WiL) toggle on/off
# independently -> 2^3 = 8 combos.
COMBOS = {
    "COMBO_SW":           {"SELF_WEIGHT": 1.0},
    "COMBO_SW_IL":        {"SELF_WEIGHT": 1.0, "IMPACT_LOAD":  1.0},
    "COMBO_SW_WL":        {"SELF_WEIGHT": 1.0, "WORKING_LOAD": 1.0},
    "COMBO_SW_WiL":       {"SELF_WEIGHT": 1.0, "WIND_LOAD":    1.0},
    "COMBO_SW_IL_WL":     {"SELF_WEIGHT": 1.0, "IMPACT_LOAD":  1.0, "WORKING_LOAD": 1.0},
    "COMBO_SW_IL_WiL":    {"SELF_WEIGHT": 1.0, "IMPACT_LOAD":  1.0, "WIND_LOAD":    1.0},
    "COMBO_SW_WL_WiL":    {"SELF_WEIGHT": 1.0, "WORKING_LOAD": 1.0, "WIND_LOAD":    1.0},
    "COMBO_SW_IL_WL_WiL": {"SELF_WEIGHT": 1.0, "IMPACT_LOAD":  1.0, "WORKING_LOAD": 1.0, "WIND_LOAD": 1.0},
}
# Whether to also write per-case (uncombined) rows. Set False to halve the
# file size if you only need the 8 combos.
SAVE_INDIVIDUAL_CASES = True
CARDINAL_DIRS = ["px", "mx", "py", "my", "pz", "mz"]
BRACING_DIRS  = ["pp", "mp", "mm", "pm"]
ALL_DIRS = CARDINAL_DIRS + BRACING_DIRS
# --- real-coordinate (de-offset) + offset-merge options -------------------
# The generator now emits Joint_coordinate_FEM.csv with the modelling
# offsets ALREADY removed (ledger-line and bracing joints sit exactly on
# y = 0 / y = W). When that file is present no snapping is needed and
# REAL_COORDS is forced off; the legacy Joint_coordinate.csv path still
# snaps, so old datasets keep working.
JOINT_FILE_FEM = "Joint_coordinate_FEM.csv"
REAL_COORDS   = True
# v6: every joint - including every modelling offset - keeps its OWN result
# row. Offset displacements are never folded onto a master, so the retired
# *_offset_m columns are gone with the merge path that produced them.

# v6 link stiffness: read as a full 6-DOF vector from Link.csv, in GLOBAL
# order [KUx,KUy,KUz,KRx,KRy,KRz]. LINK_RIGID (-1) means a fixed DOF; any
# positive value is a finite spring. Every link runs along global Y, so link
# local axes are (1,2,3) = (Y,Z,X) and no rotation matrix is needed.
LINK_RIGID   = -1.0
LINK_DOF_COLS = ["KUx_kN_per_m", "KUy_kN_per_m", "KUz_kN_per_m",
                 "KRx_kNm_per_rad", "KRy_kNm_per_rad", "KRz_kNm_per_rad"]
# v6: member end releases are gone. Moment transfer is now controlled by the
# rotational entries of the link vectors, so condensing releases into the
# member as well would release the same freedom twice.
USE_MEMBER_RELEASES = False
OFFSET_CONN_TYPES = {
    "standard-ledger-offset", "transom-ledger", "ledger-joint", "bracing-bracing",
}
FACE_CONN_TYPES = {"standard-ledger", "standard-base"}
FACE_SNAP_TOL = 0.05          # m; an offset joint must be within this of a face

# ---------------------------------------------------------------------
# Member-type helpers
# ---------------------------------------------------------------------
def is_ledger(mt):   return str(mt).lower().startswith("ledger")
def is_transom(mt):  return str(mt).lower() == "transom"
def is_bracing(mt):  return str(mt).lower() == "bracing"
def is_standard(mt): return str(mt).lower().startswith("standard")
def is_corner_bracing_end(connection_type):
    return connection_type in ("bracing-start", "bracing-end")
# ---------------------------------------------------------------------
# Section / material
# ---------------------------------------------------------------------
def pipe_section_properties(od_mm, t_mm):
    od = od_mm / 1000.0
    id_ = max(0.0, od - 2.0 * t_mm / 1000.0)
    A = math.pi / 4.0 * (od**2 - id_**2)
    I = math.pi / 64.0 * (od**4 - id_**4)
    J = 2.0 * I
    return A, I, J
def shear_correction_factor(od_mm, t_mm, nu=POISSON):
    """Cowper formula for annulus; only used if SHEAR_KAPPA is None."""
    a = od_mm / 2.0
    b = max(0.0, a - t_mm)
    m2 = (b / a) ** 2 if a > 0 else 0.0
    num = 6.0 * (1.0 + nu) * (1.0 + m2) ** 2
    den = (7.0 + 6.0 * nu) * (1.0 + m2) ** 2 + (20.0 + 12.0 * nu) * m2
    return num / den
# ---------------------------------------------------------------------
# Geometry / local axes (ETABS default, angle = 0)
# ---------------------------------------------------------------------
def etabs_local_axes(p1, p2):
    """Return (R, L) with R rows = [e1,e2,e3] in global coords.
       e1 = I->J ; e2 = up-projection (or +X if vertical) ; e3 = e1 x e2."""
    v = np.array(p2, float) - np.array(p1, float)
    L = float(np.linalg.norm(v))
    if L < 1e-12:
        raise ValueError(f"Zero-length member {p1}->{p2}")
    e1 = v / L
    if abs(e1[2]) > 0.9999:                 # vertical
        e2 = np.array([1.0, 0.0, 0.0])
        e2 = e2 - np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
    else:
        z = np.array([0.0, 0.0, 1.0])
        e2 = z - np.dot(z, e1) * e1
        e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.vstack([e1, e2, e3]), L
def expand_T_12(R):
    T = np.zeros((12, 12))
    for i in range(4):
        T[3*i:3*i+3, 3*i:3*i+3] = R
    return T
# ---------------------------------------------------------------------
# 12x12 Timoshenko beam stiffness (local)
# ---------------------------------------------------------------------
def beam_stiffness_local(E, G, A, Iy, Iz, J, L, kappa):
    K = np.zeros((12, 12))
    ea_L = E * A / L
    K[0, 0] += ea_L; K[6, 6] += ea_L; K[0, 6] -= ea_L; K[6, 0] -= ea_L
    gj_L = G * J / L
    K[3, 3] += gj_L; K[9, 9] += gj_L; K[3, 9] -= gj_L; K[9, 3] -= gj_L
    # bending about z: v(1), theta_z(5), v(7), theta_z(11)
    Phi_z = 12.0 * E * Iz / (kappa * G * A * L * L)
    f = E * Iz / ((1.0 + Phi_z) * L**3)
    K[1, 1] += 12*f; K[7, 7] += 12*f; K[1, 7] -= 12*f; K[7, 1] -= 12*f
    b = 6*f*L
    K[1, 5] += b; K[5, 1] += b; K[1, 11] += b; K[11, 1] += b
    K[7, 5] -= b; K[5, 7] -= b; K[7, 11] -= b; K[11, 7] -= b
    K[5, 5] += (4+Phi_z)*f*L*L; K[11, 11] += (4+Phi_z)*f*L*L
    K[5, 11] += (2-Phi_z)*f*L*L; K[11, 5] += (2-Phi_z)*f*L*L
    # bending about y: w(2), theta_y(4), w(8), theta_y(10)
    Phi_y = 12.0 * E * Iy / (kappa * G * A * L * L)
    f = E * Iy / ((1.0 + Phi_y) * L**3)
    K[2, 2] += 12*f; K[8, 8] += 12*f; K[2, 8] -= 12*f; K[8, 2] -= 12*f
    b = 6*f*L
    K[2, 4] -= b; K[4, 2] -= b; K[2, 10] -= b; K[10, 2] -= b
    K[8, 4] += b; K[4, 8] += b; K[8, 10] += b; K[10, 8] += b
    K[4, 4] += (4+Phi_y)*f*L*L; K[10, 10] += (4+Phi_y)*f*L*L
    K[4, 10] += (2-Phi_y)*f*L*L; K[10, 4] += (2-Phi_y)*f*L*L
    return K
def condense_releases(K, released_dofs, spring_stiffness=None):
    """Static condensation with partial fixity springs PROPERLY coupled
    between the beam-end rotation and the joint rotation. (Unchanged.)"""
    if not released_dofs:
        return K.copy()
    n_rel = len(released_dofs)
    n_aug = 12 + n_rel
    if spring_stiffness is None:
        spring_stiffness = np.zeros(n_rel)
    ks = np.asarray(spring_stiffness, dtype=float)
    if ks.shape[0] != n_rel:
        raise ValueError("spring_stiffness must match released_dofs length")
    K_aug = np.zeros((n_aug, n_aug))
    K_aug[:12, :12] = K
    for i, r in enumerate(released_dofs):
        j_idx = 12 + i
        k = ks[i]
        K_aug[r, r] += k
        K_aug[j_idx, j_idx] += k
        K_aug[r, j_idx] -= k
        K_aug[j_idx, r] -= k
    kept = [i for i in range(n_aug) if i not in released_dofs]
    Krr = K_aug[np.ix_(released_dofs, released_dofs)]
    Kkk = K_aug[np.ix_(kept, kept)]
    Kkr = K_aug[np.ix_(kept, released_dofs)]
    Krk = K_aug[np.ix_(released_dofs, kept)]
    try:
        Kc = Kkk - Kkr @ np.linalg.solve(Krr, Krk)
    except np.linalg.LinAlgError:
        Kc = Kkk
    def orig_to_kept_pos(idx):
        i_aug = (12 + released_dofs.index(idx)) if idx in released_dofs else idx
        return kept.index(i_aug)
    rows = [orig_to_kept_pos(i) for i in range(12)]
    K_out = np.zeros((12, 12))
    for i_orig in range(12):
        for j_orig in range(12):
            K_out[i_orig, j_orig] = Kc[rows[i_orig], rows[j_orig]]
    return K_out
def member_releases(mtype, conn_i, conn_j, joint_rec_i=None, joint_rec_j=None):
    """Return (released_dofs, spring_stiffness) for this member. (Unchanged.)
    Local DOF numbering: 3=T_i 4=M2_i 5=M3_i 9=T_j 10=M2_j 11=M3_j."""
    if is_transom(mtype):
        # A lashed transom carries no moment at either end, so M2 and M3 are
        # released at BOTH ends, and it cannot carry torsion either -> M1.
        #
        # M1 (torsion) is released at ONE end only. Releasing it at both ends
        # leaves the member free to spin about its own axis: the torsional
        # sub-matrix GJ/L*[[1,-1],[-1,1]] becomes singular and ETABS rejects
        # the assignment outright ("U1/U2/U3/R1 released at both ends" is on
        # the SetReleases instability list).
        #
        # WHICH end is chosen does not matter. Torsion is constant along the
        # member, so condensing out T_i gives
        #     k_cc = GJ/L - (-GJ/L)(L/GJ)(-GJ/L) = 0,
        # i.e. the member transmits zero torque either way. That is why the
        # FEM solver can release the I-end unconditionally while the ETABS
        # API releases whichever end ETABS calls I, and the two still agree.
        return ([3, 4, 5, 10, 11], [0.0, 0.0, 0.0, 0.0, 0.0])
    if is_bracing(mtype):
        # M3 only, and ONLY at a true diagonal end. Bracings are subdivided
        # into sub-segments, so most bracing members touch no corner at all:
        # is_corner_bracing_end() matches EXACTLY "bracing-start"/"bracing-end",
        # which the generator assigns only at the two corners of a diagonal.
        # Interior subdivision nodes are typed "bracing-joint" and the mid
        # crossing is "bracing-bracing", so neither is matched and the chain
        # stays moment-continuous through the sub-segments. Releasing M3 at
        # every sub-segment end would turn the diagonal into a mechanism.
        rel = []; spr = []
        if is_corner_bracing_end(conn_i): rel.append(5);  spr.append(0.0)   # M3 at i
        if is_corner_bracing_end(conn_j): rel.append(11); spr.append(0.0)   # M3 at j
        return rel, spr
    return [], []
# ---------------------------------------------------------------------
# Direction labelling (matches ETABS API get_direction)
# ---------------------------------------------------------------------
def get_direction(jx, jy, jz, ox, oy, oz, member_type):
    dx, dy, dz = ox - jx, oy - jy, oz - jz
    if str(member_type).lower() == "bracing":
        if dx >= 0 and dz >= 0:  return "pp"
        elif dx < 0 and dz >= 0: return "mp"
        elif dx < 0 and dz < 0:  return "mm"
        else:                    return "pm"
    adx, ady, adz = abs(dx), abs(dy), abs(dz)
    if adx >= ady and adx >= adz:
        return "px" if dx > 0 else "mx"
    elif ady >= adx and ady >= adz:
        return "py" if dy > 0 else "my"
    else:
        return "pz" if dz > 0 else "mz"
# ---------------------------------------------------------------------
# Coordinate de-offsetting (ETABS offsets -> real scaffold faces)
# ---------------------------------------------------------------------
def to_real_coordinates(joints, verbose=True):
    """Move ETABS modelling offsets back onto the true scaffold faces. Every
    offset observed is purely in Y; offset joints are snapped to the nearest
    face. X and Z untouched. Returns a COPY. (Unchanged.)"""
    jd = joints.copy().reset_index(drop=True)
    if "Connection_Type" not in jd.columns:
        return jd
    faces = np.sort(jd.loc[jd["Connection_Type"].isin(FACE_CONN_TYPES), "Y"]
                    .astype(float).round(6).unique())
    if faces.size == 0:
        faces = np.sort(jd["Y"].astype(float).round(6).unique())
    y = jd["Y"].to_numpy(dtype=float).copy()
    is_off = jd["Connection_Type"].isin(OFFSET_CONN_TYPES).to_numpy()
    moved = 0
    max_shift = 0.0
    for i in range(len(jd)):
        if is_off[i]:
            yi = y[i]
            yf = float(faces[int(np.argmin(np.abs(faces - yi)))])
            if yf != yi and abs(yf - yi) <= FACE_SNAP_TOL:
                y[i] = yf
                moved += 1
                max_shift = max(max_shift, abs(yf - yi))
    jd["Y"] = y
    if verbose and moved:
        print(f"  [real-coords] snapped {moved} offset joint(s) onto faces "
              f"{[round(f, 4) for f in faces.tolist()]} m "
              f"(max shift {max_shift * 1000:.1f} mm)")
    return jd
# =====================================================================
#  SOLVER
# =====================================================================
class ScaffoldFEM:
    def __init__(self, joints_df, members_df, links_df):
        self.joints = joints_df.reset_index(drop=True)
        self.members = members_df.reset_index(drop=True)
        self.links = links_df.reset_index(drop=True)
        self.jids = list(self.joints["Joint_ID"])
        self.jindex = {j: i for i, j in enumerate(self.jids)}
        self.ndof = 6 * len(self.jids)
        self.coords = {r["Joint_ID"]: (float(r["X"]), float(r["Y"]), float(r["Z"]))
                       for _, r in self.joints.iterrows()}
        self.conn = {r["Joint_ID"]: r.get("Connection_Type", "")
                     for _, r in self.joints.iterrows()}
        # per-link vertical stiffness k_z (global Z / link local U2), keyed by
        # the master (Original) joint, read from the joints table if present.
        self.link_kz = {}
        if LINK_KZ_COL in self.joints.columns:
            for _, r in self.joints.iterrows():
                v = r.get(LINK_KZ_COL, np.nan)
                if pd.notna(v) and float(v) > 0.0:
                    self.link_kz[r["Joint_ID"]] = float(v)
        self.link_kx = {}
        if LINK_KX_COL in self.joints.columns:
            for _, r in self.joints.iterrows():
                v = r.get(LINK_KX_COL, np.nan)
                if pd.notna(v) and float(v) > 0.0:
                    self.link_kx[r["Joint_ID"]] = float(v)
        # per-member cached data filled during assembly
        self.member_cache = {}      # mid -> dict(Kg, Kl, T, j1, j2, R, L, releases)
    def dofs_of(self, jid):
        b = 6 * self.jindex[jid]
        return list(range(b, b + 6))
    # ---- assembly --------------------------------------------------
    def assemble(self):
        K = lil_matrix((self.ndof, self.ndof))
        nu = POISSON
        joint_rec = {r["Joint_ID"]: r for _, r in self.joints.iterrows()}
        for _, m in self.members.iterrows():
            mid = m["Member_ID"]; j1 = m["Start_Joint_ID"]; j2 = m["End_Joint_ID"]
            p1 = self.coords[j1]; p2 = self.coords[j2]
            E = float(m["Elastic_Modulus_MPa"]) * 1000.0
            G = E / (2.0 * (1.0 + nu))
            od = float(m["Diameter_mm"]); tw = float(m["Thickness_mm"])
            A, I, J = pipe_section_properties(od, tw)
            kappa = (SHEAR_KAPPA if SHEAR_KAPPA is not None
                     else shear_correction_factor(od, tw, nu))
            R, L = etabs_local_axes(p1, p2)
            Kl = beam_stiffness_local(E, G, A, I, I, J, L, kappa)
            if USE_MEMBER_RELEASES:
                rel, spr = member_releases(m["Member_Type"],
                                           self.jconn.get(j1, ""), self.jconn.get(j2, ""))
                if rel:
                    Kl = condense_releases(Kl, rel, spr)
            T = expand_T_12(R)
            Kg = T.T @ Kl @ T
            dofs = self.dofs_of(j1) + self.dofs_of(j2)
            for a in range(12):
                for b in range(12):
                    K[dofs[a], dofs[b]] += Kg[a, b]
            self.member_cache[mid] = dict(Kl=Kl, T=T, j1=j1, j2=j2, R=R, L=L)
        # ---- links (v6): full 6-DOF vector straight from Link.csv --------
        # Global DOF order [UX,UY,UZ,RX,RY,RZ] matches the solver's own DOF
        # ordering, so the vector indexes the DOFs directly.
        have_vec = all(c in self.links.columns for c in LINK_DOF_COLS)
        if not have_vec:
            print("  [warn] Link.csv has no 6-DOF stiffness vector - falling "
                  "back to the legacy K_rot/Kz/Kx columns")
        n_rigid = 0
        for _, lk in self.links.iterrows():
            orig = lk["Original_Joint_ID"]; off = lk["Offset_Joint_ID"]
            if orig not in self.jindex or off not in self.jindex:
                continue
            if have_vec:
                vec = []
                for c in LINK_DOF_COLS:
                    v = float(lk[c])
                    # -1 (or anything <= 0) means "fixed" -> penalty. A real
                    # stiffness is always > 0, which is exactly why the
                    # sentinel is negative and not 0 or 1.
                    if v <= 0.0:
                        vec.append(LINK_PENALTY); n_rigid += 1
                    else:
                        vec.append(v)
            else:                                   # legacy 3-spring layout
                k_rot = float(lk.get("K_rot_kNm_per_rad", 0.0) or 0.0)
                k_z = self.link_kz.get(orig, DEFAULT_LINK_KZ)
                k_x = self.link_kx.get(orig, DEFAULT_LINK_KX)
                vec = [k_x if k_x else LINK_PENALTY, LINK_PENALTY,
                       k_z if k_z else LINK_PENALTY, LINK_PENALTY,
                       k_rot, LINK_PENALTY]
            do = self.dofs_of(orig); df = self.dofs_of(off)
            for d, kk in enumerate(vec):
                io = do[d]; jo = df[d]
                K[io, io] += kk; K[jo, jo] += kk
                K[io, jo] -= kk; K[jo, io] -= kk

        self.K = csc_matrix(K)
    # ---- boundary conditions --------------------------------------
    def restraints(self):
        """Return boolean array (ndof) True = restrained (fixed = 0)."""
        restr = np.zeros(self.ndof, dtype=bool)
        for _, jr in self.joints.iterrows():
            jid = jr["Joint_ID"]; z = float(jr["Z"])
            d = self.dofs_of(jid)
            # Ground pin. A bracing diagonal's foot is its OWN node
            # (bracing-base-offset), separate from the standard base beside
            # it, and is pinned in its own right - stated explicitly so the
            # support does not silently depend on the z-tolerance alone.
            if abs(z) < COORD_TOL or \
               str(jr.get("Connection_Type", "")) == "bracing-base-offset":
                restr[d[0]] = restr[d[1]] = restr[d[2]] = True
            if int(jr.get("has_putlog", 0)) == 1:   # putlog
                u1 = jr.get("restrain_U1", 0); u2 = jr.get("restrain_U2", 1)
                u3 = jr.get("restrain_U3", 0)
                if int(0 if pd.isna(u1) else u1): restr[d[0]] = True
                if int(1 if pd.isna(u2) else u2): restr[d[1]] = True
                if int(0 if pd.isna(u3) else u3): restr[d[2]] = True
        return restr
    # ---- load vector per case -------------------------------------
    def load_vector(self, case):
        F = np.zeros(self.ndof)
        col = LOAD_COLS[case]
        if col not in self.joints.columns:
            return F
        dx, dy, dz = LOAD_DIRECTIONS[case]
        for _, jr in self.joints.iterrows():
            val = float(jr.get(col, 0.0) or 0.0)
            if val == 0.0:
                continue
            d = self.dofs_of(jr["Joint_ID"])
            if dx != 0.0: F[d[0]] += dx * val
            if dy != 0.0: F[d[1]] += dy * val
            if dz != 0.0: F[d[2]] += dz * val
        return F
    # ---- solve all cases ------------------------------------------
    def solve(self):
        self.assemble()
        restr = self.restraints()
        free = ~restr
        free_idx = np.where(free)[0]
        restr_idx = np.where(restr)[0]
        Kff = self.K[free_idx][:, free_idx]
        Krf = self.K[restr_idx][:, free_idx]
        lu = splu(Kff.tocsc())
        self.U = {}
        self.Rreac = {}
        for case in LOAD_CASES:
            F = self.load_vector(case)
            uf = lu.solve(F[free_idx])
            u = np.zeros(self.ndof)
            u[free_idx] = uf
            self.U[case] = u
            R = np.zeros(self.ndof)
            R[restr_idx] = Krf @ uf - F[restr_idx]
            self.Rreac[case] = R
        for combo_name, factors in COMBOS.items():
            uc = np.zeros(self.ndof); rc = np.zeros(self.ndof)
            for case, fac in factors.items():
                uc += fac * self.U[case]
                rc += fac * self.Rreac[case]
            self.U[combo_name] = uc
            self.Rreac[combo_name] = rc
    # ---- member end forces (ETABS convention) ---------------------
    def member_forces(self, mid, case):
        c = self.member_cache[mid]
        u = self.U[case]
        ue = np.concatenate([u[self.dofs_of(c["j1"])], u[self.dofs_of(c["j2"])]])
        q = c["Kl"] @ (c["T"] @ ue)
        start = -q[0:6]
        end   =  q[6:12]
        return start, end, q
    # ---- per-direction joint frame forces -------------------------
    def build_joint_connections(self):
        self.joint_conn = {}
        for _, m in self.members.iterrows():
            mid = m["Member_ID"]; mt = m["Member_Type"]
            j1 = m["Start_Joint_ID"]; j2 = m["End_Joint_ID"]
            c1 = self.coords[j1]; c2 = self.coords[j2]
            d1 = get_direction(*c1, *c2, mt)
            d2 = get_direction(*c2, *c1, mt)
            self.joint_conn.setdefault(j1, {})[d1] = (mid, "I")
            self.joint_conn.setdefault(j2, {})[d2] = (mid, "J")
# =====================================================================
#  CSV WRITERS
# =====================================================================
def compute_results(fem):
    """Compute Joint_results and Member_results as DataFrames WITHOUT
    writing to disk. Returns (joint_df, member_df)."""
    joints = fem.joints
    members = fem.members
    cases = list(COMBOS.keys())
    if SAVE_INDIVIDUAL_CASES:
        cases = LOAD_CASES + cases
    paired_off = {}
    link_krot = {}
    link_type = {}
    for _, lk in fem.links.iterrows():
        o = lk["Original_Joint_ID"]
        paired_off[o] = lk["Offset_Joint_ID"]
        link_type[o]  = lk.get("Link_Type", "")
        # v6: report the DOMINANT rotational spring (about global Y) if the
        # 6-DOF vector is present, else the legacy scalar. A joint can now
        # host several links; the first one written wins, which is fine for a
        # human-readable annotation - Link.csv remains the authority.
        if "KRy_kNm_per_rad" in lk.index:
            v = float(lk["KRy_kNm_per_rad"])
            link_krot.setdefault(o, v if v > 0 else float("inf"))
        else:
            link_krot.setdefault(o, float(lk.get("K_rot_kNm_per_rad", 0.0) or 0.0))
    fem.build_joint_connections()
    mforces = {}
    for _, m in members.iterrows():
        mid = m["Member_ID"]
        for case in cases:
            mforces[(mid, case)] = fem.member_forces(mid, case)
    # ---- Joint_results ----
    jrows = []
    for _, jr in joints.iterrows():
        jid = jr["Joint_ID"]
        d = fem.dofs_of(jid)
        for case in cases:
            u = fem.U[case]; R = fem.Rreac[case]
            row = {
                "Joint_ID": jid, "X": jr["X"], "Y": jr["Y"], "Z": jr["Z"],
                "Connection_Type": jr["Connection_Type"], "Load_Case": case,
                "Disp_U1_m": u[d[0]], "Disp_U2_m": u[d[1]], "Disp_U3_m": u[d[2]],
                "Rot_R1_rad": u[d[3]], "Rot_R2_rad": u[d[4]], "Rot_R3_rad": u[d[5]],
                "React_F1_kN": R[d[0]], "React_F2_kN": R[d[1]], "React_F3_kN": R[d[2]],
                "React_M1_kNm": R[d[3]], "React_M2_kNm": R[d[4]], "React_M3_kNm": R[d[5]],
                "paired_joint_id": paired_off.get(jid, ""),
                "Link_K_rot_kNm_per_rad": link_krot.get(jid, 0.0),
                "Link_Type": link_type.get(jid, ""),
            }
            dir_forces = {dd: {"F1": 0.0, "F2": 0.0, "F3": 0.0, "M2": 0.0, "M3": 0.0}
                          for dd in ALL_DIRS}
            for direction, (mid, which) in fem.joint_conn.get(jid, {}).items():
                start, end, q = mforces[(mid, case)]
                vals = start if which == "I" else end
                dir_forces[direction]["F1"] = vals[0]
                dir_forces[direction]["F2"] = vals[1]
                dir_forces[direction]["F3"] = vals[2]
                dir_forces[direction]["M2"] = vals[4]
                dir_forces[direction]["M3"] = vals[5]
            for dd in ALL_DIRS:
                row[f"F1_{dd}_kN"]  = dir_forces[dd]["F1"]
                row[f"F2_{dd}_kN"]  = dir_forces[dd]["F2"]
                row[f"F3_{dd}_kN"]  = dir_forces[dd]["F3"]
                row[f"M2_{dd}_kNm"] = dir_forces[dd]["M2"]
                row[f"M3_{dd}_kNm"] = dir_forces[dd]["M3"]
            jrows.append(row)
    base_cols = ["Joint_ID", "X", "Y", "Z", "Connection_Type", "Load_Case",
                 "Disp_U1_m", "Disp_U2_m", "Disp_U3_m", "Rot_R1_rad", "Rot_R2_rad", "Rot_R3_rad",
                 "React_F1_kN", "React_F2_kN", "React_F3_kN", "React_M1_kNm", "React_M2_kNm", "React_M3_kNm",
                 "paired_joint_id", "Link_K_rot_kNm_per_rad", "Link_Type"]
    dir_cols = []
    for dd in ALL_DIRS:
        dir_cols += [f"F1_{dd}_kN", f"F2_{dd}_kN", f"F3_{dd}_kN", f"M2_{dd}_kNm", f"M3_{dd}_kNm"]
    jdf = pd.DataFrame(jrows)[base_cols + dir_cols]
    # ---- Member_results ----
    mrows = []
    for _, m in members.iterrows():
        mid = m["Member_ID"]
        for case in cases:
            start, end, q = mforces[(mid, case)]
            P_s, V2_s, V3_s, T_s, M2_s, M3_s = start
            P_e, V2_e, V3_e, T_e, M2_e, M3_e = end
            mrows.append({
                "Member_ID": mid, "Member_Type": m["Member_Type"],
                "Material_Type": m["Material_Type"], "Load_Case": case,
                "Axial_Start_kN": P_s, "Axial_End_kN": P_e,
                "Axial_Max_kN": max(abs(P_s), abs(P_e)),
                "Shear_V2_Start_kN": V2_s, "Shear_V2_End_kN": V2_e,
                "Shear_V2_Max_kN": max(abs(V2_s), abs(V2_e)),
                "Shear_V3_Start_kN": V3_s, "Shear_V3_End_kN": V3_e,
                "Shear_V3_Max_kN": max(abs(V3_s), abs(V3_e)),
                "Torsion_Start_kNm": T_s, "Torsion_End_kNm": T_e,
                "Moment_M2_Start_kNm": M2_s, "Moment_M2_End_kNm": M2_e,
                "Moment_M2_Max_kNm": max(abs(M2_s), abs(M2_e)),
                "Moment_M3_Start_kNm": M3_s, "Moment_M3_End_kNm": M3_e,
                "Moment_M3_Max_kNm": max(abs(M3_s), abs(M3_e)),
            })
    mdf = pd.DataFrame(mrows)
    return jdf, mdf
# v6: merge_offset_joints() and the Disp_U1_offset_m / Disp_U3_offset_m /
# Rot_R2_offset_rad columns it produced are REMOVED. They existed only to
# surface an offset joint's movement while it had no result row of its own.
# Every joint now has one, so those columns duplicated data and invited the
# reader to use the stale copy. Relative movement across a link is obtained
# by differencing the two rows - what the viewer calls "slip".

def write_results(fem, layout_folder):
    jdf, mdf = compute_results(fem)
    j_path = os.path.join(layout_folder, "Joint_results_FEM.csv")
    m_path = os.path.join(layout_folder, "Member_results_FEM.csv")
    for p in (j_path, m_path):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError as ex:
                print(f"  [warn] could not delete {p} before overwrite: {ex}")
    jdf.to_csv(j_path, index=False, mode="w")
    mdf.to_csv(m_path, index=False, mode="w")
    return jdf, mdf
# =====================================================================
#  DRIVER
# =====================================================================
def run_layout(folder, verbose=True):
    # Prefer the exact-coordinate FEM file; fall back to the legacy file.
    fem_path = os.path.join(folder, JOINT_FILE_FEM)
    use_exact = os.path.exists(fem_path)
    joints = pd.read_csv(fem_path if use_exact
                         else os.path.join(folder, "Joint_coordinate.csv"))
    members = pd.read_csv(os.path.join(folder, "Member.csv"))
    links_path = os.path.join(folder, "Link.csv")
    links = (pd.read_csv(links_path)
             if os.path.exists(links_path) and os.path.getsize(links_path) > 5
             else pd.DataFrame(columns=["Link_ID", "Link_Type",
                                        "Original_Joint_ID", "Offset_Joint_ID"]
                                       + LINK_DOF_COLS))
    if verbose:
        print(f"  Joints {len(joints)}, members {len(members)}, links {len(links)}")
        if MODEL_LINK_UZ and LINK_KZ_COL not in joints.columns:
            print(f"  [warn] MODEL_LINK_UZ=True but '{LINK_KZ_COL}' not in "
                  f"the joint file -> links stay rigid in U3 "
                  f"(run add_link_kz.py first to populate k_z).")
    if use_exact:
        if verbose:
            print(f"  [coords] {JOINT_FILE_FEM}: exact face coordinates, no snapping")
    elif REAL_COORDS:
        joints = to_real_coordinates(joints, verbose=verbose)
    fem = ScaffoldFEM(joints, members, links)
    fem.solve()
    jdf, mdf = write_results(fem, folder)
    if verbose:
        print(f"  Wrote Joint_results_FEM.csv ({len(jdf)} rows), "
              f"Member_results_FEM.csv ({len(mdf)} rows)")
    return fem
def main(argv):
    target = (argv[1] if len(argv) >= 2 and argv[1].strip() else DEFAULT_PATH)
    if not os.path.isdir(target):
        print(f"ERROR: not a directory: {target}")
        return 2
    if (os.path.exists(os.path.join(target, JOINT_FILE_FEM)) or
            os.path.exists(os.path.join(target, "Joint_coordinate.csv"))):
        print(f"Layout: {target}")
        run_layout(target)
        return 0
    layouts = sorted(os.path.join(target, d) for d in os.listdir(target)
                     if d.startswith("layout_") and
                     os.path.isdir(os.path.join(target, d)))
    if not layouts:
        print(f"No layout_* subfolders in {target}")
        return 2
    print(f"Solving {len(layouts)} layouts...")
    for fld in layouts:
        print(f"\n{os.path.basename(fld)}")
        try:
            run_layout(fld)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
    return 0
