"""Read-only FEM bridge for the inverse-model comparison GUI.

The input joint coordinates must be the same FEM coordinates used for training
and for the reference results. No snapping, merging, CSV export or input-file
mutation is performed here. The authoritative solver supplies axes, assembly,
restraints and applied-load conventions; its all-cases ``solve`` method is not
called because it would reassemble and discard our stiffness replacements.

The inverse model supplies EA [kN], EI [kN m^2] and selected finite link springs.
A predicted beam uses the training circular-tube closure Iy=Iz, J=2I,
GA=EA/(2(1+nu)), GJ=EI/(1+nu). This does not require fitting E or thickness.
Unpredicted members and link components retain their original CSV properties.
Optional load overrides must be APPLIED loads. A caller reconstructing loads
from predicted net forces S=F+R must use S only on free DOFs and choose a known
applied-load convention on restrained DOFs; raw support S is not applied F.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

LINK_TARGET_COLUMNS = (
    "KUx_kN_per_m",
    "KUz_kN_per_m",
    "KRy_kNm_per_rad",
)


def _require_columns(frame, columns, label):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def _identifiers(frame, column, label, unique=False):
    values = frame[column]
    if values.isna().any():
        raise ValueError(f"{label}.{column} contains missing IDs")
    values = values.astype(str)
    if values.str.strip().eq("").any():
        raise ValueError(f"{label}.{column} contains empty IDs")
    if unique and values.duplicated().any():
        raise ValueError(f"{label}.{column} contains duplicate IDs")
    frame[column] = values


def _finite_numeric(frame, columns, label, positive=False):
    for column in columns:
        try:
            values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}.{column} must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{label}.{column} contains non-finite values")
        if positive and np.any(values <= 0):
            raise ValueError(f"{label}.{column} must be strictly positive")
        frame[column] = values


def _positive_scalar(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return result


class FEMBridge:
    """Solve original and inverse-predicted stiffnesses without writing files.

    ``solve`` accepts pandas DataFrames. IDs are converted to strings on private
    copies. Beam overrides map Member_ID to ``(EA, EI)``. Link overrides map
    Link_ID to a dictionary of exact names from ``LINK_TARGET_COLUMNS``.
    Only originally finite positive link components can be replaced: a rigid
    sentinel is a constraint, not a spring target.
    """

    def __init__(self, solver_path, nu=0.35, kappa=0.5):
        self.solver_path = Path(solver_path).resolve()
        self.nu = float(nu)
        self.kappa = _positive_scalar(kappa, "kappa")
        if not np.isfinite(self.nu) or not -1.0 < self.nu < 0.5:
            raise ValueError("nu must be finite and between -1 and 0.5")
        if not self.solver_path.is_file():
            raise FileNotFoundError(f"FEM solver not found: {self.solver_path}")

        # Execute a trusted local solver privately. Unlike import machinery this
        # does not create __pycache__ beside the reference file or call __main__.
        module = ModuleType("_bsp_inverse_gui_reference_solver")
        module.__file__ = str(self.solver_path)
        source = self.solver_path.read_text(encoding="utf-8-sig")
        exec(compile(source, str(self.solver_path), "exec"), module.__dict__)
        required = (
            "ScaffoldFEM",
            "beam_stiffness_local",
            "LOAD_CASES",
            "LOAD_COLS",
            "COMBOS",
            "LINK_DOF_COLS",
        )
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            raise ValueError(f"Incompatible FEM solver; missing: {', '.join(missing)}")
        if getattr(module, "USE_MEMBER_RELEASES", False):
            raise ValueError("This bridge requires the no-member-release solver configuration")
        module.POISSON = self.nu
        module.SHEAR_KAPPA = self.kappa
        self._solver = module

    def local_stiffness(self, EA, EI, length):
        """Return the training-equivalent circular-tube 12x12 local matrix."""
        EA = _positive_scalar(EA, "beam EA")
        EI = _positive_scalar(EI, "beam EI")
        length = _positive_scalar(length, "beam length")
        # Effective arguments reproduce rigidity products algebraically. They
        # are not a change to the physical CSV material/section properties.
        matrix = self._solver.beam_stiffness_local(
            E=1.0,
            G=1.0 / (2.0 * (1.0 + self.nu)),
            A=EA,
            Iy=EI,
            Iz=EI,
            J=2.0 * EI,
            L=length,
            kappa=self.kappa,
        )
        if not np.isfinite(matrix).all():
            raise ValueError("Predicted beam stiffness overflowed; check its physical units/range")
        return matrix

    def _prepare(self, joints, members, links, factors):
        frames = (joints, members, links)
        if not all(isinstance(frame, pd.DataFrame) for frame in frames):
            raise TypeError("joints, members and links must be pandas DataFrames")
        j, m, lk = [frame.copy(deep=True).reset_index(drop=True) for frame in frames]
        _require_columns(j, ["Joint_ID", "X", "Y", "Z"], "joints")
        _require_columns(
            m,
            [
                "Member_ID",
                "Start_Joint_ID",
                "End_Joint_ID",
                "Elastic_Modulus_MPa",
                "Diameter_mm",
                "Thickness_mm",
            ],
            "members",
        )
        _require_columns(
            lk,
            ["Link_ID", "Original_Joint_ID", "Offset_Joint_ID", *self._solver.LINK_DOF_COLS],
            "links",
        )
        if j.empty or m.empty:
            raise ValueError("A FEM solve needs at least one joint and one member")
        for frame, column, label in (
            (j, "Joint_ID", "joints"),
            (m, "Member_ID", "members"),
            (lk, "Link_ID", "links"),
        ):
            _identifiers(frame, column, label, unique=True)
        known = set(j["Joint_ID"])
        for frame, columns, label in (
            (m, ["Start_Joint_ID", "End_Joint_ID"], "members"),
            (lk, ["Original_Joint_ID", "Offset_Joint_ID"], "links"),
        ):
            for column in columns:
                _identifiers(frame, column, label)
                unknown = set(frame[column]) - known
                if unknown:
                    raise ValueError(
                        f"{label}.{column} references unknown joint IDs: {sorted(unknown)[:5]}"
                    )
            if frame[columns[0]].eq(frame[columns[1]]).any():
                raise ValueError(f"{label} contains an element with identical endpoint IDs")

        _finite_numeric(j, ["X", "Y", "Z"], "joints")
        _finite_numeric(
            m, ["Elastic_Modulus_MPa", "Diameter_mm", "Thickness_mm"], "members", positive=True
        )
        _finite_numeric(lk, self._solver.LINK_DOF_COLS, "links")
        xyz = j.set_index("Joint_ID")[["X", "Y", "Z"]]
        delta = xyz.loc[m["End_Joint_ID"]].to_numpy() - xyz.loc[m["Start_Joint_ID"]].to_numpy()
        if np.any(np.linalg.norm(delta, axis=1) < 1e-12):
            raise ValueError(
                "members contains a zero-length member in the supplied FEM coordinates"
            )

        # Strict here: a missing active load column must not silently become a
        # zero-load reference solve. Inactive load columns are not required.
        load_columns = [self._solver.LOAD_COLS[c] for c, f in factors.items() if f != 0]
        _require_columns(j, load_columns, "joints")
        _finite_numeric(j, load_columns, "joints")
        if "has_putlog" in j:
            _finite_numeric(j, ["has_putlog"], "joints")
            if not j["has_putlog"].isin([0, 1]).all():
                raise ValueError("joints.has_putlog must contain only 0 or 1")
        for column in ("restrain_U1", "restrain_U2", "restrain_U3"):
            if column in j:
                # Missing flags have the exact per-column solver defaults.
                default = 1 if column == "restrain_U2" else 0
                j[column] = j[column].fillna(default)
                _finite_numeric(j, [column], "joints")
                if not j[column].isin([0, 1]).all():
                    raise ValueError(f"joints.{column} must contain only 0 or 1")
        return j, m, lk

    def solve(
        self,
        joints,
        members,
        links,
        case,
        beam_overrides=None,
        link_overrides=None,
        applied_load_overrides=None,
    ):
        """Return full 6-DOF response for selected-case loads plus optional replacements.

        Arrays follow the input joint row order; order is [U1,U2,U3,R1,R2,R3].
        Displacements are m/rad, loads and reactions are kN/kNm. Reactions are
        K*u-F on restrained rows and zero on free rows. ``relative_residual``
        is a numerical free-row solve check, not a unit-balanced physics loss.

        ``applied_load_overrides`` maps Joint_ID to a finite vector of exactly
        six values [Fx,Fy,Fz,Mx,My,Mz] in kN/kNm. Each supplied vector replaces
        that node's entire applied-load row, by ID rather than row/position.
        All-zero vectors are allowed. Unlisted nodes retain CSV case loads.
        This method does not reinterpret net S as applied F or decompose it;
        the caller is responsible for constructing valid applied overrides.
        """
        solver = self._solver
        if case in solver.COMBOS:
            factors = solver.COMBOS[case]
        elif case in solver.LOAD_CASES:
            factors = {case: 1.0}
        else:
            raise ValueError(f"Unknown load case: {case!r}")
        beam_overrides = {} if beam_overrides is None else beam_overrides
        link_overrides = {} if link_overrides is None else link_overrides
        applied_load_overrides = {} if applied_load_overrides is None else applied_load_overrides
        if not isinstance(beam_overrides, Mapping) or not isinstance(link_overrides, Mapping):
            raise TypeError("Stiffness overrides must be dictionaries keyed by element ID")
        if not isinstance(applied_load_overrides, Mapping):
            raise TypeError("Applied-load overrides must be a dictionary keyed by joint ID")
        j, m, lk = self._prepare(joints, members, links, factors)
        joint_ids = set(j["Joint_ID"])
        applied_values = {}
        for original_id, values in applied_load_overrides.items():
            jid = str(original_id)
            if jid not in joint_ids:
                raise ValueError(f"Unknown applied-load override joint ID: {jid}")
            if jid in applied_values:
                raise ValueError(f"Duplicate applied-load joint ID after string conversion: {jid}")
            try:
                vector = np.array(values, dtype=float, copy=True)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Joint {jid} applied load must be a finite six-value vector"
                ) from exc
            if vector.shape != (6,) or not np.isfinite(vector).all():
                raise ValueError(f"Joint {jid} applied load must be a finite six-value vector")
            applied_values[jid] = vector
        member_ids = set(m["Member_ID"])
        beam_values = {}
        for original_id, values in beam_overrides.items():
            mid = str(original_id)
            if mid not in member_ids:
                raise ValueError(f"Unknown member override ID: {mid}")
            try:
                EA, EI = values
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Member {mid} needs exactly (EA, EI)") from exc
            if mid in beam_values:
                raise ValueError(f"Duplicate member override ID after string conversion: {mid}")
            beam_values[mid] = (
                _positive_scalar(EA, f"{mid} EA"),
                _positive_scalar(EI, f"{mid} EI"),
            )
        link_rows = {lid: i for i, lid in enumerate(lk["Link_ID"])}
        seen = set()
        for original_id, values in link_overrides.items():
            lid = str(original_id)
            if lid not in link_rows:
                raise ValueError(f"Unknown link override ID: {lid}")
            if lid in seen:
                raise ValueError(f"Duplicate link override ID after string conversion: {lid}")
            seen.add(lid)
            if not isinstance(values, Mapping):
                raise ValueError(f"Link {lid} override must map exact CSV column names to values")
            row = link_rows[lid]
            for column, value in values.items():
                if column not in LINK_TARGET_COLUMNS:
                    raise ValueError(f"Unsupported link target: {column!r}")
                if lk.at[row, column] <= 0:
                    raise ValueError(
                        f"Link {lid} {column} is rigid and cannot be replaced by a spring prediction"
                    )
                lk.at[row, column] = _positive_scalar(value, f"{lid} {column}")

        fem = solver.ScaffoldFEM(j, m, lk)
        fem.assemble()
        if beam_values:
            rows, columns, entries = [], [], []
            for mid, (EA, EI) in beam_values.items():
                cache = fem.member_cache[mid]
                predicted = self.local_stiffness(EA, EI, cache["L"])
                delta = cache["T"].T @ (predicted - cache["Kl"]) @ cache["T"]
                dofs = np.asarray(fem.dofs_of(cache["j1"]) + fem.dofs_of(cache["j2"]))
                rows.extend(np.repeat(dofs, 12))
                columns.extend(np.tile(dofs, 12))
                entries.extend(delta.ravel())
                cache["Kl"] = predicted
            fem.K = (fem.K + coo_matrix((entries, (rows, columns)), shape=fem.K.shape)).tocsc()
        if not np.isfinite(fem.K.data).all():
            raise ValueError("Assembled FEM stiffness contains non-finite values")
        restrained = fem.restraints()
        free = np.flatnonzero(~restrained)
        loads = np.zeros(fem.ndof, dtype=float)
        for base_case, factor in factors.items():
            loads += factor * fem.load_vector(base_case)
        load_rows = loads.reshape(len(j), 6)
        for jid, vector in applied_values.items():
            load_rows[fem.jindex[jid], :] = vector
        u = np.zeros(fem.ndof, dtype=float)
        if free.size:
            try:
                factorization = splu(fem.K[free][:, free].tocsc())
                u[free] = factorization.solve(loads[free])
            except RuntimeError as exc:
                raise RuntimeError(
                    "FEM stiffness cannot be solved; check supports, connectivity and predicted stiffness ranges"
                ) from exc
        net_forces = fem.K @ u
        imbalance = net_forces - loads
        reactions = np.zeros(fem.ndof, dtype=float)
        reactions[restrained] = imbalance[restrained]
        relative_residual = float(
            np.linalg.norm(imbalance[free]) / max(np.linalg.norm(loads[free]), np.finfo(float).eps)
        )
        if (
            not np.isfinite(u).all()
            or not np.isfinite(reactions).all()
            or not np.isfinite(relative_residual)
        ):
            raise RuntimeError(
                "FEM solve produced non-finite results; inspect the predicted stiffness range"
            )
        n = len(j)
        return {
            "joint_ids": j["Joint_ID"].tolist(),
            "u": u.reshape(n, 6),
            "reactions": reactions.reshape(n, 6),
            "loads": loads.reshape(n, 6),
            "net_forces": net_forces.reshape(n, 6),
            "restraints": restrained.reshape(n, 6),
            "relative_residual": relative_residual,
        }
