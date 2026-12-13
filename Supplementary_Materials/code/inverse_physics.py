"""inverse_physics.py - differentiable group + node equilibrium for the inverse task.

Everything is a torch function of the PREDICTED stiffnesses and forces; the
measured responses, geometry and group ids are constants.

    rows = equilibrium_rows(d, EA, EI, k_link, S_hat, nu, kappa, eps)
    L_eq = sum_q w_q * rows["rho"][rows["row_valid"][:, q], q].pow(2).mean()

Group rows (spec 11.1-11.3): sum the node equations over every group of nodes
joined by links or out-of-plane members. Link and transom forces cancel exactly,
so only in-plane members (standards, ledgers, bracing) and the predicted S remain.
Node rows (spec 11.3a): a single node's equation, used where every incident link
component in that row is predicted and no out-of-plane member touches the node.
When every node of a group has a valid node row the group row is their sum and
is dropped (k + 1 independent equations per group, never more).

Relative residual (spec 11.5): rho = r / (sum |terms| + eps), denominator NOT
detached. Scaling all predictions by c gives c*r/(c*sum|terms| + eps), which
is approximately scale-invariant only when the terms dominate fixed eps.
At very small scales it tends to zero; supervised targets anchor the scale.

Member forces replicate BSP_Fem_Solver.beam_stiffness_local (Timoshenko,
Iy = Iz = I, J = 2I, G = E / (2(1+nu))) with EA and EI as the free quantities:
    GA = EA / (2(1+nu)),  GJ = EI / (1+nu),  Phi = 12 EI / (kappa GA L^2).
"""

from __future__ import annotations

import math, torch
from torch_geometric.utils import scatter

NU, KAPPA = 0.35, 0.5
IN_DOF = [0, 2, 4, 6, 8, 10]  # U1, U3, R2 at end I and end J inside the 12-vector
ROW_DOF = [0, 2, 4]  # Fx, Fz, My rows of one end
RESP_TO_DOF = {0: 0, 1: 2, 2: 4}  # resp column (U1,U3,R2) -> 6-dof slot


def masked_exp(log_values, mask):
    """Decode used log stiffnesses safely, leaving unused entries exactly zero.

    ``log_values`` is a floating Tensor and ``mask`` is a Boolean Tensor with
    exactly the same shape and device. Valid values retain the input dtype
    and the ordinary ``torch.exp`` result; there is no clipping or precision
    change. Masking happens BEFORE exponentiation, so unused log values such
    as 100, +/-inf or NaN cannot produce an inf*0 backward calculation.
    Unused entries also have exactly zero gradient with respect to log_values.

    A used prediction whose exponential is non-finite or zero (including
    overflow/underflow) raises ValueError. Such predictions must not silently
    reach equilibrium calculations, optimizer updates or exported results.
    Empty and all-false masks are valid and return zeros.
    """
    if not torch.is_tensor(log_values) or not log_values.is_floating_point():
        raise TypeError("log_values must be a floating-point Tensor")
    if not torch.is_tensor(mask) or mask.dtype != torch.bool:
        raise TypeError("mask must be a Boolean Tensor")
    if mask.shape != log_values.shape:
        raise ValueError("mask and log_values must have exactly the same shape")
    if mask.device != log_values.device:
        raise ValueError("mask and log_values must be on the same device")
    zero = torch.zeros_like(log_values)
    safe_log = torch.where(mask, log_values, zero)
    decoded = torch.exp(safe_log)
    used = decoded[mask]
    if not bool((torch.isfinite(used) & (used > 0)).all()):
        raise ValueError(
            "Used stiffness predictions must decode to positive finite values; "
            "check log predictions for non-finite values, overflow or underflow"
        )
    return torch.where(mask, decoded, zero)


def timoshenko_local(EA, EI, L, nu=NU, kappa=KAPPA):
    """[B,12,12] local stiffness for a circular tube, from EA and EI only."""
    B = EA.shape[0]
    dt = EA.dtype
    dev = EA.device
    K = torch.zeros(B, 12, 12, dtype=dt, device=dev)
    GA = EA / (2 * (1 + nu))
    GJ = EI / (1 + nu)
    ea_L = EA / L
    gj_L = GJ / L
    Phi = 12 * EI / (kappa * GA * L * L)
    f = EI / ((1 + Phi) * L**3)
    b = 6 * f * L
    c4 = (4 + Phi) * f * L * L
    c2 = (2 - Phi) * f * L * L

    def put(i, j, v):
        K[:, i, j] = K[:, i, j] + v

    put(0, 0, ea_L)
    put(6, 6, ea_L)
    put(0, 6, -ea_L)
    put(6, 0, -ea_L)
    put(3, 3, gj_L)
    put(9, 9, gj_L)
    put(3, 9, -gj_L)
    put(9, 3, -gj_L)
    # bending about local z: v(1), theta_z(5), v(7), theta_z(11)
    put(1, 1, 12 * f)
    put(7, 7, 12 * f)
    put(1, 7, -12 * f)
    put(7, 1, -12 * f)
    put(1, 5, b)
    put(5, 1, b)
    put(1, 11, b)
    put(11, 1, b)
    put(7, 5, -b)
    put(5, 7, -b)
    put(7, 11, -b)
    put(11, 7, -b)
    put(5, 5, c4)
    put(11, 11, c4)
    put(5, 11, c2)
    put(11, 5, c2)
    # bending about local y: w(2), theta_y(4), w(8), theta_y(10)
    put(2, 2, 12 * f)
    put(8, 8, 12 * f)
    put(2, 8, -12 * f)
    put(8, 2, -12 * f)
    put(2, 4, -b)
    put(4, 2, -b)
    put(2, 10, -b)
    put(10, 2, -b)
    put(8, 4, b)
    put(4, 8, b)
    put(8, 10, b)
    put(10, 8, b)
    put(4, 4, c4)
    put(10, 10, c4)
    put(4, 10, c2)
    put(10, 4, c2)
    return K


def expand_T(R):
    """[B,3,3] rotation rows -> [B,12,12] block diagonal."""
    B = R.shape[0]
    T = torch.zeros(B, 12, 12, dtype=R.dtype, device=R.device)
    for i in range(4):
        T[:, 3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = R
    return T


def member_end_forces(EA, EI, L, R, resp_I, resp_J, nu=NU, kappa=KAPPA):
    """Global end forces [B,12] = T^T K_l T u_e with U2, R1, R3 set to zero.
    resp_* are [B,3] measured (U1, U3, R2)."""
    B = EA.shape[0]
    u = torch.zeros(B, 12, dtype=EA.dtype, device=EA.device)
    u[:, 0] = resp_I[:, 0]
    u[:, 2] = resp_I[:, 1]
    u[:, 4] = resp_I[:, 2]
    u[:, 6] = resp_J[:, 0]
    u[:, 8] = resp_J[:, 1]
    u[:, 10] = resp_J[:, 2]
    T = expand_T(R)
    Kl = timoshenko_local(EA, EI, L, nu, kappa)
    Kg = T.transpose(1, 2) @ Kl @ T
    return torch.einsum("bij,bj->bi", Kg, u)


def equilibrium_rows(
    d, EA, EI, k_link, S_hat, nu=NU, kappa=KAPPA, eps=(1e-5, 1e-5, 1e-5), dtype=torch.float64
):
    """All equilibrium rows for one (possibly batched) graph.

    EA, EI   [B]    predicted, physical (kN, kN m2), only in-plane rows are used
    k_link   [J,3]  predicted, physical (kN/m, kN/m, kN m/rad); only link_mask entries used
    S_hat    [N,2]  predicted net force Sx, Sz (kN)
    Returns dict with
      rho        [n_rows, 3]  relative residual per row (group rows then node rows)
      r, denom   raw residual and its scale
      row_valid  [n_rows, 3]  which (row, component) entries are scored
      row_kind   [n_rows]     0 = group row, 1 = node row;  row_owner [n_rows] group / node id
    """
    dev = EA.device
    N = d.x.shape[0]
    ngrp = int(d.n_groups.sum()) if torch.is_tensor(d.n_groups) else int(d.n_groups)
    gid = d.group_id
    resp = d.resp.to(dtype)
    R = d.beam_R.to(dtype)
    L = d.beam_L.to(dtype)
    EA = EA.to(dtype)
    EI = EI.to(dtype)
    k_link = k_link.to(dtype)
    S_hat = S_hat.to(dtype)

    # ---- in-plane member end forces -> node sums -----------------------------------
    ip = d.beam_inplane
    a, b = d.beam_end[ip, 0], d.beam_end[ip, 1]
    f = member_end_forces(EA[ip], EI[ip], L[ip], R[ip], resp[a], resp[b], nu, kappa)
    fI, fJ = f[:, ROW_DOF], f[:, [6, 8, 10]]
    G = scatter(fI, a, 0, dim_size=N, reduce="sum") + scatter(fJ, b, 0, dim_size=N, reduce="sum")
    Gabs = scatter(fI.abs(), a, 0, dim_size=N, reduce="sum") + scatter(
        fJ.abs(), b, 0, dim_size=N, reduce="sum"
    )

    # ---- predicted link forces (node rows only) --------------------------------------
    la, lb = d.link_end[:, 0], d.link_end[:, 1]
    du = resp[la] - resp[lb]  # [J,3] (U1, U3, R2)
    fl = torch.where(d.link_mask, k_link * du, torch.zeros_like(du))
    Lf = scatter(fl, la, 0, dim_size=N, reduce="sum") - scatter(fl, lb, 0, dim_size=N, reduce="sum")
    Labs = scatter(fl.abs(), la, 0, dim_size=N, reduce="sum") + scatter(
        fl.abs(), lb, 0, dim_size=N, reduce="sum"
    )

    # ---- right-hand side: S (Fx, Fz), 0 (My) ------------------------------------------
    S3 = torch.cat([S_hat, torch.zeros(N, 1, dtype=dtype, device=dev)], 1)

    # ---- group rows -----------------------------------------------------------------------
    gG = scatter(G, gid, 0, dim_size=ngrp, reduce="sum")
    gS = scatter(S3, gid, 0, dim_size=ngrp, reduce="sum")
    gD = scatter(Gabs + S3.abs(), gid, 0, dim_size=ngrp, reduce="sum")
    r_g = gG - gS
    size = scatter(torch.ones(N, dtype=torch.long, device=dev), gid, 0, dim_size=ngrp, reduce="sum")
    kval = scatter(d.node_row_valid.long(), gid, 0, dim_size=ngrp, reduce="sum")  # [G,3]
    grp_valid = kval < size.unsqueeze(1)  # drop the group row when it is the sum of node rows

    # ---- node rows -------------------------------------------------------------------------
    r_n = G + Lf - S3
    nD = Gabs + Labs + S3.abs()

    eps_t = torch.tensor(eps, dtype=dtype, device=dev)
    rho_g = r_g / (gD + eps_t)
    rho_n = r_n / (nD + eps_t)
    return dict(
        rho=torch.cat([rho_g, rho_n]),
        r=torch.cat([r_g, r_n]),
        denom=torch.cat([gD, nD]),
        row_valid=torch.cat([grp_valid, d.node_row_valid]),
        row_kind=torch.cat(
            [
                torch.zeros(ngrp, dtype=torch.long, device=dev),
                torch.ones(N, dtype=torch.long, device=dev),
            ]
        ),
        row_owner=torch.cat([torch.arange(ngrp, device=dev), torch.arange(N, device=dev)]),
        group_size=size,
        n_groups=ngrp,
    )


def physics_loss(rows, w=(1.0, 1.0, 1.0)):
    """sum_q w_q mean_rows rho^2 over valid entries (returns 0 if a component has none)."""
    tot = rows["rho"].new_zeros(())
    parts = []
    for q in range(3):
        v = rows["row_valid"][:, q]
        lq = rows["rho"][v, q].pow(2).mean() if v.any() else rows["rho"].new_zeros(())
        parts.append(lq)
        tot = tot + w[q] * lq
    return tot, parts


def truth_values(d, S=None):
    """TRUE EA, EI, link k and S from the label tensors (for audits only)."""
    EA = torch.exp(d.beam_y[:, 0].double())
    EI = torch.exp(d.beam_y[:, 1].double())
    k = d.link_k_true.double().clamp(min=0)
    Sx = d.force_y[:, 0].double()
    Sz = d.force_y[:, 1].double()
    return EA, EI, k, torch.stack([Sx, Sz], 1)
