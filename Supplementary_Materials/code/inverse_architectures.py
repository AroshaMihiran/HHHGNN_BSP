"""inverse_architectures.py - inverse A1 / A5 / A7: backbone + beam, link and force heads.

Uses the shared forward layers (Encoders, GraphLayer, HyperLayer, HierInit,
family Attention). The final node states h and relation states (q for A1,
z for A5/A7) feed three relation/node decoders:

    c_e = [ (h_i + h_j)/2 || |h_i - h_j| || v_e || delta_e ]      per physical relation
    beam head  : 3H + 4 -> H -> 2    (ln EA, ln EI)      masked to in-plane members
    link head  : 3H + 3 -> H -> 3    (ln KUx, ln KUz, ln KRy)  masked per component
    force head : H -> H -> 2         (Sx, Sz)

A5 and A7 are built identically; the trainer decides whether the physics loss is on.

    net = build_inverse_model(cfg)     # cfg: INVERSE_SPEC[model] + dims
    out = net(batch)                   # dict(beam=[B,2], link=[J,3], force=[N,2])  (normalised space)
"""

from __future__ import annotations

import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.utils import scatter

from forward_architectures import (
    BSPModel,
    Encoders,
    GraphLayer,
    HyperLayer,
    Attention,
    HierInit,
    mlp,
    TYPE2FAM,
    N_FAM,
    N_TYPE,
    EDGE_TYPES,
    FAM_IDX,
)

INVERSE_SPEC_KEYS = ("backbone", "fams", "pool", "ftype", "famid", "fatt", "phys")

INVERSE_SPEC = {
    "A1": dict(
        name="A1_graph",
        backbone="graph",
        fams=("base", "link"),
        pool=False,
        ftype=False,
        famid=False,
        fatt=False,
        phys=False,
    ),
    "A5": dict(
        name="A5_hetero_full",
        backbone="hyper",
        fams=("base", "link", "bay", "long"),
        pool=False,
        ftype=True,
        famid=True,
        fatt=True,
        phys=False,
    ),
    "A7": dict(
        name="A7_hetero_full_phys",
        backbone="hyper",
        fams=("base", "link", "bay", "long"),
        pool=False,
        ftype=True,
        famid=True,
        fatt=True,
        phys=True,
    ),
}
_a5 = {k: v for k, v in INVERSE_SPEC["A5"].items() if k not in ("name", "phys")}
_a7 = {k: v for k, v in INVERSE_SPEC["A7"].items() if k not in ("name", "phys")}
assert _a5 == _a7, "A5/A7 must differ only in the physics flag"

BEAM_DEF_DIMS = [5, 6, 7, 8]
LINK_DEF_DIMS = [6, 7, 8]


class InverseBackbone(BSPModel):
    """The A1 / A5 message-passing backbone without a displacement decoder. forward()
    returns (h_final [N,H], v [M,H]) where v is q (graph) or z (hyper) per hyperedge."""

    def __init__(self, cfg):
        cfg = dict(cfg)
        cfg.setdefault("n_out", 1)
        cfg.setdefault("head_depth", 0)
        super().__init__(cfg)
        self.head = nn.Identity()  # the inverse heads live in InverseModel

    def forward(self, d, return_attn=False):
        x = self.enc.node(d.x)
        q = self.enc.relations(d.hyperedge_attr, d.hyperedge_type, d.hyperedge_has_attr)
        if self.backbone == "graph":
            qe = q[d.edge_hedge]
            for s in range(self.n_stage):
                x = self.glayers[s](x, d.edge_index, qe)
            return (x, q, []) if return_attn else (x, q)

        et = d.hyperedge_type
        n_h = int(d.hyperedge_attr.shape[0])
        r = self._ident(et)
        z = torch.zeros_like(r)
        phys = d.hyperedge_has_attr
        z[phys] = F.layer_norm(q[phys] + r[phys], (self.h,))
        inc_n, inc_h = d.hyperedge_index
        act_edge = self._active_edge(et)
        attn = []
        for s in range(self.n_stage):
            sel_e = (act_edge & phys) if s == 0 else act_edge
            sel_i = sel_e[inc_h]
            if s == 1:
                hier = act_edge & ~phys
                if hier.any():
                    hi = hier[inc_h]
                    z_new = self.hier(x, inc_n[hi], inc_h[hi], n_h, r)
                    z = torch.where(hier.unsqueeze(-1), z_new, z)
            zz, m = self.hyper[s](x, z, r, inc_n[sel_i], inc_h[sel_i], n_h)
            z = torch.where(sel_e.unsqueeze(-1), zz, z)
            b, owner, fam = self._channels(x, m, inc_n[sel_i], inc_h[sel_i], et)
            v, gamma = self.f_att(x, b, owner, fam, torch.unique(owner, return_inverse=True)[1])
            dh = scatter(v, owner, dim=0, dim_size=x.shape[0], reduce="sum")
            x = self.ln_node[s](x + self.f_out(dh))
            if return_attn:
                attn.append(
                    dict(stage=s, owner=owner.detach(), fam=fam.detach(), gamma=gamma.detach())
                )
        return (x, z, attn) if return_attn else (x, z)


INVERSE_DEFAULTS = dict(
    h=64, depth=1, d_att=16, type_emb=16, stages=3, f_node=9, f_beam=9, f_link=9
)


class InverseModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cfg = {
            **INVERSE_DEFAULTS,
            **dict(cfg),
        }  # one set of defaults for backbone AND heads (never BSPModel's 32/14/12)
        self.cfg = dict(cfg)
        h = int(cfg["h"])
        depth = int(cfg["depth"])
        self.backbone = InverseBackbone(cfg)
        n_bdef, n_ldef = len(BEAM_DEF_DIMS), len(LINK_DEF_DIMS)
        self.beam_head = mlp(3 * h + n_bdef, 2, h, depth)
        self.link_head = mlp(3 * h + n_ldef, 3, h, depth)
        self.force_head = mlp(h, 2, h, depth)

    @staticmethod
    def _pair(x, ends, v, extra):
        hi, hj = x[ends[:, 0]], x[ends[:, 1]]
        return torch.cat([(hi + hj) / 2, (hi - hj).abs(), v, extra], dim=-1)

    def forward(self, d, return_attn=False):
        res = self.backbone(d, return_attn=return_attn)
        x, v = res[0], res[1]
        cb = self._pair(
            x, d.beam_end, v[d.beam_hedge], d.hyperedge_attr[d.beam_hedge][:, BEAM_DEF_DIMS]
        )
        cl = self._pair(
            x, d.link_end, v[d.link_hedge], d.hyperedge_attr[d.link_hedge][:, LINK_DEF_DIMS]
        )
        out = dict(beam=self.beam_head(cb), link=self.link_head(cl), force=self.force_head(x))
        if return_attn:
            out["attn"] = res[2]
        return out


def build_inverse_model(cfg):
    missing = [k for k in INVERSE_SPEC_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"inverse model config missing {missing}")
    if cfg.get("task_kind", "inverse") != "inverse":
        raise ValueError("not an inverse config")
    return InverseModel(cfg)


def param_counts(net):
    tot = sum(p.numel() for p in net.parameters())
    return dict(
        total=tot,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        backbone=sum(p.numel() for p in net.backbone.parameters()),
        heads=sum(
            p.numel()
            for m in (net.beam_head, net.link_head, net.force_head)
            for p in m.parameters()
        ),
    )
