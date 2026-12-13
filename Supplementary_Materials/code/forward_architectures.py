"""Forward A1–A7 architectures and checkpoint reconstruction.

Use ``build_model(checkpoint["config"])`` and load the saved state dictionary
strictly. The configuration, not the model ID alone, determines every module.

A1 uses analysis-connectivity graph messages. A2 adds parameter-free mean
pooling over bay and continuous-member groups after each graph stage.
A3/A4/A5 use physical, physical+bay and physical+bay+long hyperedges,
respectively. A6 removes learned type/family identities while retaining the
family channels. A7 is architecturally identical to A5; only its loss differs.

In the hypergraph models the first stage updates nodes from physical beam
and link relations. Bay/long states are then initialized from those updated
nodes; subsequent stages update both node and hyperedge states. Hierarchical
hyperedges have no handcrafted physical attributes. Attention is single-head
and operates over the family channels present at each node.

Beam and link encoders are separate in every model. Parameter names and layer
operations are retained for compatibility with the supplied v25 checkpoints.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as pyg_softmax

MODEL_SPEC_KEYS = ("backbone", "fams", "pool", "ftype", "famid", "fatt",
                   "phys", "base", "put")


FAMILIES = ("base", "link", "bay", "long")
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}
EDGE_TYPES = ("stand", "ledger", "transom", "bracing", "link",
              "bay_stand", "bay_ledger", "bay_bracing",
              "long_stand", "long_ledger", "long_bracing")
FAM_OF = {"stand": "base", "ledger": "base", "transom": "base",
          "bracing": "base", "link": "link",
          "bay_stand": "bay", "bay_ledger": "bay", "bay_bracing": "bay",
          "long_stand": "long", "long_ledger": "long", "long_bracing": "long"}
TYPE2FAM = torch.tensor([FAM_IDX[FAM_OF[t]] for t in EDGE_TYPES],
                        dtype=torch.long)
N_TYPE, N_FAM = len(EDGE_TYPES), len(FAMILIES)


def mlp(i, o, h, depth, act=nn.SiLU):
    """depth 0 = linear; depth d = d hidden layers of width h."""
    if depth <= 0:
        return nn.Linear(i, o)
    layers, d = [nn.Linear(i, h), act()], i
    for _ in range(depth - 1):
        layers += [nn.Linear(h, h), act()]
    return nn.Sequential(*layers, nn.Linear(h, o))


def _n_groups(d):
    """Total group count. PyG collates n_groups into a per-graph TENSOR, so
    int() on it raises the moment batch_size > 1 - and __inc__ has already
    offset group_index into one shared 0..sum-1 range, so the sum is what
    scatter needs."""
    n = d.n_groups
    return int(n.sum()) if torch.is_tensor(n) else int(n)


def _ln(x):
    """Parameter-free LayerNorm. Used where a trainable one would give a model
    capacity its counterpart does not have (spec 18: A2's pooling step)."""
    return F.layer_norm(x, x.shape[-1:])


class Encoders(nn.Module):
    """Node, beam and link adapters.

    Beam and link are SEPARATE because the two schemas mean different things -
    14 physical member columns versus 6 log-stiffnesses and 6 rigid flags.
    They are schema adapters, not the fine heterogeneity under test (spec 8).
    """

    def __init__(self, f_node, f_beam, f_link, h, depth):
        super().__init__()
        self.node = mlp(f_node, h, h, depth)
        self.beam = mlp(f_beam, h, h, depth)
        self.link = mlp(f_link, h, h, depth)
        self.f_beam, self.f_link = f_beam, f_link

    def relations(self, attr, etype, has_attr):
        """Encode ONLY rows that carry attributes, selected by has_attr.

        Never by testing whether values look zero: a genuine base member may
        hold a legitimate zero column. And a placeholder pushed through an MLP
        with biases would come out nonzero, which is precisely the failure
        has_attr exists to prevent (spec 10).
        """
        q = attr.new_zeros(attr.shape[0], self.node[-1].out_features
                           if isinstance(self.node, nn.Sequential)
                           else self.node.out_features)
        is_link = etype == EDGE_TYPES.index("link")
        m_beam = has_attr & ~is_link
        m_link = has_attr & is_link
        if m_beam.any():
            q[m_beam] = self.beam(attr[m_beam, :self.f_beam])
        if m_link.any():
            q[m_link] = self.link(attr[m_link, :self.f_link])
        return q


class GraphLayer(nn.Module):
    """m_{j->i} = psi_G(h_i || h_j || q_e); h_i <- LN(h_i + phi_G(mean_j m))."""

    def __init__(self, h, depth):
        super().__init__()
        self.psi = mlp(3 * h, h, h, depth)
        self.phi = mlp(h, h, h, depth)
        self.ln = nn.LayerNorm(h)

    def forward(self, x, edge_index, q_edge):
        src, dst = edge_index
        m = self.psi(torch.cat([x[dst], x[src], q_edge], dim=-1))
        agg = scatter(m, dst, dim=0, dim_size=x.shape[0], reduce="mean")
        return self.ln(x + self.phi(agg))


class GroupPool(nn.Module):
    """A2's fixed hierarchy: group mean, broadcast, residual (spec 20).

    Deliberately parameter-free - no learnable xi_P, no attention - so that
    #theta(A1) == #theta(A2) and the A1/A2 difference is the pooling itself
    rather than extra capacity.
    """

    def forward(self, x, group_index, n_groups):
        if n_groups == 0 or group_index.numel() == 0:
            return x
        gn, gg = group_index
        S = scatter(x[gn], gg, dim=0, dim_size=n_groups, reduce="mean")
        b = scatter(S[gg], gn, dim=0, dim_size=x.shape[0], reduce="mean")
        return _ln(x + b)


class HyperLayer(nn.Module):
    """One hyperedge update + incidence message (spec 14)."""

    def __init__(self, h, depth):
        super().__init__()
        self.psi_e = mlp(3 * h, h, h, depth)     # h_bar || z || r
        self.psi_m = mlp(3 * h, h, h, depth)     # h_i   || z || r
        self.ln = nn.LayerNorm(h)

    def forward(self, x, z, r, inc_node, inc_hedge, n_hedges):
        hbar = scatter(x[inc_node], inc_hedge, dim=0, dim_size=n_hedges,
                       reduce="mean")
        z = self.ln(z + self.psi_e(torch.cat([hbar, z, r], dim=-1)))
        m = self.psi_m(torch.cat([x[inc_node], z[inc_hedge], r[inc_hedge]],
                                 dim=-1))
        return z, m


class Attention(nn.Module):
    """Single-head scaled dot-product over a variable, masked key set.

    Used over the family channels present at each node. An absent family
    does not enter the softmax. A node with one active family therefore has
    attention weight one. Fine types enter through hyperedge identities, not
    through a separate type-attention layer.
    """

    def __init__(self, h, d_att, n_ident, use_ident=True):
        super().__init__()
        self.q = nn.Linear(h, d_att)
        self.k = nn.Linear(h, d_att)
        self.v = nn.Linear(h, h)


        self.u = nn.Embedding(n_ident, d_att) if use_ident else None
        self.scale = d_att ** -0.5

    def forward(self, x_node, a, owner, ident, group):
        """a[p]      channel for pair p
        owner[p]  node that pair p belongs to
        ident[p]  family identity of pair p
        group[p]  softmax group id (owning node)
        """
        _k = self.k(a) if self.u is None else self.k(a) + self.u(ident)
        s = (self.q(x_node)[owner] * _k).sum(-1) * self.scale
        beta = pyg_softmax(s, group)
        return beta.unsqueeze(-1) * self.v(a), beta


class HierInit(nn.Module):
    """phi_H: build a bay/long state from its incident node states (spec 13).

    Its input is a latent node representation, not a raw physical vector.
    Bay/long hierarchy is derived from stiffness-informed node states.
    """

    def __init__(self, h, depth):
        super().__init__()
        self.phi = mlp(h, h, h, depth)
        self.ln = nn.LayerNorm(h)

    def forward(self, x, inc_node, inc_hedge, n_hedges, r):
        hbar = scatter(x[inc_node], inc_hedge, dim=0, dim_size=n_hedges,
                       reduce="mean")
        return self.ln(self.phi(hbar) + r)


class BSPModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        h = int(cfg.get("h", 32))
        depth = int(cfg.get("depth", 2))
        d_att = int(cfg.get("d_att", 16))
        self.h, self.n_stage = h, int(cfg.get("stages", 3))
        self.backbone = cfg["backbone"]
        self.use_pool = bool(cfg["pool"])
        self.use_ftype = bool(cfg["ftype"])
        self.use_famid = bool(cfg["famid"])
        self.use_fatt = bool(cfg["fatt"])


        assert self.use_fatt == (cfg["backbone"] == "hyper"), (
            f"fatt={cfg['fatt']} with backbone={cfg['backbone']}: family "
            f"attention exists only on the hypergraph backbone")
        self.fams = tuple(cfg["fams"])
        self.fam_ids = sorted(FAM_IDX[f] for f in self.fams)

        self.enc = Encoders(int(cfg.get("f_node", 9)),
                            int(cfg.get("f_beam", 14)),
                            int(cfg.get("f_link", 12)), h, depth)


        n_out, head_depth = int(cfg.get("n_out", 3)), int(cfg.get("head_depth", 2))
        head_widths = cfg.get("head_widths", None)
        if head_widths is not None:
            head_widths = [int(w) for w in head_widths]
            assert len(head_widths) == n_out, (
                f"head_widths {head_widths} must have one width per target (n_out={n_out})")
            self.heads = nn.ModuleList([mlp(h, 1, w, head_depth) for w in head_widths])
            self.head = None
        else:
            self.head = mlp(h, n_out, h, head_depth)
            self.heads = None

        if self.backbone == "graph":
            self.glayers = nn.ModuleList(
                [GraphLayer(h, depth) for _ in range(self.n_stage)])
            self.pool = GroupPool() if self.use_pool else None
            return


        self.hyper = nn.ModuleList([HyperLayer(h, depth)
                                    for _ in range(self.n_stage)])


        d_emb = int(cfg.get("type_emb", 8))
        self.d_emb = d_emb
        if self.use_famid:
            self.fam_emb = nn.Embedding(N_FAM, d_emb)
            self.P_F = nn.Linear(d_emb, h, bias=False)
        self.hier = HierInit(h, depth)
        self.f_att = Attention(h, d_att, N_FAM, use_ident=self.use_famid)
        self.f_out = nn.Linear(h, h)
        self.ln_node = nn.ModuleList([nn.LayerNorm(h)
                                      for _ in range(self.n_stage)])
        if self.use_ftype:
            self.type_emb = nn.Embedding(N_TYPE, d_emb)
            self.P_T = nn.Linear(d_emb, h, bias=False)

    # ---------------------------------------------------------------- utils
    def _ident(self, etype):
        """r_e = P_F e_f + P_T e_tau, either term optional (spec 12).

        With BOTH off, r_e is zero: the hyperedge state and its messages are
        conditioned on physical attributes and topology alone, with no learned
        name for what kind of thing the hyperedge is.
        """
        r = torch.zeros(etype.shape[0], self.h,
                        device=etype.device, dtype=torch.float)
        if self.use_famid:
            r = r + self.P_F(self.fam_emb(TYPE2FAM.to(etype.device)[etype]))
        if self.use_ftype:
            r = r + self.P_T(self.type_emb(etype))
        return r

    def _active_edge(self, etype):
        fam = TYPE2FAM.to(etype.device)[etype]
        keep = torch.zeros_like(fam, dtype=torch.bool)
        for f in self.fam_ids:
            keep |= fam == f
        return keep

    def _channels(self, x, m, inc_node, inc_hedge, etype):
        """messages -> one channel per (node, family).

        Incidence messages are averaged within each node/family channel.
        Family attention then weights the channels present at that node.
        """
        fam = TYPE2FAM.to(etype.device)[etype][inc_hedge]
        key = inc_node * N_FAM + fam
        uk, inv = torch.unique(key, return_inverse=True)
        b = scatter(m, inv, dim=0, dim_size=uk.numel(), reduce="mean")
        return b, uk // N_FAM, uk % N_FAM

    def _readout(self, x):
        if self.heads is not None:
            return torch.cat([hd(x) for hd in self.heads], -1)
        return self.head(x)

    # -------------------------------------------------------------- forward
    def forward(self, d, return_attn=False):
        x = self.enc.node(d.x)
        q = self.enc.relations(d.hyperedge_attr, d.hyperedge_type,
                               d.hyperedge_has_attr)

        if self.backbone == "graph":
            qe = q[d.edge_hedge]
            for s in range(self.n_stage):
                x = self.glayers[s](x, d.edge_index, qe)
                if self.pool is not None:
                    x = self.pool(x, d.group_index, _n_groups(d))
            return self._readout(x)

        et = d.hyperedge_type
        n_h = int(d.hyperedge_attr.shape[0])
        r = self._ident(et)
        z = torch.zeros_like(r)
        phys = d.hyperedge_has_attr
        z[phys] = F.layer_norm(q[phys] + r[phys], (self.h,))

        inc_n, inc_h = d.hyperedge_index
        act_edge = self._active_edge(et)
        is_phys = phys
        attn = []

        for s in range(self.n_stage):
            if s == 0:
                sel_e = act_edge & is_phys          # stage 0: base/link only
            else:
                sel_e = act_edge
            sel_i = sel_e[inc_h]
            if s == 1:
                # ---- create bay/long states from the updated nodes --------
                hier = act_edge & ~is_phys
                if hier.any():
                    hi = hier[inc_h]
                    z_new = self.hier(x, inc_n[hi], inc_h[hi], n_h, r)
                    z = torch.where(hier.unsqueeze(-1), z_new, z)
            zz, m = self.hyper[s](x, z, r, inc_n[sel_i], inc_h[sel_i], n_h)
            z = torch.where(sel_e.unsqueeze(-1), zz, z)
            b, owner, fam = self._channels(x, m, inc_n[sel_i], inc_h[sel_i], et)
            v, gamma = self.f_att(x, b, owner, fam,
                                  torch.unique(owner, return_inverse=True)[1])
            dh = scatter(v, owner, dim=0, dim_size=x.shape[0], reduce="sum")
            x = self.ln_node[s](x + self.f_out(dh))
            if return_attn:
                attn.append(dict(stage=s, owner=owner.detach(),
                                 fam=fam.detach(), gamma=gamma.detach()))
        out = self._readout(x)
        return (out, attn) if return_attn else out


def build_model(cfg):


    missing = [k for k in ("backbone", "fams", "pool", "ftype", "famid", "fatt")
               if k not in cfg]
    if missing:
        raise KeyError(f"model config missing {missing}")
    return BSPModel(cfg)


def param_counts(net):
    tot = sum(p.numel() for p in net.parameters())
    return dict(total=tot,
                trainable=sum(p.numel() for p in net.parameters()
                              if p.requires_grad))
