from __future__ import annotations

import math


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import (  # type: ignore
            GCNConv,
            GINEConv,
            global_add_pool,
            global_mean_pool,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "PyTorch + torch-geometric are required for GNN models."
        ) from exc
    return torch, nn, F, GCNConv, GINEConv, global_add_pool, global_mean_pool


def _radius_graph_pure(pos, r, batch, loop=False):
    """Pure-PyTorch radius graph; fallback when pyg-lib is unavailable."""
    import torch
    rows, cols = [], []
    offset = 0
    for b in batch.unique():
        mask = batch == b
        sub = pos[mask]
        n = sub.shape[0]
        diff = sub.unsqueeze(0) - sub.unsqueeze(1)   # [n, n, 3]
        dist = diff.norm(dim=-1)                      # [n, n]
        adj = (dist <= r) if loop else ((dist <= r) & (dist > 0))
        src, dst = adj.nonzero(as_tuple=True)
        rows.append(src + offset)
        cols.append(dst + offset)
        offset += n
    if not rows:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    return torch.stack([torch.cat(rows), torch.cat(cols)])


def _require_torch_geo():
    """Subset of requirements for the geometry tower."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import global_add_pool  # type: ignore
        try:
            from torch_geometric.nn import radius_graph  # type: ignore
            # Probe whether radius_graph actually works (pyg>=2.4 requires pyg-lib)
            _test_pos = torch.zeros(2, 3)
            _test_bat = torch.zeros(2, dtype=torch.long)
            radius_graph(_test_pos, r=1.0, batch=_test_bat, loop=False)
        except (ImportError, Exception):
            radius_graph = _radius_graph_pure  # type: ignore
        try:
            from torch_scatter import scatter  # type: ignore
        except ImportError:
            from torch_geometric.utils import scatter  # type: ignore  # pyg>=2.3 built-in
    except Exception as exc:
        raise ImportError(
            "PyTorch + torch-geometric are required for the geometry tower."
        ) from exc
    return torch, nn, F, global_add_pool, radius_graph, scatter


class MolecularGCN:
    """Factory wrapper exposing a torch.nn.Module when torch is available."""

    @staticmethod
    def build(
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        task: str = "classification",
    ):
        torch, nn, F, GCNConv, _, _, global_mean_pool = _require_torch()

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.task = task
                self.dropout = dropout
                self.convs = nn.ModuleList()
                self.convs.append(GCNConv(in_channels, hidden_channels))
                for _ in range(num_layers - 1):
                    self.convs.append(GCNConv(hidden_channels, hidden_channels))
                self.head = nn.Linear(hidden_channels, 1)

            def forward(self, data):
                x, edge_index, batch = data.x, data.edge_index, data.batch
                for conv in self.convs:
                    x = conv(x, edge_index)
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                x = global_mean_pool(x, batch)
                logits = self.head(x).view(-1)
                return logits

        return _Model()


class GaussianRBF:
    """Factory: Gaussian radial basis function expansion of interatomic distances."""

    @staticmethod
    def build(num_rbf: int = 50, cutoff: float = 6.0):
        torch, nn, F, *_ = _require_torch()

        class _GaussianRBF(nn.Module):
            def __init__(self):
                super().__init__()
                centers = torch.linspace(0.0, cutoff, num_rbf)
                self.register_buffer("centers", centers)
                self.width = (cutoff / num_rbf) ** 2

            def forward(self, dist):
                return torch.exp(-((dist.unsqueeze(-1) - self.centers) ** 2) / self.width)

        return _GaussianRBF()


def _submodule_kl(module, torch):
    """Sum kl() over every submodule that defines one.

    Lets a tower built with Bayesian layers report its own KL without the caller
    needing to know which of its parts are stochastic.
    """
    total = None
    for child in module.modules():
        if child is module:
            continue
        fn = getattr(child, "kl", None)
        if callable(fn):
            total = fn() if total is None else total + fn()
    return total if total is not None else torch.zeros((), dtype=torch.float)


class GeometryTower:
    """SchNet-style continuous-filter conv tower over interatomic distances.

    SE(3)-invariant: operates on pairwise distances only, never raw coords.
    """

    @staticmethod
    def build(
        num_elements: int = 100,
        hidden_channels: int = 128,
        num_rbf: int = 50,
        num_interactions: int = 3,
        cutoff: float = 6.0,
        node_feat_dim: int = 0,
        readout: str = "interaction",
        bayesian: bool = False,
        prior_sigma: float = 1.0,
    ):
        torch, nn, F, global_add_pool, radius_graph, scatter = _require_torch_geo()
        if readout not in ("pair", "interaction", "sum"):
            raise ValueError(
                f"readout must be 'pair', 'interaction' or 'sum', got {readout!r}")

        rbf_module = GaussianRBF.build(num_rbf=num_rbf, cutoff=cutoff)

        # With bayesian=True the tower's weights are distributions rather than
        # fixed numbers, so sampling changes the representation and not only the
        # map applied to it. Without it the representation is identical on every
        # draw, which is why the head-only epistemic term cannot register an
        # unfamiliar complex.
        def _linear(in_dim, out_dim):
            if not bayesian:
                return nn.Linear(in_dim, out_dim)
            from caddack.gnn.bayes import BayesianLinear

            return BayesianLinear.build(in_dim, out_dim, prior_sigma=prior_sigma)

        def _filter_net(in_dim, out_dim):
            return nn.Sequential(
                _linear(in_dim, out_dim),
                nn.SiLU(),
                _linear(out_dim, out_dim),
            )

        def _atom_mlp(dim):
            return nn.Sequential(_linear(dim, dim), nn.SiLU(), _linear(dim, dim))

        class _InteractionBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.filter_net = _filter_net(num_rbf, hidden_channels)
                self.update_mlp = _atom_mlp(hidden_channels)
                self.res_proj = nn.Identity()

            def forward(self, h, edge_index, rbf, dist, cutoff_val):
                src, dst = edge_index
                # cosine envelope cutoff
                envelope = 0.5 * (torch.cos(math.pi * dist / cutoff_val) + 1.0)
                filt = self.filter_net(rbf) * envelope.unsqueeze(-1)  # [E, C]
                msg = h[src] * filt                                     # [E, C]
                agg = scatter(msg, dst, dim=0, dim_size=h.size(0), reduce="sum")
                return h + self.update_mlp(agg)

        class _GeometryTower(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(num_elements + 1, hidden_channels)
                self.node_feat_dim = node_feat_dim
                # Atomic number alone makes a backbone carbonyl O, a serine
                # hydroxyl and a water indistinguishable. First-neighbour
                # features (see caddack.gnn.geometry.neighbor_features) are
                # projected and added to the element embedding, so the tower
                # starts from local chemistry rather than element identity.
                if node_feat_dim:
                    self.feat_proj = nn.Sequential(
                        _linear(node_feat_dim, hidden_channels),
                        nn.SiLU(),
                        _linear(hidden_channels, hidden_channels),
                    )
                self.rbf = rbf_module
                self.blocks = nn.ModuleList([_InteractionBlock() for _ in range(num_interactions)])
                self.cutoff = cutoff
                self.readout = readout
                if readout in ("pair", "interaction"):
                    # One embedding per protein-ligand contact, from the two atom
                    # states and their separation.
                    #
                    # "interaction" multiplies the two atom states, which is
                    # symmetric: it cannot tell a ligand carbon facing a pocket
                    # oxygen from a ligand oxygen facing a pocket carbon. The
                    # hand-built contact counts that beat this network are
                    # indexed by ordered ligand-class x pocket-class, so that
                    # distinction is information the network was throwing away.
                    # "pair" orients every contact as (ligand, pocket) and
                    # concatenates, which keeps it.
                    pair_in = (2 * hidden_channels + num_rbf if readout == "pair"
                               else hidden_channels + num_rbf)
                    self.pair_net = nn.Sequential(
                        _linear(pair_in, hidden_channels),
                        nn.SiLU(),
                        _linear(hidden_channels, hidden_channels),
                    )
                    # Four pooled views -> back to hidden_channels, so the fusion
                    # head's input size is unchanged.
                    self.out_proj = _linear(4 * hidden_channels, hidden_channels)

            def encode_nodes(self, z, pos, batch, nfeat=None):
                """Per-atom states after message passing, plus the graph used.

                Split out of ``forward`` because the physics head consumes the
                per-atom states directly: its energy is a sum over atom pairs,
                so pooling them first would throw away the only thing it reads.
                """
                h = self.embed(z.clamp(0, num_elements))
                if self.node_feat_dim:
                    if nfeat is None:
                        raise ValueError(
                            "this tower was built with node_feat_dim="
                            f"{self.node_feat_dim} but received no node features"
                        )
                    h = h + self.feat_proj(nfeat)
                edge_index = radius_graph(pos, r=self.cutoff, batch=batch, loop=False)
                src, dst = edge_index
                dist = (pos[src] - pos[dst]).norm(dim=-1)
                rbf = self.rbf(dist)
                for block in self.blocks:
                    h = block(h, edge_index, rbf, dist, self.cutoff)
                return h, edge_index, dist, rbf

            def forward(self, z, pos, batch, nfeat=None, is_ligand=None):
                h, edge_index, dist, rbf = self.encode_nodes(z, pos, batch, nfeat)
                src, dst = edge_index

                if self.readout == "sum" or is_ligand is None:
                    # Summing an undifferentiated bag of ligand and pocket atoms
                    # is a learned atom count, which a model can minimise loss
                    # with while ignoring the geometry entirely. Kept only for
                    # comparison against the interaction readout.
                    return global_add_pool(h, batch)

                n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
                lig = is_ligand > 0.5

                # Contacts that cross the interface: the quantity actually being
                # predicted. Pooling over these rather than over atoms means an
                # atom inventory is no longer a solution.
                #
                # Only cross edges are embedded. They are a minority of the graph
                # -- 28% at a 6 A cutoff, 16% at 14 A, the rest being pocket-pocket
                # -- so building pair features for every edge and discarding most
                # of them tripled the cost of an epoch for nothing.
                if self.readout == "pair":
                    # radius_graph emits both directions, so keeping only the
                    # edges whose source is a ligand atom visits each contact
                    # once, oriented, rather than twice symmetrically.
                    cross = lig[src] & ~lig[dst]
                else:
                    cross = lig[src] != lig[dst]
                src_c, dst_c = src[cross], dst[cross]
                if src_c.numel() == 0:  # no contacts within the cutoff
                    inter_sum = h.new_zeros(n_graphs, hidden_channels)
                    inter_mean = inter_sum
                else:
                    envelope = 0.5 * (torch.cos(math.pi * dist[cross] / self.cutoff) + 1.0)
                    if self.readout == "pair":
                        pair_feat = torch.cat([h[src_c], h[dst_c], rbf[cross]], dim=-1)
                    else:
                        pair_feat = torch.cat([h[src_c] * h[dst_c], rbf[cross]], dim=-1)
                    pair = self.pair_net(pair_feat)
                    pair = pair * envelope.unsqueeze(-1)
                    ebatch = batch[src_c]
                    inter_sum = scatter(pair, ebatch, dim=0,
                                        dim_size=n_graphs, reduce="sum")
                    inter_mean = scatter(pair, ebatch, dim=0,
                                         dim_size=n_graphs, reduce="mean")

                # Mean, not sum: size should not carry the prediction on its own.
                def _mean(mask):
                    if not bool(mask.any()):
                        return h.new_zeros(n_graphs, hidden_channels)
                    return scatter(h[mask], batch[mask], dim=0,
                                   dim_size=n_graphs, reduce="mean")

                return self.out_proj(torch.cat(
                    [inter_sum, inter_mean, _mean(lig), _mean(~lig)], dim=-1))

        return _GeometryTower()


class FusionAffinityNet:
    """Two-tower Bayesian fusion net for protein–ligand binding affinity."""

    @staticmethod
    def build(
        ligand_in_channels: int = 7,
        ligand_edge_dim: int = 7,
        hidden_channels: int = 128,
        num_gine_layers: int = 3,
        num_geo_interactions: int = 3,
        num_rbf: int = 50,
        cutoff: float = 6.0,
        num_elements: int = 100,
        geo_node_feat_dim: int = 0,
        geo_readout: str = "interaction",
        bayesian_towers: bool = False,
        global_feat_dim: int = 0,
        fp_dim: int = 0,
        fp_hidden: int = 128,
        bayesian_hidden: list[int] | None = None,
        prior_sigma: float = 1.0,
        dropout: float = 0.1,
        deterministic_head: bool = False,
        physics_head: bool = False,
        physics_offset: bool = False,
    ):
        torch, nn, F, _, GINEConv, global_add_pool, _ = _require_torch()
        from caddack.gnn.bayes import (  # noqa: F401
            BayesianMLP,
            DeterministicMLP,
            elbo_loss,
        )

        if deterministic_head and bayesian_towers:
            raise ValueError(
                "deterministic_head=True with bayesian_towers=True leaves the "
                "towers sampling with no head to decode the draws; pick one")

        if bayesian_hidden is None:
            bayesian_hidden = [256, 128]

        geo_tower = GeometryTower.build(
            node_feat_dim=geo_node_feat_dim,
            readout=geo_readout,
            bayesian=bayesian_towers,
            prior_sigma=prior_sigma,
            num_elements=num_elements,
            hidden_channels=hidden_channels,
            num_rbf=num_rbf,
            num_interactions=num_geo_interactions,
            cutoff=cutoff,
        )

        def mlp(in_dim, out_dim):
            if not bayesian_towers:
                return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(),
                                     nn.Linear(out_dim, out_dim))
            from caddack.gnn.bayes import BayesianLinear

            return nn.Sequential(
                BayesianLinear.build(in_dim, out_dim, prior_sigma=prior_sigma),
                nn.ReLU(),
                BayesianLinear.build(out_dim, out_dim, prior_sigma=prior_sigma),
            )

        # Tower 3: the ligand fingerprint, kept deliberately outside the
        # Bayesian machinery. The strongest result in this project is that
        # fingerprints and contact counts together beat either alone (p=0.006)
        # on a random forest, yet the network has never been shown a
        # fingerprint: it gets a ligand graph and three message-passing layers
        # and is expected to rediscover substructure counts from ~3k molecules,
        # which it cannot. Feeding the bits straight to the Bayesian head
        # instead would put a KL term on 1024 extra inputs, so they go through
        # a plain linear encoder first and arrive as one more pooled tower.
        fp_encoder = None
        if fp_dim:
            fp_encoder = nn.Sequential(
                nn.Linear(fp_dim, fp_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fp_hidden, fp_hidden),
            )

        # The two towers, plus the fingerprint tower when present, plus any
        # per-complex features supplied alongside them (global_feat_dim).
        head_in = (hidden_channels * 2 + (fp_hidden if fp_dim else 0)
                   + global_feat_dim)
        if deterministic_head:
            bayes_head = DeterministicMLP.build(
                in_features=head_in, hidden_dims=bayesian_hidden, dropout=dropout)
        else:
            bayes_head = BayesianMLP.build(
                in_features=head_in, hidden_dims=bayesian_hidden,
                prior_sigma=prior_sigma, dropout=dropout)

        # The physics head replaces the pooled head's MEAN only. The variance
        # still comes from the pooled head, and that asymmetry is the point:
        # "how tightly does this complex bind" must be a sum over atom pairs, so
        # it cannot be answered from ligand identity, while "how sure am I" is a
        # question about the complex as a whole and the pooled summary is the
        # right input for it. The pooled head's mu output is simply unused.
        energy_head = None
        if physics_head:
            if geo_readout == "sum":
                raise ValueError(
                    "physics_head needs to know which atoms are ligand and which "
                    "are pocket, and geo_readout='sum' is the arm that throws "
                    "that away; use 'interaction' or 'pair'")
            from caddack.gnn.physics import PhysicsEnergyHead

            energy_head = PhysicsEnergyHead.build(
                hidden_channels=hidden_channels, cutoff=cutoff,
                use_offset=physics_offset, offset_dim=global_feat_dim)

        class _FusionNet(nn.Module):
            def __init__(self):
                super().__init__()
                # Tower 1: ligand 2D GINE
                self.lig_convs = nn.ModuleList()
                self.lig_convs.append(GINEConv(
                    mlp(ligand_in_channels, hidden_channels), edge_dim=ligand_edge_dim))
                for _ in range(num_gine_layers - 1):
                    self.lig_convs.append(GINEConv(
                        mlp(hidden_channels, hidden_channels), edge_dim=ligand_edge_dim))
                self.dropout_p = dropout

                # Tower 2: geometry
                self.geo_tower = geo_tower

                # Tower 3: fingerprint (None when fp_dim == 0)
                self.fp_encoder = fp_encoder
                self.fp_dim = fp_dim

                # Bayesian head
                self.bayes_head = bayes_head
                self.energy_head = energy_head
                self.global_feat_dim = global_feat_dim

            def _encode_ligand(self, lig_data):
                x, edge_index, edge_attr, batch = (
                    lig_data.x, lig_data.edge_index, lig_data.edge_attr, lig_data.batch
                )
                for conv in self.lig_convs:
                    x = conv(x, edge_index, edge_attr=edge_attr)
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout_p, training=self.training)
                return global_add_pool(x, batch)

            def forward(self, lig_data, geo_data):
                h_lig = self._encode_ligand(lig_data)
                h_geo = self.geo_tower(geo_data.z, geo_data.pos, geo_data.batch,
                                       getattr(geo_data, "nfeat", None),
                                       getattr(geo_data, "is_ligand", None))
                h = torch.cat([h_lig, h_geo], dim=-1)
                if self.fp_encoder is not None:
                    fp = getattr(geo_data, "fp", None)
                    if fp is None:
                        raise ValueError(
                            f"built with fp_dim={self.fp_dim} but geo_data has "
                            "no 'fp'")
                    h = torch.cat(
                        [h, self.fp_encoder(fp.view(h.shape[0], -1))], dim=-1)
                if self.global_feat_dim:
                    # Per-complex scalars handed to the head directly rather than
                    # learned: Vina's interaction terms, which a random forest
                    # showed carry signal the towers were not extracting.
                    gfeat = getattr(geo_data, "gfeat", None)
                    if gfeat is None:
                        raise ValueError(
                            f"built with global_feat_dim={self.global_feat_dim} "
                            "but geo_data has no 'gfeat'")
                    h = torch.cat([h, gfeat.view(h.shape[0], -1)], dim=-1)
                mu, log_var = self.bayes_head(h)
                if self.energy_head is not None:
                    n_graphs = h.shape[0]
                    h_nodes, edge_index, _, _ = self.geo_tower.encode_nodes(
                        geo_data.z, geo_data.pos, geo_data.batch,
                        getattr(geo_data, "nfeat", None))
                    mu = self.energy_head(
                        h_nodes, geo_data.z, geo_data.pos, geo_data.is_ligand,
                        geo_data.batch, n_graphs,
                        n_rotor=getattr(geo_data, "n_rotor", None),
                        offset_feat=(geo_data.gfeat.view(n_graphs, -1)
                                     if self.global_feat_dim else None),
                        edge_index=edge_index)
                return mu, log_var

            def kl(self):
                # Includes the towers when they were built with Gaussian weights.
                # Their KL has to enter the objective, or sampling them is free and
                # the posterior collapses to whatever fits the training set.
                total = self.bayes_head.kl()
                if self.energy_head is not None:
                    total = total + self.energy_head.kl()
                for conv in self.lig_convs:
                    total = total + _submodule_kl(conv, torch)
                return total + _submodule_kl(self.geo_tower, torch)

            def predict_with_uncertainty(self, lig_data, geo_data, n_samples: int = 30,
                                         mc_dropout: bool = True):
                """Return (mean, epistemic_std, aleatoric_std) via MC sampling.

                ``mc_dropout`` keeps the encoders' dropout active while sampling.
                It defaults to True because switching it off makes the epistemic
                term structurally unable to do its job: with the encoders in eval
                mode, the GINE and geometry towers produce an identical embedding
                on every pass, so only the Bayesian head's weights vary. The
                resulting variance describes uncertainty about the final linear
                map given a fixed representation, and cannot express that a
                complex is unlike anything in training -- which is the question
                the estimate is usually being asked.

                Measured on a PDBbind scaffold split, sampling the head alone
                gave a Spearman correlation of 0.07 between reported uncertainty
                and actual error. Set ``mc_dropout=False`` to reproduce that
                head-only behaviour.

                Safe here because the network contains no BatchNorm; train mode
                toggles dropout and nothing else.
                """
                if n_samples < 1:
                    raise ValueError("n_samples must be >= 1")
                was_training = self.training
                self.train(mc_dropout)
                try:
                    mus, vars_ = [], []
                    with torch.no_grad():
                        for _ in range(n_samples):
                            mu, log_var = self.forward(lig_data, geo_data)
                            mus.append(mu)
                            vars_.append(torch.exp(log_var))
                finally:
                    self.train(was_training)  # restore caller's mode
                mus_t = torch.stack(mus, dim=0)          # [T, B]
                vars_t = torch.stack(vars_, dim=0)        # [T, B]
                pred_mean = mus_t.mean(0)
                # biased (unbiased=False) so a single sample yields 0, not NaN
                epistemic = mus_t.var(0, unbiased=False).sqrt()
                aleatoric = vars_t.mean(0).sqrt()
                return pred_mean, epistemic, aleatoric

        return _FusionNet()


class MolecularGINE:
    @staticmethod
    def build(
        in_channels: int,
        edge_dim: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        task: str = "classification",
    ):
        torch, nn, F, _, GINEConv, global_add_pool, _ = _require_torch()

        def mlp(in_dim: int, out_dim: int):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.task = task
                self.dropout = dropout
                self.convs = nn.ModuleList()
                self.convs.append(GINEConv(mlp(in_channels, hidden_channels), edge_dim=edge_dim))
                for _ in range(num_layers - 1):
                    self.convs.append(GINEConv(mlp(hidden_channels, hidden_channels), edge_dim=edge_dim))
                self.head = nn.Linear(hidden_channels, 1)

            def forward(self, data):
                x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
                for conv in self.convs:
                    x = conv(x, edge_index, edge_attr=edge_attr)
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                x = global_add_pool(x, batch)
                logits = self.head(x).view(-1)
                return logits

        return _Model()
