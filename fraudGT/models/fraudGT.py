"""
Full FraudGT model with the four variants controlled by config flags:

    | Variant        | use_rmp | use_port_numbering | use_ego_id |
    |----------------|---------|--------------------|------------|
    | FraudGT        |   F     |        F           |     F      |
    | FraudGT+RMP    |   T     |        F           |     F      |
    | FraudGT+Ports  |   F     |        T           |     F      |
    | Multi-FraudGT  |   T     |        T           |     T      |

Pipeline (Section 4):
  4.1 Linear projection of node/edge features -> d_model.
  4.2 Stack of L FraudGTLayer modules operating on node embeddings
      and the (fixed, per-pass) edge embeddings.
  4.3 2-layer MLP classification head -> binary logits.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .fraudGT_layer import FraudGTLayer


# Default cap for per-node port index (3B). Nodes with more incident
# edges than this will clip to the final bucket. Default not specified
# in the paper; 64 is a sensible upper bound for most AML accounts.
DEFAULT_MAX_PORTS = 64


class FraudGT(nn.Module):
    """
    Full model; supports all four variants via the flags
    `use_rmp`, `use_port_numbering`, `use_ego_id`.
    """

    def __init__(
        self,
        in_node_dim: int,
        in_edge_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        num_classes: int = 2,
        dropout: float = 0.0,
        use_rmp: bool = False,
        use_port_numbering: bool = False,
        use_ego_id: bool = False,
        max_ports: int = DEFAULT_MAX_PORTS,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_rmp = use_rmp
        self.use_port_numbering = use_port_numbering
        self.use_ego_id = use_ego_id
        self.max_ports = max_ports

        # 4.1 Input encoders.
        self.node_encoder = nn.Linear(in_node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(in_edge_dim, hidden_dim)

        # 3B. Port-number learnable embeddings.
        if use_port_numbering:
            # Separate embedding tables for source-side and target-side ports.
            self.src_port_emb = nn.Embedding(max_ports, hidden_dim)
            self.dst_port_emb = nn.Embedding(max_ports, hidden_dim)
            # After concatenating both port embeddings to edge features,
            # project back down to hidden_dim so downstream layer shapes
            # remain consistent.
            self.edge_with_ports_proj = nn.Linear(3 * hidden_dim, hidden_dim)

        # 3C. Ego-ID learnable embedding. A single 2-row table acts as
        # a binary (ego / not-ego) learnable flag that is added to h_v.
        if use_ego_id:
            self.ego_emb = nn.Embedding(2, hidden_dim)

        # 4.2 Stacked forward-pass layers.
        self.forward_layers = nn.ModuleList(
            [
                FraudGTLayer(hidden_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        # 3A. Independent reverse-pass layers (separate parameters from
        # the forward pass — this is a SECOND independent message-passing
        # stack, not a transpose within the same pass).
        if use_rmp:
            self.reverse_layers = nn.ModuleList(
                [
                    FraudGTLayer(hidden_dim, num_heads, dropout)
                    for _ in range(num_layers)
                ]
            )
            # Fuse forward and reverse node embeddings.
            self.fuse_lin = nn.Linear(2 * hidden_dim, hidden_dim)

        # 4.3 Classification head.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _encode_edges(
        self,
        edge_attr: Tensor,
        src_ports: Optional[Tensor],
        dst_ports: Optional[Tensor],
    ) -> Tensor:
        """
        Apply edge encoder + optional port-number concatenation.

        `src_ports` / `dst_ports` are precomputed per-edge indices
        (see aml_dataset._rank_within_groups). They are clipped to
        `max_ports - 1` here so the embedding table stays bounded.
        """
        e = self.edge_encoder(edge_attr)
        if self.use_port_numbering:
            if src_ports is None or dst_ports is None:
                raise ValueError(
                    "use_port_numbering=True requires src_ports and "
                    "dst_ports tensors (attach them to the Data object "
                    "as `out_port` and `in_port`)."
                )
            src_ports_c = src_ports.clamp(max=self.max_ports - 1)
            dst_ports_c = dst_ports.clamp(max=self.max_ports - 1)
            src_pe = self.src_port_emb(src_ports_c)
            dst_pe = self.dst_port_emb(dst_ports_c)
            e = self.edge_with_ports_proj(torch.cat([e, src_pe, dst_pe], dim=-1))
        return e

    def _encode_nodes(
        self, x: Tensor, ego_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Apply node encoder and (optionally) add the ego-ID embedding.

        ego_mask: [N] bool — True for nodes that are the ego (target
        for prediction in the current mini-batch). If None, no node
        is flagged as ego (equivalent to all-zeros for 3C).
        """
        h = self.node_encoder(x)
        if self.use_ego_id:
            if ego_mask is None:
                ego_mask = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            else:
                ego_mask = ego_mask.long()
            h = h + self.ego_emb(ego_mask)
        return h

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        out_port: Optional[Tensor] = None,
        in_port: Optional[Tensor] = None,
        ego_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
          x:          [N, in_node_dim]
          edge_index: [2, E] (directed)
          edge_attr:  [E, in_edge_dim]
          out_port:   [E] long — per-edge rank among src's out-edges (3B)
          in_port:    [E] long — per-edge rank among dst's in-edges (3B)
          ego_mask:   [N] bool — True for batch target nodes (3C).

        Returns:
          logits: [N, num_classes]
        """

        # ---- Forward pass ----
        # Source-side port = out_port, target-side port = in_port.
        e_fwd = self._encode_edges(edge_attr, out_port, in_port)
        h_fwd = self._encode_nodes(x, ego_mask=ego_mask)
        for layer in self.forward_layers:
            h_fwd = layer(h_fwd, edge_index, e_fwd)

        # ---- Reverse pass (3A) ----
        if self.use_rmp:
            # Flip every edge (u -> v) to (v -> u). Under the flip,
            # the original target becomes the source and vice versa:
            # its role as "source-side port" is now played by `in_port`,
            # and "target-side port" by `out_port`. This keeps port
            # numbering causally consistent with the reversed topology
            # without a second expensive computation.
            rev_edge_index = edge_index.flip(0)
            e_rev = self._encode_edges(edge_attr, in_port, out_port)
            h_rev = self._encode_nodes(x, ego_mask=ego_mask)
            for layer in self.reverse_layers:
                h_rev = layer(h_rev, rev_edge_index, e_rev)
            h = self.fuse_lin(torch.cat([h_fwd, h_rev], dim=-1))
        else:
            h = h_fwd

        # ---- Classification head ----
        return self.classifier(h)
