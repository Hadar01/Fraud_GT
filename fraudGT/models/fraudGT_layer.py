"""
FraudGT Graph Transformer layer.

Implements the two edge-aware additions described in Lin et al. (ICAIF 2024):

  2A. Edge-based message passing gate (sigmoid gate over concat(h_u, h_v, e))
  2B. Edge attribute-based attention bias (scalar bias added to q·k/sqrt(d))

Layer structure:
  1) Attention-weighted neighbor aggregation with edge-attribute bias (2B)
  2) Gated messages using edge features (2A)
  3) Sum the gated-message output and the attention output
  4) LayerNorm + residual
  5) Position-wise 2-layer FFN
  6) LayerNorm + residual
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax


class EdgeGatedMessagePassing(MessagePassing):
    """
    2A. Edge-based message passing gate.

    For each directed edge (u -> v):
        g_{uv} = sigmoid(Linear(concat(h_u, h_v, e_{uv})))
        m_{uv} = g_{uv} * h_u
    Aggregate at v by summation.
    """

    def __init__(self, hidden_dim: int):
        super().__init__(aggr="add", flow="source_to_target", node_dim=0)
        self.hidden_dim = hidden_dim
        self.gate_lin = nn.Linear(3 * hidden_dim, hidden_dim)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        # x: [N, H], edge_index: [2, E], edge_attr: [E, H]
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(
        self,
        x_i: Tensor,  # target node feats (v)
        x_j: Tensor,  # source node feats (u)
        edge_attr: Tensor,
    ) -> Tensor:
        gate_input = torch.cat([x_j, x_i, edge_attr], dim=-1)
        g = torch.sigmoid(self.gate_lin(gate_input))
        return g * x_j


class EdgeBiasedMultiHeadAttention(MessagePassing):
    """
    2B. Multi-head attention with edge-attribute scalar bias.

    a_{uv} = (q_v . k_u) / sqrt(d_k) + b_{uv}
    where b_{uv} = Linear(e_{uv}) is a scalar per head.

    The attention is computed over incoming edges of each node v
    (source_to_target flow in PyG).
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__(aggr="add", flow="source_to_target", node_dim=0)
        assert hidden_dim % num_heads == 0, (
            "hidden_dim must be divisible by num_heads"
        )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_lin = nn.Linear(hidden_dim, hidden_dim)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim)
        # Per-head scalar bias from edge features.
        self.edge_bias_lin = nn.Linear(hidden_dim, num_heads)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        # Project Q/K/V and reshape to [N, num_heads, head_dim].
        q = self.q_lin(x).view(-1, self.num_heads, self.head_dim)
        k = self.k_lin(x).view(-1, self.num_heads, self.head_dim)
        v = self.v_lin(x).view(-1, self.num_heads, self.head_dim)

        # Scalar bias per edge per head: [E, num_heads]
        edge_bias = self.edge_bias_lin(edge_attr)

        out = self.propagate(
            edge_index, q=q, k=k, v=v, edge_bias=edge_bias
        )  # [N, H]
        return self.out_lin(out)

    def message(
        self,
        q_i: Tensor,  # [E, num_heads, head_dim] at target v
        k_j: Tensor,  # [E, num_heads, head_dim] at source u
        v_j: Tensor,  # [E, num_heads, head_dim] at source u
        edge_bias: Tensor,  # [E, num_heads]
        index: Tensor,  # target node indices for softmax normalization
        ptr: Optional[Tensor],
        size_i: Optional[int],
    ) -> Tensor:
        # Raw attention score: (q_v . k_u) / sqrt(d_k)
        attn_score = (q_i * k_j).sum(dim=-1) * self.scale  # [E, num_heads]
        # Add edge-attribute bias (addition, not multiplication).
        attn_score = attn_score + edge_bias  # [E, num_heads]
        # Softmax over incoming edges per target node.
        alpha = pyg_softmax(attn_score, index=index, ptr=ptr, num_nodes=size_i)
        alpha = self.attn_dropout(alpha)
        # Weighted sum of v_j by alpha, then flatten heads -> hidden_dim.
        out = v_j * alpha.unsqueeze(-1)  # [E, num_heads, head_dim]
        return out.reshape(-1, self.num_heads * self.head_dim)


class FraudGTLayer(nn.Module):
    """
    A single FraudGT transformer layer composed of:
      - Edge-biased multi-head self-attention (2B)
      - Edge-gated message passing (2A)
      - LayerNorm + residual after the combined attention/gate block
      - Position-wise 2-layer FFN
      - LayerNorm + residual after FFN
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        ffn_multiplier: int = 2,
    ):
        super().__init__()
        self.attn = EdgeBiasedMultiHeadAttention(hidden_dim, num_heads, dropout)
        self.gate = EdgeGatedMessagePassing(hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_multiplier * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_multiplier * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor
    ) -> Tensor:
        # (1) attention with edge bias + (2) edge-gated messages, summed.
        attn_out = self.attn(x, edge_index, edge_attr)
        gate_out = self.gate(x, edge_index, edge_attr)
        h = attn_out + gate_out

        # Residual + LayerNorm.
        x = self.norm1(x + self.dropout(h))

        # Position-wise FFN.
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x
