"""
IBM Anti-Money-Laundering (AML) transaction dataset loader.

The dataset is distributed as a CSV of transactions (e.g. HI-Small.csv,
HI-Medium.csv, LI-Small.csv). Each row is a single directed transaction
between two accounts.

Source (as referenced in the FraudGT paper):
  https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

Columns (per the original IBM AML release):
  Timestamp, From Bank, Account, To Bank, Account.1,
  Amount Received, Receiving Currency,
  Amount Paid, Paying Currency,
  Payment Format, Is Laundering

We build a directed multigraph whose nodes are accounts (keyed by
(Bank, Account)) and whose edges are transactions. Node labels are
derived per the official repo convention: an account is flagged as
fraud (label=1) if it participates in any laundering transaction.

Temporal split: sort edges by Timestamp, then take first 60% as train,
next 20% as validation, last 20% as test (Section 6).

Returns a single `torch_geometric.data.Data` object plus precomputed
train/val/test node masks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch_geometric.data import Data


# ------------------------------------------------------------------
# Column names as they appear in the IBM AML CSVs.
# ------------------------------------------------------------------
COL_TIMESTAMP = "Timestamp"
COL_FROM_BANK = "From Bank"
COL_FROM_ACCT = "Account"
COL_TO_BANK = "To Bank"
COL_TO_ACCT = "Account.1"
COL_AMT_RCVD = "Amount Received"
COL_CUR_RCVD = "Receiving Currency"
COL_AMT_PAID = "Amount Paid"
COL_CUR_PAID = "Paying Currency"
COL_PAY_FMT = "Payment Format"
COL_LABEL = "Is Laundering"


@dataclass
class AMLDataset:
    """Container holding a processed AML graph and temporal split masks."""

    data: Data
    train_mask: Tensor  # node mask
    val_mask: Tensor
    test_mask: Tensor
    num_node_features: int
    num_edge_features: int


def _account_key(bank: pd.Series, account: pd.Series) -> pd.Series:
    """Unique account id across banks."""
    return bank.astype(str) + "::" + account.astype(str)


def _categorical_to_int(s: pd.Series) -> np.ndarray:
    return pd.Categorical(s).codes.astype(np.int64)


def _rank_within_groups(values: np.ndarray) -> np.ndarray:
    """
    For each element, its 0-based rank among all elements sharing the
    same value, preserving original edge order.

    Used to compute port numbers: `_rank_within_groups(src)` yields the
    per-edge index among all edges leaving the same source node.
    Fully vectorised (no Python for-loop).
    """
    n = values.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(values, kind="stable")
    sorted_vals = values[order]
    # Boundaries between groups in the sorted array.
    change = np.concatenate(
        ([True], sorted_vals[1:] != sorted_vals[:-1])
    )
    group_id = np.cumsum(change) - 1  # group index per sorted position
    group_starts = np.nonzero(change)[0]  # sorted-pos where each group begins
    ranks_sorted = np.arange(n, dtype=np.int64) - group_starts[group_id]
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = ranks_sorted
    return ranks


def load_aml_graph(
    csv_path: str,
    cache_dir: str | None = None,
) -> AMLDataset:
    """
    Load and preprocess the IBM AML dataset into a single PyG `Data`
    object with a temporal 60/20/20 node-mask split.

    Args:
      csv_path:   path to HI-Small.csv (or HI-Medium.csv, etc.).
      cache_dir:  if provided, write / read a processed .pt cache.

    Returns:
      AMLDataset
    """
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            os.path.basename(csv_path).replace(".csv", "") + ".processed.pt",
        )
        if os.path.exists(cache_path):
            obj = torch.load(cache_path, weights_only=False)
            return obj

    df = pd.read_csv(csv_path)

    # ----- 1. Temporal sort. -----
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP])
    df = df.sort_values(COL_TIMESTAMP, kind="mergesort").reset_index(drop=True)

    # ----- 2. Build node index. -----
    src_key = _account_key(df[COL_FROM_BANK], df[COL_FROM_ACCT])
    dst_key = _account_key(df[COL_TO_BANK], df[COL_TO_ACCT])
    all_accts = pd.Index(pd.unique(pd.concat([src_key, dst_key], axis=0)))
    acct_to_idx = {a: i for i, a in enumerate(all_accts)}
    num_nodes = len(all_accts)

    src = src_key.map(acct_to_idx).to_numpy(dtype=np.int64)
    dst = dst_key.map(acct_to_idx).to_numpy(dtype=np.int64)
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0))

    # ----- 3. Edge features (numeric + encoded categoricals). -----
    # Timestamps are normalised to seconds since the earliest txn.
    t0 = df[COL_TIMESTAMP].min()
    t_sec = (df[COL_TIMESTAMP] - t0).dt.total_seconds().to_numpy(np.float32)
    amt_rcvd = df[COL_AMT_RCVD].to_numpy(np.float32)
    amt_paid = df[COL_AMT_PAID].to_numpy(np.float32)
    cur_rcvd = _categorical_to_int(df[COL_CUR_RCVD]).astype(np.float32)
    cur_paid = _categorical_to_int(df[COL_CUR_PAID]).astype(np.float32)
    pay_fmt = _categorical_to_int(df[COL_PAY_FMT]).astype(np.float32)

    edge_feats = np.stack(
        [
            t_sec,
            np.log1p(np.clip(amt_rcvd, 0, None)),
            np.log1p(np.clip(amt_paid, 0, None)),
            cur_rcvd,
            cur_paid,
            pay_fmt,
        ],
        axis=1,
    ).astype(np.float32)
    edge_attr = torch.from_numpy(edge_feats)

    # ----- 4. Temporal 60/20/20 split boundaries (Section 6). -----
    # Splits are defined first so that features and labels can be built
    # causally per-split (no peeking at future edges).
    num_edges = edge_index.size(1)
    train_end = int(num_edges * 0.6)
    val_end = int(num_edges * 0.8)

    # A node's mask is determined by its first-occurring edge.
    # Vectorised first_seen: for each node, the smallest edge index where
    # it appears as src or dst.
    all_node_ids = np.concatenate([src, dst])
    all_edge_positions = np.concatenate(
        [np.arange(num_edges, dtype=np.int64)] * 2
    )
    first_seen = np.full(num_nodes, num_edges, dtype=np.int64)
    np.minimum.at(first_seen, all_node_ids, all_edge_positions)
    # Nodes never appearing (shouldn't happen but be safe) stay at -1.
    first_seen = np.where(first_seen == num_edges, -1, first_seen)

    train_mask_np = (first_seen >= 0) & (first_seen < train_end)
    val_mask_np = (first_seen >= train_end) & (first_seen < val_end)
    test_mask_np = first_seen >= val_end
    train_mask = torch.from_numpy(train_mask_np)
    val_mask = torch.from_numpy(val_mask_np)
    test_mask = torch.from_numpy(test_mask_np)

    # ----- 5. Node features (causal: computed per-split cutoff). -----
    # Each node's features aggregate only edges visible up to and
    # including the cutoff of the split it belongs to. This prevents
    # test-period transactions from leaking into training-time features.
    # Default feature set, not specified in paper: in/out-degree and
    # log-sum of amounts paid/received.
    labels_np = df[COL_LABEL].to_numpy(np.int64)
    fraud_edge_mask = labels_np == 1

    def _agg_up_to(cutoff: int):
        s = src[:cutoff]
        d = dst[:cutoff]
        a_r = amt_rcvd[:cutoff]
        a_p = amt_paid[:cutoff]
        in_deg = np.zeros(num_nodes, dtype=np.float32)
        out_deg = np.zeros(num_nodes, dtype=np.float32)
        in_amt = np.zeros(num_nodes, dtype=np.float32)
        out_amt = np.zeros(num_nodes, dtype=np.float32)
        np.add.at(in_deg, d, 1.0)
        np.add.at(out_deg, s, 1.0)
        np.add.at(in_amt, d, a_r)
        np.add.at(out_amt, s, a_p)
        return np.stack(
            [
                np.log1p(in_deg),
                np.log1p(out_deg),
                np.log1p(np.clip(in_amt, 0, None)),
                np.log1p(np.clip(out_amt, 0, None)),
            ],
            axis=1,
        ).astype(np.float32)

    def _labels_up_to(cutoff: int):
        y = np.zeros(num_nodes, dtype=np.int64)
        m = fraud_edge_mask[:cutoff]
        if m.any():
            y[src[:cutoff][m]] = 1
            y[dst[:cutoff][m]] = 1
        return y

    # Aggregates / labels at each cutoff.
    feats_train = _agg_up_to(train_end)
    feats_val = _agg_up_to(val_end)
    feats_test = _agg_up_to(num_edges)
    y_train = _labels_up_to(train_end)
    y_val = _labels_up_to(val_end)
    y_test = _labels_up_to(num_edges)

    # Assemble a single node feature / label tensor, where each node
    # gets the values from the cutoff of the split it belongs to.
    node_feats = np.where(
        train_mask_np[:, None],
        feats_train,
        np.where(val_mask_np[:, None], feats_val, feats_test),
    ).astype(np.float32)
    y = np.where(
        train_mask_np, y_train, np.where(val_mask_np, y_val, y_test)
    ).astype(np.int64)
    x = torch.from_numpy(node_feats)
    y_t = torch.from_numpy(y)

    # ----- 6. Precomputed port numbers (Section 3B). -----
    # For each edge e with endpoints (src, dst):
    #   out_port[e] = rank of e among all edges sharing this src
    #   in_port[e]  = rank of e among all edges sharing this dst
    # Computed once here (vectorised) so the model does not need a
    # Python loop on the forward-pass hot path.
    out_port = _rank_within_groups(src)
    in_port = _rank_within_groups(dst)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y_t)
    data.num_nodes = num_nodes
    # Attach as edge-level attributes so NeighborLoader slices them
    # alongside edge_attr when mini-batching.
    data.out_port = torch.from_numpy(out_port)
    data.in_port = torch.from_numpy(in_port)

    ds = AMLDataset(
        data=data,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_node_features=x.size(1),
        num_edge_features=edge_attr.size(1),
    )

    if cache_dir is not None:
        torch.save(ds, cache_path)
    return ds
