"""
FraudGT training + evaluation loop.

Implements Section 4.4 (mini-batch training with neighborhood sampling),
Section 8 (Adam + ReduceLROnPlateau on validation minority-class F1,
early stopping on validation minority-class F1), and logs results to
`out_dir` from the config.

Launch:
    python -m fraudGT.train --config configs/HI-Small/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from torch_geometric.loader import NeighborLoader

from fraudGT.data import load_aml_graph
from fraudGT.models import FraudGT


# ---------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------

def setup_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("fraudGT")
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers on repeat imports.
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(os.path.join(out_dir, "train.log"))
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Binary focal loss for logits of shape [N, 2].

    alpha weights the minority (positive, label=1) class; gamma is the
    focusing exponent. This loss asserts binary inputs so it cannot be
    silently misused for multi-class targets.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.size(-1) != 2:
            raise ValueError(
                f"FocalLoss is binary-only (logits.size(-1) must be 2, "
                f"got {logits.size(-1)})."
            )
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        target_onehot = F.one_hot(target, num_classes=2).float()
        alpha_t = torch.where(
            target == 1, self.alpha, 1.0 - self.alpha
        ).to(logits.dtype)
        focal = (1 - p) ** self.gamma * logp
        loss = -(target_onehot * focal).sum(dim=-1) * alpha_t
        return loss.mean()


def build_loss(cfg: Dict, class_counts: np.ndarray) -> nn.Module:
    kind = cfg.get("loss", "weighted_ce")
    if kind == "focal":
        return FocalLoss(
            alpha=cfg.get("focal_alpha", 0.75),
            gamma=cfg.get("focal_gamma", 2.0),
        )
    # Weighted cross-entropy: inverse-frequency weights.
    total = class_counts.sum()
    weights = total / np.clip(class_counts, a_min=1, a_max=None)
    weights = weights / weights.sum() * len(class_counts)
    w = torch.tensor(weights, dtype=torch.float)
    return nn.CrossEntropyLoss(weight=w)


# ---------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------

def _ego_mask_from_batch(batch) -> torch.Tensor:
    """
    Batch target (ego) nodes produced by NeighborLoader appear first in
    the node list: indices [0, batch.batch_size).
    """
    m = torch.zeros(batch.num_nodes, dtype=torch.bool, device=batch.x.device)
    m[: batch.batch_size] = True
    return m


def _model_forward(model: FraudGT, batch) -> torch.Tensor:
    """Unified forward call that passes precomputed port tensors
    (when attached to the batch) and the ego mask."""
    ego_mask = _ego_mask_from_batch(batch)
    out_port = getattr(batch, "out_port", None)
    in_port = getattr(batch, "in_port", None)
    return model(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        out_port=out_port,
        in_port=in_port,
        ego_mask=ego_mask,
    )


def train_one_epoch(
    model: FraudGT,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_seen = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = _model_forward(model, batch)
        # Only supervise the seed (ego) nodes.
        seed_logits = logits[: batch.batch_size]
        seed_y = batch.y[: batch.batch_size]
        loss = loss_fn(seed_logits, seed_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.batch_size
        total_seen += batch.batch_size
    return total_loss / max(total_seen, 1)


@torch.no_grad()
def evaluate(
    model: FraudGT,
    loader: NeighborLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = _model_forward(model, batch)
        preds = logits[: batch.batch_size].argmax(dim=-1).cpu().numpy()
        labels = batch.y[: batch.batch_size].cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels)
    preds = np.concatenate(all_preds) if all_preds else np.array([])
    labels = np.concatenate(all_labels) if all_labels else np.array([])
    if preds.size == 0:
        return {"f1_minority": 0.0, "precision": 0.0, "recall": 0.0}
    # Minority class is label == 1 (fraud).
    return {
        "f1_minority": float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        "precision": float(
            precision_score(labels, preds, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
    }


def make_loader(data, node_mask, fan_out, batch_size, shuffle):
    input_nodes = node_mask.nonzero(as_tuple=False).view(-1)
    return NeighborLoader(
        data,
        num_neighbors=fan_out,
        input_nodes=input_nodes,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg.get("out_dir", "./results")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger(out_dir)
    logger.info("Config: %s", json.dumps(cfg, indent=2, default=str))

    # ---- Data ----
    ds_cfg = cfg["dataset"]
    csv_path = os.path.join(ds_cfg["dir"], ds_cfg["name"] + ".csv")
    logger.info("Loading dataset from %s", csv_path)
    aml = load_aml_graph(csv_path, cache_dir=ds_cfg["dir"])
    data = aml.data
    logger.info(
        "Graph: N=%d, E=%d, node_feat=%d, edge_feat=%d",
        data.num_nodes,
        data.edge_index.size(1),
        aml.num_node_features,
        aml.num_edge_features,
    )

    # Attach masks to data so the loader can move them to device.
    data.train_mask = aml.train_mask
    data.val_mask = aml.val_mask
    data.test_mask = aml.test_mask

    # ---- Model ----
    m_cfg = cfg["model"]
    model = FraudGT(
        in_node_dim=aml.num_node_features,
        in_edge_dim=aml.num_edge_features,
        hidden_dim=m_cfg["hidden_dim"],
        num_layers=m_cfg["num_layers"],
        num_heads=m_cfg["num_heads"],
        num_classes=2,
        dropout=m_cfg.get("dropout", 0.1),
        use_rmp=m_cfg.get("use_rmp", False),
        use_port_numbering=m_cfg.get("use_port_numbering", False),
        use_ego_id=m_cfg.get("use_ego_id", False),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info("Model:\n%s", model)

    # ---- Loss / optimizer ----
    t_cfg = cfg["train"]
    y_np = data.y.cpu().numpy()
    class_counts = np.array(
        [(y_np == 0).sum(), (y_np == 1).sum()], dtype=np.float64
    )
    logger.info("Class counts: non-fraud=%d fraud=%d", *class_counts.astype(int))
    loss_fn = build_loss(t_cfg, class_counts).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t_cfg["lr"],
        weight_decay=t_cfg.get("weight_decay", 0.0),
    )
    # Section 8: ReduceLROnPlateau on validation minority-class F1 (maximise).
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # ---- Loaders ----
    fan_out = t_cfg.get("fan_out", [10, 5])
    assert len(fan_out) == m_cfg["num_layers"], (
        "fan_out length must equal num_layers (one hop per layer)"
    )
    train_loader = make_loader(
        data, aml.train_mask, fan_out, t_cfg["batch_size"], shuffle=True
    )
    val_loader = make_loader(
        data, aml.val_mask, fan_out, t_cfg["batch_size"], shuffle=False
    )
    test_loader = make_loader(
        data, aml.test_mask, fan_out, t_cfg["batch_size"], shuffle=False
    )

    # ---- Training loop with early stopping on minority-class F1. ----
    best_val_f1 = -1.0
    best_epoch = -1
    patience = t_cfg.get("early_stop_patience", 10)
    epochs_without_improve = 0
    ckpt_path = os.path.join(out_dir, "best.pt")
    metrics_path = os.path.join(out_dir, "metrics.jsonl")

    for epoch in range(1, t_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, device)
        dt = time.time() - t0

        logger.info(
            "epoch=%d train_loss=%.4f val_f1=%.4f val_p=%.4f val_r=%.4f time=%.1fs",
            epoch,
            train_loss,
            val_metrics["f1_minority"],
            val_metrics["precision"],
            val_metrics["recall"],
            dt,
        )
        with open(metrics_path, "a") as f:
            f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val": val_metrics,
                        "time": dt,
                    }
                )
                + "\n"
            )

        scheduler.step(val_metrics["f1_minority"])

        if val_metrics["f1_minority"] > best_val_f1:
            best_val_f1 = val_metrics["f1_minority"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info(
                    "Early stopping at epoch %d (best val F1 %.4f @ epoch %d)",
                    epoch,
                    best_val_f1,
                    best_epoch,
                )
                break

    # ---- Final test evaluation on best checkpoint. ----
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, device)
    logger.info(
        "TEST f1_minority=%.4f precision=%.4f recall=%.4f",
        test_metrics["f1_minority"],
        test_metrics["precision"],
        test_metrics["recall"],
    )
    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)


if __name__ == "__main__":
    main()
