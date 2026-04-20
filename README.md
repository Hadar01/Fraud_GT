# FRAUDGT_V1

A clean PyTorch + PyG reimplementation of **FraudGT** — a graph transformer
for financial fraud detection on transaction graphs — as described in:

> Lin et al., *FraudGT: A Simple, Effective, and Efficient Graph Transformer
> for Financial Fraud Detection*, ICAIF 2024.

## What's implemented

- **FraudGT layer** with the paper's two edge-aware additions:
  - Edge-based message passing gate (sigmoid over `concat(h_u, h_v, e_{uv})`)
  - Edge-attribute attention bias (per-head scalar added to `q·k/√d_k`)
- All four paper variants, selectable via config flags:

  | Variant         | RMP | Port Numbering | Ego ID |
  |-----------------|-----|----------------|--------|
  | FraudGT         |     |                |        |
  | FraudGT+RMP     | ✓   |                |        |
  | FraudGT+Ports   |     | ✓              |        |
  | Multi-FraudGT   | ✓   | ✓              | ✓      |

- IBM AML dataset loader with a **causally correct temporal 60/20/20 split**
  — node features and labels respect the split cutoff (no test-period
  information leaks into train-time inputs).
- Mini-batch training with PyG `NeighborLoader`, weighted CE / focal loss,
  minority-class F1 early stopping, YAML config, launch script.

## Repo layout

```
fraudGT/
  models/
    fraudGT_layer.py    # graph-transformer layer (gate + attention bias)
    fraudGT.py          # full model with all four variants
  data/
    aml_dataset.py      # IBM AML loader + temporal split + port ranks
  train.py              # training / evaluation loop
configs/
  HI-Small/config.yaml  # example config
run/
  interactive_run.sh    # launch script
requirements.txt
```

## Install

```bash
conda create -n fraudGT python=3.9
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 \
  -c pytorch -c nvidia
conda install pyg -c pyg
pip install -r requirements.txt
```

## Data

Download the IBM Anti-Money-Laundering synthetic dataset from Kaggle and
put `HI-Small.csv` (or the variant you want) under `./data/`.

Source:
<https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml>

## Run

```bash
chmod +x ./run/interactive_run.sh
./run/interactive_run.sh configs/HI-Small/config.yaml
```

Logs, metrics, and the best checkpoint are written to the `out_dir` set
in the YAML.

## Notes on correctness

A few details that are easy to get wrong in node-level fraud detection
on temporal graphs, and that this repo takes care of:

- **Label leakage**: node labels are derived per-split, only from edges
  with index below that split's cutoff. A training node never inherits
  a fraud label from a test-period edge.
- **Feature leakage**: per-node aggregates (in/out-degree, log amounts)
  are computed up to the split cutoff for the node's split.
- **Port numbering** (Section 3B of the paper): precomputed once at
  dataset load time via a vectorised group-rank, attached as edge-level
  tensors so `NeighborLoader` slices them per batch — no Python loop on
  the forward-pass hot path. Under reverse message passing, `out_port`
  and `in_port` are swapped rather than recomputed, which is
  semantically equivalent under edge flip.
- **Temporal split**: splits are taken by sorted transaction timestamp
  (60/20/20), not shuffled.
- **Evaluation**: minority-class F1 drives the scheduler, early stopping,
  and final reporting. Accuracy is not used.

## License

See `LICENSE` (or add one before going public).
