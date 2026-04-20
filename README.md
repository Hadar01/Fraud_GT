# Fraud_GT

A clean PyTorch + PyG reimplementation of **FraudGT** — a graph transformer
for financial fraud detection on transaction graphs — as described in:

> Lin et al., *FraudGT: A Simple, Effective, and Efficient Graph Transformer
> for Financial Fraud Detection*, ICAIF 2024.

> **Status**: reimplementation of the paper's method. The original paper
> reports state-of-the-art F1 on the IBM AML benchmarks. This repo does
> **not yet** include reproduced numbers — see the roadmap below for the
> path to a full results table.

---

## What's implemented

- **FraudGT layer** with the paper's two edge-aware additions:
  - Edge-based message passing gate (sigmoid over `concat(h_u, h_v, e_{uv})`)
  - Edge-attribute attention bias (per-head scalar added to `q·k/√d_k`)
- All four paper variants, selectable via YAML config flags:

  | Variant         | RMP | Port Numbering | Ego ID |
  |-----------------|-----|----------------|--------|
  | FraudGT         |     |                |        |
  | FraudGT+RMP     | ✓   |                |        |
  | FraudGT+Ports   |     | ✓              |        |
  | Multi-FraudGT   | ✓   | ✓              | ✓      |

- IBM AML dataset loader with a **causally correct temporal 60/20/20
  split** — node features and labels respect the split cutoff, so no
  test-period information leaks into train-time inputs.
- Mini-batch training with PyG `NeighborLoader`, weighted CE / focal
  loss, minority-class F1 for scheduler + early stopping, YAML config,
  launch script.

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

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/Hadar01/Fraud_GT.git
cd Fraud_GT
```

### 2. Set up the environment

```bash
conda create -n fraudGT python=3.9
conda activate fraudGT
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 \
  -c pytorch -c nvidia
conda install pyg -c pyg
pip install -r requirements.txt
```

If you don't have an NVIDIA GPU, replace the `pytorch-cuda` line with
the CPU install command from <https://pytorch.org>. Training will be
slower on CPU but will still work for `HI-Small`.

### 3. Download the dataset

1. Sign in to Kaggle.
2. Download the IBM AML dataset from
   <https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml>.
3. Unzip it and place `HI-Small.csv` at `./data/HI-Small.csv`.

### 4. Train

```bash
chmod +x ./run/interactive_run.sh
./run/interactive_run.sh configs/HI-Small/config.yaml
```

### 5. Inspect results

Outputs land in the `out_dir` set in the config (default
`./results/HI-Small/fraudGT/`):

- `best.pt` — best-validation checkpoint
- `metrics.jsonl` — per-epoch metrics
- `test_metrics.json` — final minority-class F1 / precision / recall

---

## Roadmap

Phased plan for turning this repo into a resume-grade project.

### Phase 1 — End-to-end smoke test
Run the default config on `HI-Small` from a clean clone and confirm
validation F1 climbs over epochs. Fix any environment issues here.

### Phase 2 — Variant sweep
Duplicate `configs/HI-Small/config.yaml` into `config_rmp.yaml`,
`config_ports.yaml`, `config_multi.yaml`, each toggling the relevant
flags (`use_rmp`, `use_port_numbering`, `use_ego_id`) and writing to a
distinct `out_dir`. Train all four, record test F1, and publish a
results table in this README.

### Phase 3 — Strong baseline
Add `baselines/xgb.py`: an XGBoost classifier on per-transaction
features with the same temporal split, reporting the same minority-class
F1. This is the most valuable single addition — honest benchmarks
against a tuned tree baseline are what separate a credible fraud-ML
repo from a paper re-skin.

### Phase 4 — Additional datasets (optional)
Wire up the Elliptic Bitcoin dataset, or a small Kaggle credit-card
fraud set, so users without IBM AML can still run the code. Widens the
audience considerably.

### Phase 5 — Polish
LICENSE file, repo topics (`graph-neural-networks`, `graph-transformer`,
`fraud-detection`, `pytorch-geometric`, `anti-money-laundering`,
`node-classification`), repo "About" description, pin on your GitHub
profile.

---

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
  (60/20/20), not randomly shuffled.
- **Evaluation**: minority-class F1 drives the scheduler, early stopping,
  and final reporting. Accuracy is deliberately not used — the dataset
  is heavily imbalanced.

## Citation

If you build on this work, please cite the original paper:

```bibtex
@inproceedings{lin2024fraudgt,
  title={FraudGT: A Simple, Effective, and Efficient Graph Transformer
         for Financial Fraud Detection},
  author={Lin, Junhong and others},
  booktitle={Proceedings of the 5th ACM International Conference on AI
             in Finance (ICAIF '24)},
  year={2024},
  doi={10.1145/3677052.3698648}
}
```

## License

Add a LICENSE file (MIT is standard) via GitHub's "Add file → Create
new file → LICENSE" template before using the code in other projects.
