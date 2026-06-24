# saage-fashion-mnist

A complete, reproducible artifact of an **autonomous ML hill-climb on Fashion-MNIST**,
produced end-to-end by the [saage](https://github.com/cgpadwick/saage) workflow engine
(the `greenfield_ml` flow). An LLM proposes one change per experiment; saage
deterministically trains, evaluates, and keeps-or-reverts each one — no human in the loop.

## Result

| | accuracy |
|---|---|
| Baseline CNN (validation) | 0.9273 |
| **Best validation** (selection metric, 30 experiments) | **0.9449** |
| **Held-out TEST** (retrained winner, evaluated once) | **0.9393** |

**No selection bias.** Every keep/revert decision was made on a **validation split**
(an 80/20 split of the 60k training set). The headline **0.9393 is the held-out
10k test set**, evaluated a single time on the winning configuration *after* it was
retrained from scratch — the test set never influenced selection. (Fashion-MNIST
context: a well-tuned CNN lands ~0.93–0.94; ~0.95+ needs heavy architectures.)

## How it ran

`saage run flows/greenfield_ml/flow.yaml` with: Fashion-MNIST, `target_accuracy=0.94`,
`train_epochs=15`, `max_iters=30`. 30 hill-climb experiments, **11 kept**, on a single
RTX 4070. The LLM (deepseek-v4-flash via OpenRouter) only wrote code + proposed ideas;
training/eval/keep-revert were deterministic harness steps.

## What's here

- **`report.html`** — the self-contained run report: outcome, per-experiment table,
  and an inline-SVG hill-climb chart (green dots = kept, red ✕ = reverted). Open it directly.
- **`research_log.md`** — the running log the proposer read each iteration: a one-paragraph
  summary of every experiment + its outcome.
- **`experiments.jsonl`** — the structured ledger: one row per experiment
  (proposal, files changed, candidate vs best validation accuracy, kept/reverted, commit).
- **`model.py` / `train.py` / `evaluate.py`** — the winning code (the final kept state).
  `train.py` does the 80/20 train/val split; `evaluate.py --split {val,test}` evaluates
  the held-out splits.
- **`checkpoints/best.pt`** — the retrained winning model weights (the 0.9393 model).
- **`proposals/`** — the latest proposal + its summary.
- **`logs/training.log`** — per-epoch train/val accuracy.
- **Git history** — each commit is a *kept* experiment: `baseline score 0.927` →
  11 improvements → `keep score 0.9449`. `git log --oneline` is the climb.

## Reproduce

```bash
# 1. the engine
git clone https://github.com/cgpadwick/saage && cd saage
pip install -e .

# 2. fetch the data into this artifact dir + re-evaluate the winning model
cd /path/to/saage-fashion-mnist
python download_data.py
python evaluate.py --split test           # -> Accuracy (test): ~0.9393

# 3. or re-run the whole autonomous hill-climb from scratch
OPENROUTER_API_KEY=... saage run flows/greenfield_ml/flow.yaml \
  --workspace ./run --set target_accuracy=0.94 --set train_epochs=15 --set max_iters=30
```

(`data/` and the venv are git-ignored — the dataset is re-fetched by `download_data.py`.)
