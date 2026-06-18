# Roughness-aware Kronos fine-tuning (GPU-ready)

Fine-tunes Kronos on your data with **surface-roughness checkpoint selection**:
every epoch, sampled forecasts of held-out windows are scored against the
realized continuation using surface-texture parameters (Ra, Rq, Rz, RSm, Rsk,
Rku, Wa — see `../roughness.py`), and the checkpoint with the most realistic
*texture* is kept alongside the usual lowest-val-loss one.

## Files

| file | purpose |
|---|---|
| `train_rough.py` | orchestrator: upstream tokenizer phase + roughness-aware predictor phase |
| `evaluate_texture.py` | score any checkpoint (or the pretrained baseline) post-hoc |
| `config_btc_1h.yaml` | BTC/USDT 1h experiment (edit absolute paths first) |
| `config_aapl_1h.yaml` | AAPL 1h experiment (edit absolute paths first) |
| `config_smoke_cpu.yaml` | minutes-long CPU smoke test of the whole pipeline |

Everything reuses the upstream `Kronos/finetune_csv` code (dataset, loaders,
tokenizer trainer, config loader) — no files in the clone are modified.

## Setup on the GPU box

```bash
git clone https://github.com/shiyu-coder/Kronos
# copy the roughness_lab/ folder (this folder + roughness.py + data/) next to the clone:
#   <root>/Kronos
#   <root>/roughness_lab/...
pip install -r Kronos/requirements.txt
pip install pyyaml tabulate          # config parsing + markdown tables
```

Then edit the two `/ABSOLUTE/PATH/...` entries in the config you want to run.

## Run

```bash
cd roughness_lab/gpu_finetune

# single GPU (tokenizer phase + predictor phase, in order)
python train_rough.py --config config_btc_1h.yaml

# multiple GPUs: tokenizer phase is single-process, predictor phase is DDP —
# 1) run with experiment.train_basemodel: false   (tokenizer only)
# 2) run with experiment.train_tokenizer: false   under torchrun:
torchrun --standalone --nproc_per_node=4 train_rough.py --config config_btc_1h.yaml
```

Before running, set `roughness.eval_T` / `eval_top_p` in the config to the
best sampling configuration reported by the calibration study
(`roughness_lab/results/report.md`) so checkpoint selection happens at the
operating point you will actually use.

## Outputs (under `finetuned/<exp_name>/basemodel/`)

- `best_model/` — lowest validation loss (upstream behavior)
- `best_texture/` — lowest texture error (this pipeline's addition)
- `epoch_NN/` — every epoch (`roughness.save_every_epoch: true`)
- `metrics_log.csv` — per-epoch train loss, val loss, texture error
- `ranking.md` — summary table + which epoch won each criterion

## Compare checkpoints (including the pretrained baseline)

```bash
python evaluate_texture.py --csv ../data/BTCUSDT_1h.csv --device cuda:0   # baseline
python evaluate_texture.py --csv ../data/BTCUSDT_1h.csv --device cuda:0 \
    --model finetuned/btc_1h_rough/basemodel/best_texture \
    --tokenizer finetuned/btc_1h_rough/tokenizer/best_model
```

## Expected runtime (estimates)

- BTC 1h config (~22k train windows, batch 64, 512 ctx): roughly 3–6 min/epoch
  predictor on an A100-class GPU, tokenizer phase faster; texture eval adds
  seconds per epoch on GPU. Whole BTC experiment ≈ 1–2 h single GPU.
- The CPU smoke test (`config_smoke_cpu.yaml`) runs the full plumbing in
  minutes and was verified on this machine — see the bottom of this file.

## Why texture selection?

Validation token-loss rewards average correctness; it can prefer checkpoints
whose samples are too smooth (volatility-damped). The texture criterion keeps
the checkpoint whose *generated* price paths statistically resemble real
market texture (noise amplitude Ra/Rq, swing size Rz, wiggle spacing RSm,
tail shape Rku) at your chosen sampling settings. Direction accuracy and
texture realism are complementary — `metrics_log.csv` lets you see both.
