"""Roughness-aware Kronos fine-tuning (GPU-ready).

Wraps the repo's finetune_csv pipeline:
  * phase 1: tokenizer fine-tune — runs the repo's finetune_tokenizer.py
    unchanged (skipped if experiment.train_tokenizer is false);
  * phase 2: predictor fine-tune — same objective/optimizer/schedule as the
    repo's finetune_base_model.py, plus per-epoch checkpoints and a
    surface-roughness texture evaluation (Ra/Rq/Rz/RSm/Rsk/Rku/Wa of sampled
    forecasts vs realized validation windows). Two "best" checkpoints are
    kept: best_model (lowest val loss, as upstream) and best_texture (lowest
    texture error). metrics_log.csv + ranking.md let you compare.

Single GPU / CPU:   python train_rough.py --config config_btc_1h.yaml
Multi-GPU (DDP):    torchrun --standalone --nproc_per_node=N train_rough.py --config ...
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
REPO = LAB.parent / "Kronos"
FTCSV = REPO / "finetune_csv"
for p in (str(LAB), str(REPO), str(FTCSV)):
    sys.path.insert(0, p)

from roughness import roughness_params, texture_error  # noqa: E402
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402
from config_loader import ConfigLoader, CustomFinetuneConfig  # noqa: E402
from finetune_base_model import create_dataloaders, setup_logging  # noqa: E402
from finetune_tokenizer import set_seed, train_tokenizer  # noqa: E402
from finetune_tokenizer import setup_logging as setup_tok_logging  # noqa: E402

PARAM_KEYS = ["ra", "rq", "rz", "rsm", "rsk", "rku", "wa"]


def params_for(close: np.ndarray, cutoff: int, wa_cutoff: int) -> dict:
    p = roughness_params(close, cutoff).as_dict()
    p["wa"] = roughness_params(close, wa_cutoff).wa
    return p


class TextureEvaluator:
    """Forecasts held-out validation windows and scores texture realism."""

    def __init__(self, config, rough_cfg: dict, device):
        df = pd.read_csv(config.data_path, parse_dates=["timestamps"])
        df = df.sort_values("timestamps").reset_index(drop=True)
        n = len(df)
        val_start = int(n * config.train_ratio)
        val_end = int(n * (config.train_ratio + config.val_ratio))
        self.df = df
        self.context = config.lookback_window
        self.horizon = int(rough_cfg.get("eval_horizon", 64))
        self.paths = int(rough_cfg.get("eval_paths", 4))
        self.T = float(rough_cfg.get("eval_T", 1.0))
        self.top_p = float(rough_cfg.get("eval_top_p", 0.9))
        self.cutoff = int(rough_cfg.get("cutoff", 8))
        self.wa_cutoff = int(rough_cfg.get("wa_cutoff", 16))
        self.max_context = config.max_context
        self.device = device
        k = int(rough_cfg.get("eval_windows", 4))
        lo = max(self.context, val_start + self.context)
        hi = val_end - self.horizon - 1
        if hi <= lo:  # validation slice too small: fall back to series tail
            lo, hi = max(self.context, n // 2), n - self.horizon - 1
        self.anchors = np.linspace(lo, hi, k).astype(int)
        feat = ["open", "high", "low", "close", "volume", "amount"]
        self.ctx_dfs, self.x_tss, self.y_tss, self.real_params = [], [], [], []
        for a in self.anchors:
            ctx = df.iloc[a - self.context:a]
            real = df.iloc[a:a + self.horizon]
            self.ctx_dfs.append(ctx[feat].reset_index(drop=True))
            self.x_tss.append(ctx["timestamps"].reset_index(drop=True))
            self.y_tss.append(real["timestamps"].reset_index(drop=True))
            self.real_params.append(params_for(real["close"].to_numpy(), self.cutoff, self.wa_cutoff))

    @torch.no_grad()
    def score(self, model, tokenizer) -> float:
        predictor = KronosPredictor(model, tokenizer, device=self.device, max_context=self.max_context)
        preds = predictor.predict_batch(
            df_list=[c for c in self.ctx_dfs for _ in range(self.paths)],
            x_timestamp_list=[x for x in self.x_tss for _ in range(self.paths)],
            y_timestamp_list=[y for y in self.y_tss for _ in range(self.paths)],
            pred_len=self.horizon, T=self.T, top_p=self.top_p, sample_count=1, verbose=False,
        )
        errs = []
        for wi in range(len(self.anchors)):
            pp = [params_for(p["close"].to_numpy(), self.cutoff, self.wa_cutoff)
                  for p in preds[wi * self.paths:(wi + 1) * self.paths]]
            med = {k: float(np.median([q[k] for q in pp])) for k in PARAM_KEYS}
            errs.append(texture_error(med, self.real_params[wi]))
        return float(np.mean(errs))


def run_tokenizer_phase(config) -> None:
    """Upstream tokenizer fine-tune, invoked as a function.

    Deliberately not via `python finetune_tokenizer.py --config ...`: that
    script's main() has a scoping bug (`import json, os` inside a branch
    shadows the module-level `os`) that crashes the pretrained-tokenizer
    path. Calling train_tokenizer() directly sidesteps it without touching
    the upstream clone."""
    print("\n=== Phase 1: tokenizer fine-tune (upstream trainer) ===", flush=True)
    device = torch.device("cuda" if config.use_cuda and torch.cuda.is_available() else "cpu")
    os.makedirs(config.tokenizer_save_path, exist_ok=True)
    logger = setup_tok_logging(config.exp_name, os.path.join(config.base_save_path, "logs"), 0)
    set_seed(config.seed)
    print(f"Loading pretrained tokenizer: {config.pretrained_tokenizer_path}")
    tokenizer = KronosTokenizer.from_pretrained(config.pretrained_tokenizer_path).to(device)
    best = train_tokenizer(tokenizer, device, config, config.tokenizer_save_path, logger)
    print(f"Tokenizer phase done (best val loss {best:.4f}) -> {config.tokenizer_save_path}", flush=True)


def run_predictor_phase(config_path: str, config, rough_cfg: dict) -> None:
    use_ddp_env = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if use_ddp_env and torch.cuda.is_available() and not dist.is_initialized():
        dist.init_process_group(backend=os.environ.get("DIST_BACKEND", "nccl"))
    use_ddp = dist.is_available() and dist.is_initialized()

    if config.use_cuda and torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", str(config.device_id)))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    print(f"\n=== Phase 2: predictor fine-tune (device={device}, ddp={use_ddp}) ===", flush=True)

    set_seed(config.seed)
    save_dir = Path(config.basemodel_save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(config.exp_name, str(Path(config.base_save_path) / "logs"), rank)

    # tokenizer: prefer the just-finetuned one, fall back to pretrained
    tok_best = Path(config.tokenizer_save_path) / "best_model"
    tok_src = str(tok_best) if tok_best.exists() else config.pretrained_tokenizer_path
    print(f"Tokenizer: {tok_src}")
    tokenizer = KronosTokenizer.from_pretrained(tok_src).to(device).eval()
    model = Kronos.from_pretrained(config.pretrained_predictor_path).to(device)

    evaluator = TextureEvaluator(config, rough_cfg, device) if rank == 0 else None
    eval_every = int(rough_cfg.get("eval_every", 1))
    save_epochs = bool(rough_cfg.get("save_every_epoch", True))

    train_loader, val_loader, train_ds, val_ds, train_sampler, _ = create_dataloaders(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.predictor_learning_rate,
                                  betas=(config.adam_beta1, config.adam_beta2),
                                  weight_decay=config.adam_weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.predictor_learning_rate,
        steps_per_epoch=len(train_loader), epochs=config.basemodel_epochs,
        pct_start=0.03, div_factor=10)
    if use_ddp:
        lr_ = int(os.environ.get("LOCAL_RANK", "0"))
        model = DDP(model, device_ids=[lr_], output_device=lr_)
    raw = lambda: model.module if use_ddp else model

    history, best_val, best_tex = [], float("inf"), float("inf")
    for epoch in range(config.basemodel_epochs):
        t0 = time.time()
        model.train()
        train_ds.set_epoch_seed(epoch * 10000)
        val_ds.set_epoch_seed(0)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        tr_loss, tr_n = 0.0, 0
        for bi, (bx, bs) in enumerate(train_loader):
            bx, bs = bx.to(device, non_blocking=True), bs.to(device, non_blocking=True)
            with torch.no_grad():
                t0_, t1_ = tokenizer.encode(bx, half=True)
            logits = raw()(t0_[:, :-1], t1_[:, :-1], bs[:, :-1, :])
            loss, _, _ = raw().head.compute_loss(logits[0], logits[1], t0_[:, 1:], t1_[:, 1:])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw().parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item(); tr_n += 1
            if (bi + 1) % config.log_interval == 0 and rank == 0:
                print(f"[epoch {epoch+1}/{config.basemodel_epochs} step {bi+1}/{len(train_loader)}] "
                      f"loss {loss.item():.4f}", flush=True)

        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for bx, bs in val_loader:
                bx, bs = bx.to(device, non_blocking=True), bs.to(device, non_blocking=True)
                t0_, t1_ = tokenizer.encode(bx, half=True)
                logits = raw()(t0_[:, :-1], t1_[:, :-1], bs[:, :-1, :])
                loss, _, _ = raw().head.compute_loss(logits[0], logits[1], t0_[:, 1:], t1_[:, 1:])
                va_loss += loss.item(); va_n += 1
        if use_ddp:
            agg = torch.tensor([tr_loss, tr_n, va_loss, va_n], dtype=torch.float64, device=device)
            dist.all_reduce(agg, op=dist.ReduceOp.SUM)
            tr_loss, tr_n, va_loss, va_n = agg.tolist()
        avg_tr = tr_loss / max(tr_n, 1)
        avg_va = va_loss / max(va_n, 1)

        tex = float("nan")
        if rank == 0 and (epoch + 1) % eval_every == 0:
            tex = evaluator.score(raw(), tokenizer)

        if rank == 0:
            dt = time.time() - t0
            print(f"--- epoch {epoch+1}: train {avg_tr:.4f}  val {avg_va:.4f}  "
                  f"texture_error {tex:.4f}  ({dt:.0f}s) ---", flush=True)
            logger.info(f"epoch {epoch+1}: train={avg_tr:.4f} val={avg_va:.4f} texture={tex:.4f}")
            history.append({"epoch": epoch + 1, "train_loss": avg_tr,
                            "val_loss": avg_va, "texture_error": tex})
            pd.DataFrame(history).to_csv(save_dir / "metrics_log.csv", index=False)
            if save_epochs:
                raw().save_pretrained(str(save_dir / f"epoch_{epoch+1:02d}"))
            if avg_va < best_val:
                best_val = avg_va
                raw().save_pretrained(str(save_dir / "best_model"))
            if np.isfinite(tex) and tex < best_tex:
                best_tex = tex
                raw().save_pretrained(str(save_dir / "best_texture"))

    if rank == 0:
        hist = pd.DataFrame(history)
        try:
            table = hist.to_markdown(index=False)  # needs the optional 'tabulate' package
        except ImportError:
            table = hist.to_string(index=False)
        lines = ["# Checkpoint ranking\n",
                 f"Best val loss: epoch {int(hist.loc[hist.val_loss.idxmin(), 'epoch'])} "
                 f"({hist.val_loss.min():.4f}) -> `best_model/`",
                 f"Best texture:  epoch {int(hist.loc[hist.texture_error.idxmin(), 'epoch'])} "
                 f"({hist.texture_error.min():.4f}) -> `best_texture/`\n",
                 table]
        (save_dir / "ranking.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nDone. Checkpoints + metrics_log.csv + ranking.md in {save_dir}", flush=True)
    if use_ddp:
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    config = CustomFinetuneConfig(args.config)
    rough_cfg = ConfigLoader(args.config).config.get("roughness", {})
    config.print_config_summary()
    print(f"Roughness settings: {rough_cfg}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and config.train_tokenizer:
        raise SystemExit(
            "Under torchrun, run the tokenizer phase first as a single process\n"
            "  python train_rough.py --config <cfg with train_basemodel: false>\n"
            "then launch torchrun with experiment.train_tokenizer: false."
        )
    if config.train_tokenizer:
        run_tokenizer_phase(config)
    else:
        print("experiment.train_tokenizer = false -> skipping tokenizer phase")
    if config.train_basemodel:
        run_predictor_phase(args.config, config, rough_cfg)


if __name__ == "__main__":
    main()
