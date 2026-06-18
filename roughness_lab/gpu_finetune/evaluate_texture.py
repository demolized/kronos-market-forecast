"""Standalone texture evaluation of any Kronos checkpoint.

Scores how realistically a (tokenizer, predictor) pair reproduces the
surface-roughness texture of held-out data. Use it to compare the pretrained
baseline against fine-tuned checkpoints (best_model, best_texture, epoch_NN).

Example:
  python evaluate_texture.py --model finetuned/btc_1h_rough/basemodel/best_texture \
      --tokenizer finetuned/btc_1h_rough/tokenizer/best_model \
      --csv ../data/BTCUSDT_1h.csv --device cuda:0
"""
import argparse
from types import SimpleNamespace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_rough import TextureEvaluator, PARAM_KEYS  # noqa: E402
from model import Kronos, KronosTokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NeoQuasar/Kronos-small")
    ap.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--paths", type=int, default=6)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--train-ratio", type=float, default=0.85,
                    help="windows are drawn after this fraction (the val region)")
    args = ap.parse_args()

    config = SimpleNamespace(
        data_path=args.csv, train_ratio=args.train_ratio,
        val_ratio=1.0 - args.train_ratio, lookback_window=args.context,
        max_context=args.context,
    )
    rough_cfg = {"eval_horizon": args.horizon, "eval_windows": args.windows,
                 "eval_paths": args.paths, "eval_T": args.T, "eval_top_p": args.top_p}

    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer).eval()
    model = Kronos.from_pretrained(args.model).eval()
    evaluator = TextureEvaluator(config, rough_cfg, args.device)
    score = evaluator.score(model, tokenizer)
    print(f"\nmodel:     {args.model}\ntokenizer: {args.tokenizer}")
    print(f"texture_error = {score:.4f}  (windows={args.windows}, paths={args.paths}, "
          f"T={args.T}, top_p={args.top_p}; lower is better)")


if __name__ == "__main__":
    main()
