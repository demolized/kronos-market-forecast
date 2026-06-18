"""Texture calibration of Kronos sampling parameters via surface roughness.

For each asset and each sampling configuration (temperature T x top_p), the
script forecasts several historical windows with Kronos-small, computes
surface-roughness parameters (Ra, Rq, Rz, RSm, Rsk, Rku, Wa) on the forecast
paths and on the realized continuation, and scores how well the forecast
*texture* matches reality. Output: results CSV, score heatmaps, a multi-scale
roughness fingerprint, a decomposition teaching figure, and report.md.

Run:  python roughness_lab/calibrate.py [--windows 6] [--horizon 64] [--paths 4]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB.parent / "Kronos"))

from roughness import fingerprint, gaussian_filter, roughness_params, texture_error
from model import Kronos, KronosTokenizer, KronosPredictor

GRID_T = [0.7, 1.0, 1.3]
GRID_P = [0.8, 0.9, 1.0]
CUTOFF_MATCH = 8     # roughness cutoff (bars) for in-horizon texture params
CUTOFF_WA = 16       # cutoff for the in-horizon Wa (waviness amplitude)
FP_CUTOFFS = [8, 24, 72, 168]   # multi-scale fingerprint on full history
CONTEXT = 400
PARAM_KEYS = ["ra", "rq", "rz", "rsm", "rsk", "rku", "wa"]


def params_for(close: np.ndarray) -> dict:
    p = roughness_params(close, CUTOFF_MATCH).as_dict()
    p["wa"] = roughness_params(close, CUTOFF_WA).wa
    return p


def window_anchors(n: int, n_windows: int, horizon: int) -> np.ndarray:
    lo = max(CONTEXT, int(n * 0.4))
    hi = n - horizon - 1
    return np.linspace(lo, hi, n_windows).astype(int)


def history_fingerprint(close: np.ndarray) -> dict:
    """Median fingerprint over non-overlapping windows of 5*cutoff bars."""
    out = {}
    for c in FP_CUTOFFS:
        w = 5 * c
        vals = [roughness_params(close[i:i + w], c).as_dict()
                for i in range(0, len(close) - w, w)]
        out[c] = {k: float(np.median([v[k] for v in vals])) for k in PARAM_KEYS}
    return out


def run_asset(name: str, df: pd.DataFrame, predictor, args, results_dir: Path) -> dict:
    n = len(df)
    anchors = window_anchors(n, args.windows, args.horizon)
    print(f"\n=== {name}: {n} bars, {args.windows} windows at {list(anchors)} ===", flush=True)

    feat_cols = ["open", "high", "low", "close", "volume", "amount"]
    ctx_dfs, x_tss, y_tss, real_params, real_closes = [], [], [], [], []
    for a in anchors:
        ctx = df.iloc[a - CONTEXT:a]
        real = df.iloc[a:a + args.horizon]
        ctx_dfs.append(ctx[feat_cols].reset_index(drop=True))
        x_tss.append(ctx["timestamps"].reset_index(drop=True))
        y_tss.append(real["timestamps"].reset_index(drop=True))
        real_closes.append(real["close"].to_numpy())
        real_params.append(params_for(real["close"].to_numpy()))

    rows, config_scores, best = [], {}, None
    for T in GRID_T:
        for top_p in GRID_P:
            torch.manual_seed(int(T * 1000) * 7919 + int(top_p * 1000))
            t0 = time.time()
            # one batched call: every window replicated for every path
            preds = predictor.predict_batch(
                df_list=[c for c in ctx_dfs for _ in range(args.paths)],
                x_timestamp_list=[x for x in x_tss for _ in range(args.paths)],
                y_timestamp_list=[y for y in y_tss for _ in range(args.paths)],
                pred_len=args.horizon, T=T, top_p=top_p, sample_count=1, verbose=False,
            )
            dt = time.time() - t0

            win_errors = []
            for wi in range(args.windows):
                paths = preds[wi * args.paths:(wi + 1) * args.paths]
                path_params = [params_for(p["close"].to_numpy()) for p in paths]
                pred_med = {k: float(np.median([pp[k] for pp in path_params])) for k in PARAM_KEYS}
                err = texture_error(pred_med, real_params[wi])
                win_errors.append(err)
                rows.append({"asset": name, "T": T, "top_p": top_p, "window": wi,
                             "anchor": int(anchors[wi]), "texture_error": err,
                             **{f"pred_{k}": pred_med[k] for k in PARAM_KEYS},
                             **{f"real_{k}": real_params[wi][k] for k in PARAM_KEYS}})
            score = float(np.mean(win_errors))
            config_scores[(T, top_p)] = score
            if best is None or score < best["score"]:
                best = {"T": T, "top_p": top_p, "score": score,
                        "paths_close": [p["close"].to_numpy() for p in preds]}
            print(f"  T={T:.1f} top_p={top_p:.2f}  texture_error={score:.4f}  ({dt:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(results_dir / f"sweep_{name}.csv", index=False)

    # ---- score heatmap ----
    grid = np.array([[config_scores[(T, p)] for p in GRID_P] for T in GRID_T])
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(grid, cmap="viridis_r")
    ax.set_xticks(range(len(GRID_P)), [f"{p:.2f}" for p in GRID_P])
    ax.set_yticks(range(len(GRID_T)), [f"{t:.1f}" for t in GRID_T])
    ax.set_xlabel("top_p"); ax.set_ylabel("temperature T")
    ax.set_title(f"{name} — texture mismatch (lower = more realistic)")
    for i in range(len(GRID_T)):
        for j in range(len(GRID_P)):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                    color="white" if grid[i, j] > grid.mean() else "black", fontsize=9)
    fig.colorbar(im, shrink=0.85)
    fig.tight_layout()
    fig.savefig(results_dir / f"heatmap_{name}.png", dpi=150)
    plt.close(fig)

    # ---- multi-scale fingerprint: history vs best-config forecasts ----
    hist_fp = history_fingerprint(df["close"].to_numpy())
    fc_ra = {c: float(np.median([roughness_params(pc, c).ra for pc in best["paths_close"]]))
             for c in (CUTOFF_MATCH, CUTOFF_WA)}
    real_ra = {c: float(np.median([roughness_params(rc, c).ra for rc in real_closes]))
               for c in (CUTOFF_MATCH, CUTOFF_WA)}
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(FP_CUTOFFS, [hist_fp[c]["ra"] for c in FP_CUTOFFS], "o-", label="history (full)")
    ax.plot(list(fc_ra), list(fc_ra.values()), "s--", label=f"forecast (T={best['T']}, top_p={best['top_p']})")
    ax.plot(list(real_ra), list(real_ra.values()), "^:", label="realized (eval windows)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("cutoff wavelength λc (bars)"); ax.set_ylabel("Ra (%)")
    ax.set_title(f"{name} — multi-scale roughness fingerprint")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / f"fingerprint_{name}.png", dpi=150)
    plt.close(fig)

    # ---- decomposition teaching figure ----
    tail = df.iloc[-800:]
    z = 100 * np.log(tail["close"].to_numpy())
    w = gaussian_filter(z, 24)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(tail["timestamps"], np.exp(z / 100), lw=.7, label="close")
    ax1.plot(tail["timestamps"], np.exp(w / 100), lw=1.6, label="waviness (λc=24 bars)")
    ax1.set_title(f"{name} — price as a surface profile")
    ax1.legend(fontsize=9); ax1.grid(alpha=.3)
    ax2.plot(tail["timestamps"], z - w, lw=.7, color="#8b5cf6")
    ax2.axhline(0, color="gray", lw=.5)
    ax2.set_ylabel("roughness (%)"); ax2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(results_dir / f"decomposition_{name}.png", dpi=150)
    plt.close(fig)

    med = lambda key, sel: float(np.median([r[key] for r in rows
                                            if r["T"] == sel[0] and r["top_p"] == sel[1]]))
    return {
        "asset": name,
        "bars": n,
        "best_T": best["T"],
        "best_top_p": best["top_p"],
        "best_score": best["score"],
        "scores": {f"T{T}_p{p}": s for (T, p), s in config_scores.items()},
        "history_fingerprint": hist_fp,
        "best_pred_vs_real": {k: {"pred": med(f"pred_{k}", (best["T"], best["top_p"])),
                                  "real": med(f"real_{k}", (best["T"], best["top_p"]))}
                              for k in PARAM_KEYS},
    }


def write_report(summaries: list, args, results_dir: Path) -> None:
    L = []
    L.append("# Kronos texture calibration via surface-roughness analysis\n")
    L.append("Price is treated as a measured surface profile: an ISO 16610-21 Gaussian filter "
             "splits log-price into **waviness** (trend, cutoff λc) and **roughness** (texture). "
             "Parameters: **Ra/Rq** mean/RMS roughness amplitude (%), **Rz** mean peak-to-valley (%), "
             "**RSm** mean wiggle spacing (bars), **Rsk/Rku** texture skew/kurtosis, **Wa** waviness "
             "amplitude (%). Forecast paths from Kronos-small were scored by how closely their "
             "texture matches the realized continuation (mean |log-ratio| across parameters, "
             "|difference| for Rsk — lower is better).\n")
    L.append(f"Setup: context {CONTEXT} bars, horizon {args.horizon} bars, {args.paths} sampled "
             f"paths x {args.windows} windows per configuration, in-horizon cutoffs "
             f"λc={CUTOFF_MATCH} (roughness) / {CUTOFF_WA} (Wa). Model: Kronos-small (CPU).\n")
    for s in summaries:
        L.append(f"\n## {s['asset']}  ({s['bars']} bars)\n")
        L.append(f"**Best sampling configuration: T={s['best_T']}, top_p={s['best_top_p']}** "
                 f"(texture error {s['best_score']:.4f})\n")
        L.append("\n| config | texture error |\n|---|---|")
        for k, v in sorted(s["scores"].items(), key=lambda kv: kv[1]):
            L.append(f"| {k} | {v:.4f} |")
        L.append("\n**Best-config forecast texture vs realized** (medians over windows):\n")
        L.append("| param | forecast | realized |\n|---|---|---|")
        for k, pv in s["best_pred_vs_real"].items():
            L.append(f"| {k.upper()} | {pv['pred']:.4g} | {pv['real']:.4g} |")
        L.append("\n**Multi-scale fingerprint of history** (medians, full series):\n")
        L.append("| λc (bars) | " + " | ".join(k.upper() for k in PARAM_KEYS) + " |")
        L.append("|---|" + "---|" * len(PARAM_KEYS))
        for c, vals in s["history_fingerprint"].items():
            L.append(f"| {c} | " + " | ".join(f"{vals[k]:.3g}" for k in PARAM_KEYS) + " |")
        L.append(f"\n![heatmap](heatmap_{s['asset']}.png)\n")
        L.append(f"![fingerprint](fingerprint_{s['asset']}.png)\n")
        L.append(f"![decomposition](decomposition_{s['asset']}.png)\n")
    L.append("\n## Caveats\n")
    L.append("- Texture match says forecasts *look statistically like* the market, not that they "
             "predict direction; it complements (not replaces) error metrics like MAE.\n"
             "- AAPL bars exist only during trading sessions, so a 'bar' wavelength is trading "
             "time, not wall-clock time.\n"
             "- Windows/paths are modest because everything ran on CPU; the GPU pipeline in "
             "`gpu_finetune/` scales this up and applies the same scoring to checkpoint selection.\n")
    (results_dir / "report.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", default=["BTCUSDT_1h", "AAPL_1h"])
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--paths", type=int, default=4)
    args = ap.parse_args()

    results_dir = LAB / "results"
    results_dir.mkdir(exist_ok=True)

    print("Loading Kronos-small (CPU)...", flush=True)
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    tokenizer.eval(); model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    summaries = []
    for name in args.assets:
        df = pd.read_csv(LAB / "data" / f"{name}.csv", parse_dates=["timestamps"])
        summaries.append(run_asset(name, df, predictor, args, results_dir))
        (results_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    write_report(summaries, args, results_dir)
    print("\nDone. See roughness_lab/results/report.md", flush=True)


if __name__ == "__main__":
    main()
