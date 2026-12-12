"""Evaluate Chronos-3 Tiny zero-shot + text steering on real M5 data.

Part A (weekly): 300 sampled item x store series, context 143 weeks,
horizon 13 weeks. Chronos-3 Tiny vs seasonal-naive (52-week lag).
Part B (daily, text steering): 60 FOODS series, forecast 2015-11-20..12-03
(14 days containing Thanksgiving 2015-11-26) from 365 days of context,
without text vs with a hand-written restricted-vocabulary statement
describing the Thanksgiving spike (the Bedrock LLM translator step is
replaced by hand translation, as in Amazon's own notebook example where a
translation is edited by hand). Spike height estimated from each series'
Thanksgiving 2014 lift vs surrounding weeks — no future data used.

Requires: pip install "chronos-forecasting>=3.0" (downloads amazon/chronos-3-tiny
and, for text, the Qwen3-Embedding-0.6B text encoder).
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronos_eval import mae, seasonal_naive, wape

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MODEL_ID = "amazon/chronos-3-tiny"
SEED = 20261211


def part_a_weekly(pipeline) -> dict:
    df = pd.read_csv(ROOT / "data" / "m5_weekly_extract.csv.gz", parse_dates=["week_start"])
    df["id"] = df.item_id + "_" + df.store_id
    rng = np.random.default_rng(SEED)
    ids = rng.choice(sorted(df.id.unique()), size=300, replace=False)
    df = df[df.id.isin(ids)].sort_values(["id", "week_start"])
    horizon = 13
    context, actuals, naive = [], [], []
    for sid, g in df.groupby("id"):
        y = g.units.values
        context.append(pd.DataFrame({"id": sid, "timestamp": g.week_start.values[:-horizon],
                                     "target": y[:-horizon]}))
        actuals.append(y[-horizon:])
        naive.append(seasonal_naive(y[:-horizon], horizon, season=52))
    context_df = pd.concat(context)
    t0 = time.time()
    pred = pipeline.predict_df(context_df, prediction_length=horizon,
                               quantile_levels=[0.1, 0.5, 0.9], id_column="id")
    elapsed = time.time() - t0
    pred = pred.sort_values(["id", "timestamp"])
    chronos = pred["predictions"].values.reshape(len(ids), horizon)
    actuals = np.array(actuals); naive = np.array(naive)
    return {
        "series": len(ids), "context_weeks": 143, "horizon_weeks": horizon,
        "chronos_wape": wape(actuals, chronos), "chronos_mae": mae(actuals, chronos),
        "seasonal_naive_wape": wape(actuals, naive), "seasonal_naive_mae": mae(actuals, naive),
        "predict_seconds": elapsed,
    }, actuals, chronos, naive


def thanksgiving_lift(g: pd.DataFrame) -> float:
    """2014 Thanksgiving week units vs mean of 2 weeks before/after (ratio)."""
    g = g.set_index("date").units
    tg = pd.Timestamp("2014-11-27")
    event = g.loc[tg - pd.Timedelta(days=2): tg + pd.Timedelta(days=4)].mean()
    base = pd.concat([g.loc[tg - pd.Timedelta(days=16): tg - pd.Timedelta(days=3)],
                      g.loc[tg + pd.Timedelta(days=5): tg + pd.Timedelta(days=18)]]).mean()
    return float(event / base) if base > 0 else 1.0


def part_b_text(pipeline) -> dict:
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    df = pd.read_csv(ROOT / "data" / "m5_daily_foods_extract.csv.gz", parse_dates=["date"])
    cutoff = pd.Timestamp("2015-11-19")          # last context day
    horizon = 14                                  # 2015-11-20 .. 2015-12-03
    tg_step = (pd.Timestamp("2015-11-26") - cutoff).days - 1   # step index of Thanksgiving
    context, actuals, items = [], [], {}
    for sid, g in df.groupby("series_id"):
        g = g.sort_values("date")
        ctx = g[g.date <= cutoff].tail(365)
        context.append(pd.DataFrame({"id": sid, "timestamp": ctx.date.values,
                                     "target": ctx.units.values}))
        actuals.append(g[g.date > cutoff].head(horizon).units.values)
        lift = thanksgiving_lift(g)
        ctx_range = float(ctx.units.max() - ctx.units.min())
        height = float(np.clip((lift - 1) * ctx.units.tail(28).mean() / max(ctx_range, 1), 0.02, 1.5))
        sentence = (
            "a temporary positive level shift, occurring "
            f"{tg_step - 1} steps into the forecast window, returning to the previous "
            f"baseline {tg_step + 1} steps into the forecast window, coming back "
            f"steadily over 3 steps, with a height about {height:.2f} of the context range."
        )
        items[sid] = ItemTranslation(
            cutoff=cutoff,
            statements=(Statement(sentence, type="level_shift",
                                  episodes=((tg_step - 1, tg_step + 3),)),),
        )
    context_df = pd.concat(context)
    actuals = np.array(actuals)
    t0 = time.time()
    pred_plain = pipeline.predict_df(context_df, prediction_length=horizon,
                                     quantile_levels=[0.1, 0.5, 0.9], id_column="id")
    texts = ForecastTexts(freq="D", prediction_length=horizon,
                          text_version=pipeline.model.text_config.text_version, items=items)
    pred_text = pipeline.predict_df(context_df, text=texts, prediction_length=horizon,
                                    quantile_levels=[0.1, 0.5, 0.9], id_column="id")
    elapsed = time.time() - t0
    n = actuals.shape[0]
    plain = pred_plain.sort_values(["id", "timestamp"])["predictions"].values.reshape(n, horizon)
    text = pred_text.sort_values(["id", "timestamp"])["predictions"].values.reshape(n, horizon)
    return {
        "series": n, "context_days": 365, "horizon_days": horizon,
        "window": "2015-11-20..2015-12-03 (contains Thanksgiving 2015-11-26)",
        "wape_without_text": wape(actuals, plain), "mae_without_text": mae(actuals, plain),
        "wape_with_text": wape(actuals, text), "mae_with_text": mae(actuals, text),
        "predict_seconds_both": elapsed,
    }, actuals, plain, text


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    import torch
    from chronos import Chronos3Pipeline

    pipeline = Chronos3Pipeline.from_pretrained(MODEL_ID, device_map="cpu")
    a, a_act, a_chr, a_nav = part_a_weekly(pipeline)
    print("Part A:", json.dumps(a, indent=2))
    b, b_act, b_plain, b_text = part_b_text(pipeline)
    print("Part B:", json.dumps(b, indent=2))

    summary = {"model": MODEL_ID, "device": "cpu", "torch": torch.__version__,
               "part_a_weekly_zero_shot": a, "part_b_daily_text_steering": b}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"actual": a_act.ravel(), "chronos": a_chr.ravel(),
                  "seasonal_naive": a_nav.ravel()}).to_csv(
        RESULTS / "weekly_forecasts.csv.gz", index=False, compression="gzip")
    pd.DataFrame({"actual": b_act.ravel(), "without_text": b_plain.ravel(),
                  "with_text": b_text.ravel()}).to_csv(
        RESULTS / "thanksgiving_forecasts.csv.gz", index=False, compression="gzip")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Seasonal naive", "Chronos-3 Tiny"],
                [a["seasonal_naive_wape"], a["chronos_wape"]])
    axes[0].set_ylabel("WAPE (13-week horizon)")
    axes[0].set_title(f"Weekly zero-shot, {a['series']} M5 series")
    days = np.arange(b_act.shape[1])
    axes[1].plot(days, b_act.mean(axis=0), label="actual (mean)")
    axes[1].plot(days, b_plain.mean(axis=0), label="without text")
    axes[1].plot(days, b_text.mean(axis=0), label="with Thanksgiving note")
    axes[1].axvline(6, color="grey", ls="--", lw=0.8)
    axes[1].set_xlabel("Days from 2015-11-20 (dashed = Thanksgiving)")
    axes[1].set_ylabel("Mean units across 60 FOODS series")
    axes[1].set_title("Text steering around Thanksgiving"); axes[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS / "chronos_results.png", dpi=150)


if __name__ == "__main__":
    main()
