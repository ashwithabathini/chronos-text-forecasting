"""Fallback evaluation: restricted-vocabulary event-note layer around a
classical base forecaster, on the same M5 windows as run_evaluation.py.

Used because Chronos-3 Tiny weights could not be downloaded in the build VM
(network approval timed out). These are NOT Chronos-3 results. Run
run_evaluation.py where Hugging Face download is available for the real
Chronos-3 Tiny numbers.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronos_eval import mae, seasonal_naive, wape
from chronos_eval.event_layer import apply_note
from run_evaluation import thanksgiving_lift

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SEED = 20261211


def seasonal_profile_forecast(history: np.ndarray, horizon: int, season: int = 52):
    """Last year's seasonal shape scaled by recent level vs same weeks last year."""
    shape = history[-season:-season + horizon]
    recent = history[-13:].mean()
    year_ago = history[-season - 13:-season].mean()
    scale = recent / year_ago if year_ago > 0 else 1.0
    return np.maximum(shape * scale, 0)


def part_a():
    df = pd.read_csv(ROOT / "data" / "m5_weekly_extract.csv.gz", parse_dates=["week_start"])
    df["id"] = df.item_id + "_" + df.store_id
    rng = np.random.default_rng(SEED)
    ids = rng.choice(sorted(df.id.unique()), size=300, replace=False)
    horizon = 13
    actuals, naive, base = [], [], []
    for sid, g in df[df.id.isin(ids)].sort_values(["id", "week_start"]).groupby("id"):
        y = g.units.values
        actuals.append(y[-horizon:])
        naive.append(seasonal_naive(y[:-horizon], horizon, season=52))
        base.append(seasonal_profile_forecast(y[:-horizon], horizon))
    actuals, naive, base = map(np.array, (actuals, naive, base))
    return ({"series": len(ids), "context_weeks": 143, "horizon_weeks": horizon,
             "seasonal_naive_wape": wape(actuals, naive), "seasonal_naive_mae": mae(actuals, naive),
             "seasonal_profile_wape": wape(actuals, base), "seasonal_profile_mae": mae(actuals, base)},
            actuals, base, naive)


def part_b():
    df = pd.read_csv(ROOT / "data" / "m5_daily_foods_extract.csv.gz", parse_dates=["date"])
    cutoff = pd.Timestamp("2015-11-19"); horizon = 14
    tg_step = (pd.Timestamp("2015-11-26") - cutoff).days - 1
    actuals, plain, noted = [], [], []
    for sid, g in df.groupby("series_id"):
        g = g.sort_values("date")
        ctx = g[g.date <= cutoff].tail(365)
        y = ctx.units.values
        # base: same-weekday mean of the 4 most recent matching weekdays
        base = np.array([np.mean([y[i] for i in
                                  (len(y) - 7 + d - 7 * w for w in range(6))
                                  if 0 <= i < len(y)][:4])
                         for d in range(horizon)])
        lift = thanksgiving_lift(g)
        ctx_range = float(y.max() - y.min())
        height = float(np.clip((lift - 1) * y[-28:].mean() / max(ctx_range, 1), 0.02, 1.5))
        sentence = (
            "a temporary positive level shift, occurring "
            f"{tg_step - 1} steps into the forecast window, returning to the previous "
            f"baseline {tg_step + 1} steps into the forecast window, coming back "
            f"steadily over 3 steps, with a height about {height:.2f} of the context range.")
        actuals.append(g[g.date > cutoff].head(horizon).units.values)
        plain.append(base)
        noted.append(apply_note(base, sentence, ctx_range))
    actuals, plain, noted = map(np.array, (actuals, plain, noted))
    return ({"series": len(actuals), "context_days": 365, "horizon_days": horizon,
             "window": "2015-11-20..2015-12-03 (contains Thanksgiving 2015-11-26)",
             "wape_without_note": wape(actuals, plain), "mae_without_note": mae(actuals, plain),
             "wape_with_note": wape(actuals, noted), "mae_with_note": mae(actuals, noted)},
            actuals, plain, noted)


def main():
    RESULTS.mkdir(exist_ok=True)
    a, a_act, a_base, a_nav = part_a()
    b, b_act, b_plain, b_noted = part_b()
    summary = {
        "mode": "FALLBACK event-note layer around classical base forecaster — "
                "NOT Chronos-3. Chronos-3 Tiny weights download was blocked in "
                "the build VM (network approval timed out); run_evaluation.py "
                "contains the real Chronos-3 evaluation.",
        "part_a_weekly": a, "part_b_daily_event_note": b,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    pd.DataFrame({"actual": b_act.ravel(), "without_note": b_plain.ravel(),
                  "with_note": b_noted.ravel()}).to_csv(
        RESULTS / "thanksgiving_forecasts.csv.gz", index=False, compression="gzip")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Seasonal naive", "Seasonal profile"],
                [a["seasonal_naive_wape"], a["seasonal_profile_wape"]])
    axes[0].set_ylabel("WAPE (13-week horizon)")
    axes[0].set_title(f"Weekly base forecasters, {a['series']} M5 series")
    days = np.arange(b_act.shape[1])
    axes[1].plot(days, b_act.mean(axis=0), label="actual (mean)")
    axes[1].plot(days, b_plain.mean(axis=0), label="without note")
    axes[1].plot(days, b_noted.mean(axis=0), label="with Thanksgiving note")
    axes[1].axvline(6, color="grey", ls="--", lw=0.8)
    axes[1].set_xlabel("Days from 2015-11-20 (dashed = Thanksgiving)")
    axes[1].set_ylabel("Mean units across 60 FOODS series")
    axes[1].set_title("Event-note layer (fallback, not Chronos-3)"); axes[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS / "fallback_results.png", dpi=150)


if __name__ == "__main__":
    main()
