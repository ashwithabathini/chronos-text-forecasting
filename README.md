# Chronos-3 Text-Steered Forecasting — Tiny Rebuild / Evaluation

**Inspiration:** Amazon Science, *"Introducing Chronos-3: Steering forecasts with natural language"* (2026-12-04), by the Chronos team (Abdul Fatir Ansari, Andreas Auer, Anirudh Dagar, Bernie Wang, Boran Han, Haoyang Fang, Kaicheng Zhang, Michael Bohlke-Schneider, Moritz Haas, Oleksandr Shchur, Onkar Dabeer, Pedro Eduardo Mercado Lopez, Stefano Damato, Syama Rangapuram, Vihang Patil, Volkan Cevher, Xiyuan Zhang). https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language

## What Amazon published

Chronos-3 is a time-series foundation model (5 sizes, Tiny 25M → Large 1.5B, Apache-2.0 open weights) that can be **steered with natural language**: an LLM translates a human note ("next Monday is Easter Monday, demand fell X% the last two years") into statements in a restricted vocabulary, a frozen text encoder (Qwen3-Embedding-0.6B) turns them into prefix tokens, and the model forecasts with that context. On Amazon's fev-text benchmark, text context cuts forecast error ~30% on average; examples show 53% (Easter grid load), 79% (store soft-opening) and 92% (traffic failover) error reductions.

## What this tiny version does

An evaluation harness on **real M5 data** (Walmart item × store sales; extracts in `data/`):

- **Part A — weekly zero-shot:** 300 sampled item × store series, 143-week context, 13-week horizon, vs seasonal-naive.
- **Part B — daily text steering:** 60 FOODS series, 365-day context, forecasting 2015-11-20 → 2015-12-03 (contains Thanksgiving), without text vs with a hand-written restricted-vocabulary statement describing the Thanksgiving spike. Spike height is estimated from each series' Thanksgiving-2014 lift — no future data. Hand translation replaces the Bedrock LLM translator, mirroring Amazon's own notebook where a translation is edited by hand.

`run_evaluation.py` runs this against the real **amazon/chronos-3-tiny** model.

## Verified results — real Chronos-3 Tiny (`results/summary.json`)

Run 2026-12-12 on CPU with `amazon/chronos-3-tiny` (chronos-forecasting 3.0.0, torch 2.15.0+cpu), median (0.5 quantile) forecasts.

| Part | Method | WAPE | MAE |
|---|---|---|---|
| A weekly (300 series, 13w horizon) | **Chronos-3 Tiny zero-shot** | **0.344** | 19.1 |
| A weekly | Seasonal naive (52-week lag) | 0.531 | 29.4 |
| B daily Thanksgiving (60 series, 14d) | **Chronos-3 Tiny, no text** | **0.337** | 13.2 |
| B daily | Chronos-3 Tiny + level-shift statement | 0.379 | 14.8 |
| B daily | Chronos-3 Tiny + spike statement (sensitivity variant) | 0.344 | 13.5 |

**Part A:** zero-shot Chronos-3 Tiny cuts WAPE 35% vs seasonal-naive (0.344 vs 0.531) at a 13-week horizon with no training on M5 — the foundation-model claim holds on retail data. For reference, the gradient-boosting platform in the companion Retail Demand Forecasting project reached 38.3% WAPE on a different setup (1,800 series, 52-week rolling 1-week-ahead backtest) — not directly comparable to Part A's 13-week horizon.

**Part B (honest negative result):** text steering did **not** help here. The no-text forecast (0.337) already beats both statement variants. Likely reasons: (1) the 365-day context already contains Thanksgiving 2014, so the model has seen this event's shape — text adds least when the event is in-context, unlike Amazon's fev-text scenarios (store openings, failovers) where the context is genuinely new information; (2) hand-estimated spike heights from a single prior Thanksgiving are noisy, and the level-shift phrasing overshoots the ramp-down days — the spike-type statement (0.344) hurts much less than level-shift (0.379), so statement wording/type matters; (3) the production path's LLM translator may phrase heights better than this hand translation. This is a finding about *when* text helps, not evidence the mechanism fails.

### Fallback comparison (NOT Chronos-3)

`run_fallback.py` evaluates the same windows with a classical event-note layer around base forecasters. These numbers are **not Chronos-3 results** and are kept only as a classical reference:

| Part | Method | WAPE |
|---|---|---|
| A weekly | Seasonal profile (scaled) | 0.590 |
| B daily | Weekday-mean base, no note | 0.376 |
| B daily | Base + hand-written event note | 0.400 |

The fallback shows the same qualitative pattern (hand notes hurt, +2.4pp) at a worse absolute level — Chronos-3's no-text forecast (0.337) beats the classical base with or without notes.

## Limitations

- Tiny (25M) only — larger Chronos-3 sizes may calibrate text better; CPU run, median forecasts only.
- One event window (Thanksgiving 2015) and one weekly origin; no rolling-origin evaluation. The event is in-context (Thanksgiving 2014 in the 365-day window), which likely understates text value vs genuinely novel events.
- Hand-written statements approximate the translator output; the production path uses an LLM translator (Bedrock), which needs AWS credentials. Spike heights estimated from one prior Thanksgiving.

## Run it

```bash
pip install -r requirements.txt
python run_fallback.py     # fallback numbers above, no downloads
python -m pytest -q        # 4 tests

pip install "chronos-forecasting>=3.0"
python run_evaluation.py   # real Chronos-3 Tiny (downloads weights)
```
