import numpy as np


def wape(actual, forecast) -> float:
    actual = np.asarray(actual, float); forecast = np.asarray(forecast, float)
    return float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def mae(actual, forecast) -> float:
    return float(np.mean(np.abs(np.asarray(actual, float) - np.asarray(forecast, float))))


def seasonal_naive(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Repeat the last `season` values (tiled) as the forecast."""
    history = np.asarray(history, float)
    last = history[-season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, reps)[:horizon]
