"""Restricted-vocabulary event-note layer (fallback when Chronos-3 weights
cannot be downloaded). Parses statements in the style Chronos-3's translator
produces, e.g.:

  "a temporary positive level shift, occurring 4 steps into the forecast
   window, returning to the previous baseline 11 steps into the forecast
   window, coming back steadily over 3 steps, with a height about 0.20 of
   the context range."

and turns them into an additive adjustment profile around a base forecast.
This mimics the *interface* of Chronos-3 text steering; it is NOT the
Chronos-3 model and results must not be presented as Chronos-3 results.
"""
import re

import numpy as np

_PATTERN = re.compile(
    r"temporary (?P<sign>positive|negative) level shift, occurring "
    r"(?P<start>-?\d+) steps into the forecast window, returning to the "
    r"previous baseline (?P<end>-?\d+) steps into the forecast window, "
    r"coming back steadily over (?P<ramp>\d+) steps, with a height about "
    r"(?P<height>[\d.]+) of the context range"
)


def parse_statement(sentence: str) -> dict:
    m = _PATTERN.search(sentence)
    if not m:
        raise ValueError(f"Unrecognized restricted-vocabulary statement: {sentence!r}")
    d = m.groupdict()
    return {"sign": 1 if d["sign"] == "positive" else -1,
            "start": int(d["start"]), "end": int(d["end"]),
            "ramp": int(d["ramp"]), "height": float(d["height"])}


def adjustment_profile(sentence: str, horizon: int, context_range: float) -> np.ndarray:
    """Additive per-step adjustment implied by a statement."""
    s = parse_statement(sentence)
    profile = np.zeros(horizon)
    for step in range(horizon):
        if s["start"] <= step < s["end"]:
            profile[step] = 1.0
        elif s["end"] <= step < s["end"] + s["ramp"]:
            profile[step] = 1.0 - (step - s["end"] + 1) / (s["ramp"] + 1)
    return s["sign"] * s["height"] * context_range * profile


def apply_note(base_forecast: np.ndarray, sentence: str, context_range: float) -> np.ndarray:
    return np.maximum(base_forecast + adjustment_profile(
        sentence, len(base_forecast), context_range), 0.0)
