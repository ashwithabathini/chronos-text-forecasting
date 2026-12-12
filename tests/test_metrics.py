import numpy as np

from chronos_eval import mae, seasonal_naive, wape


def test_wape_perfect_and_known():
    assert wape([10, 10], [10, 10]) == 0
    assert abs(wape([10, 10], [8, 12]) - 0.2) < 1e-12


def test_mae():
    assert mae([1, 2, 3], [1, 4, 3]) == 2 / 3


def test_seasonal_naive_tiles_last_season():
    hist = np.arange(20.0)
    assert seasonal_naive(hist, 10, 7).tolist() == [13, 14, 15, 16, 17, 18, 19, 13, 14, 15]


def test_event_layer_parses_and_adjusts():
    from chronos_eval.event_layer import adjustment_profile, parse_statement
    s = ("a temporary positive level shift, occurring 4 steps into the forecast "
         "window, returning to the previous baseline 11 steps into the forecast "
         "window, coming back steadily over 3 steps, with a height about 0.20 "
         "of the context range.")
    parsed = parse_statement(s)
    assert parsed == {"sign": 1, "start": 4, "end": 11, "ramp": 3, "height": 0.20}
    prof = adjustment_profile(s, horizon=14, context_range=100)
    assert prof[3] == 0 and prof[4] == 20 and prof[10] == 20
    assert 0 < prof[11] < 20 and prof[13] == 5.0
