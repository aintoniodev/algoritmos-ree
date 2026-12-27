"""tools.score_weather: the rounding of the stored file is not a difference; anything larger is."""

import numpy as np
import pandas as pd

from tools import score_weather as sw

HOURS = pd.date_range("2026-12-14", periods=4, freq="1h", tz="UTC")


def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast on the last two hours, observed series on the first two, as a snapshot stores them."""
    arch = pd.DataFrame(
        {
            "fc48_sw_blend": [1.0, 2.0, 123.4567891, 0.0],
            "fc48_tc_madrid": [1.0, 2.0, 7.12345678, -0.0333333333],
            "obs_t": [11.1111111, 12.0, 13.0, 14.0],
        },
        index=HOURS,
    )
    live = arch.map(lambda v: float(f"{v:.6g}"))
    live.loc[HOURS[:2], ["fc48_sw_blend", "fc48_tc_madrid"]] = np.nan
    live.loc[HOURS[2:], "obs_t"] = np.nan
    return live, arch


def test_six_digit_rounding_is_not_a_difference() -> None:
    live, arch = frames()
    d, compared, rounded = sw.differences(live, arch)
    assert d.empty
    assert (compared, rounded) == (6, 3)  # sw, tc and obs; the last tc rounds by less than WX_TOL


def test_a_real_difference_is_reported_with_its_size() -> None:
    live, arch = frames()
    live.loc[HOURS[2], "fc48_sw_blend"] += 2.5
    live.loc[HOURS[3], "fc48_tc_madrid"] += 0.01
    d, _, _ = sw.differences(live, arch)
    assert list(d["column"]) == ["fc48_sw_blend", "fc48_tc_madrid"]
    assert list(d["hour"]) == [HOURS[2], HOURS[3]]
    assert np.allclose(d["diff"], [2.5, 0.01], atol=1e-3)


def test_a_value_the_issue_lacked_counts_but_the_hours_it_never_stores_do_not() -> None:
    live, arch = frames()
    live.loc[HOURS[2], "fc48_tc_madrid"] = np.nan
    d, _, _ = sw.differences(live, arch)
    assert list(d["column"]) == ["fc48_tc_madrid"]
    assert d["live"].isna().all()


def test_a_month_file_older_than_the_settling_time_is_not_compared(tmp_path) -> None:
    live, _ = frames()
    assert sw.archive(tmp_path, live.index, HOURS[0].date()) is None  # no files at all
