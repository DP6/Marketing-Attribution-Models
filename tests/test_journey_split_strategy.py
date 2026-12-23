"""Tests for journey_split_strategy options and post-conversion handling."""

import datetime

import polars as pl
import pytest
from mam.preprocessing import MAMPipeline


@pytest.fixture
def multi_conversion_session_df():
    """Two-user dataset with multiple conversions and post-conversion touches."""
    return pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1", "u1", "u2", "u2"],
            "datetime": [
                "2026-01-01 10:00:00",
                "2026-01-02 12:00:00",
                "2026-01-05 15:00:00",
                "2026-01-10 18:00:00",
                "2026-01-12 09:00:00",
                "2026-01-03 10:00:00",
                "2026-01-04 10:00:00",
            ],
            "channel": [
                "Search",
                "Direct",
                "Social",
                "Email",
                "Direct",
                "Display",
                "Search",
            ],
            "has_conversion": [False, True, False, True, False, False, False],
            "revenue": [0.0, 100.0, 0.0, 200.0, 0.0, 0.0, 0.0],
        }
    ).with_columns(pl.col("datetime").str.to_datetime())


def test_cumulative_journey_split_strategy(multi_conversion_session_df):
    """Test the cumulative / overlapping journey strategy."""
    unified = MAMPipeline.preprocess(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="cumulative",
    )

    # Expected journeys: u1_C0, u1_C1, u1_NC (post-conv), u2_NC (no conv)
    assert set(unified["journey_id"]) == {"u1_C0", "u1_C1", "u1_NC", "u2_NC"}

    # Total revenue must be conserved exactly: 100 + 200 = 300
    assert unified["conversion_value"].sum() == 300.0

    # Journey u1_C0: touches up to Jan 2 12:00
    c0 = unified.filter(pl.col("journey_id") == "u1_C0")
    assert c0["channels"][0].to_list() == ["Search", "Direct"]
    assert c0["has_conversion"][0] is True
    assert c0["conversion_value"][0] == 100.0
    # Search is 26h before Direct; Direct is conversion touch (0.0h)
    assert c0["time_till_conv"][0].to_list() == [26.0, 0.0]

    # Journey u1_C1: cumulative touches up to Jan 10 18:00
    c1 = unified.filter(pl.col("journey_id") == "u1_C1")
    assert c1["channels"][0].to_list() == ["Search", "Direct", "Social", "Email"]
    assert c1["has_conversion"][0] is True
    assert c1["conversion_value"][0] == 200.0
    # Email is conversion touch (0.0h)
    assert c1["time_till_conv"][0][-1] == 0.0
    assert c1["time_till_conv"][0].to_list() == [224.0, 198.0, 123.0, 0.0]

    # Non-converting journey for u2
    u2_nc = unified.filter(pl.col("journey_id") == "u2_NC")
    assert u2_nc["channels"][0].to_list() == ["Display", "Search"]
    assert u2_nc["has_conversion"][0] is False
    assert u2_nc["conversion_value"][0] == 0.0

    # Non-converting residual journey for u1 (Jan 12 09:00 touch)
    u1_nc = unified.filter(pl.col("journey_id") == "u1_NC")
    assert u1_nc["channels"][0].to_list() == ["Direct"]
    assert u1_nc["has_conversion"][0] is False
    assert u1_nc["conversion_value"][0] == 0.0


def test_cumulative_with_lookback_window(multi_conversion_session_df):
    """Test cumulative strategy with lookback_window_hours."""
    # Lookback of 7 days (168 hours) before conversion
    # For Conv 1 (Jan 2 12:00): Search (Jan 1 10:00) is 26h ago -> included
    # For Conv 2 (Jan 10 18:00):
    #   - Social (Jan 5 15:00) is 123h ago -> included
    #   - Direct (Jan 2 12:00) is 198h ago -> EXCLUDED (> 168h)
    #   - Search (Jan 1 10:00) is 224h ago -> EXCLUDED (> 168h)
    unified = MAMPipeline.preprocess(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="cumulative",
        lookback_window_hours=168.0,
    )

    c1 = unified.filter(pl.col("journey_id") == "u1_C1")
    # Only Social and Email are within 7 days of Conv 2
    assert c1["channels"][0].to_list() == ["Social", "Email"]
    assert c1["time_till_conv"][0].to_list() == [123.0, 0.0]
    assert c1["conversion_value"][0] == 200.0


def test_none_strategy_truncates_post_conversion_noise(multi_conversion_session_df):
    """Test strategy='none' truncates touches after the last conversion."""
    unified = MAMPipeline.preprocess(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="none",
        truncate_post_conversion=True,
    )

    assert set(unified["journey_id"]) == {"u1", "u2"}

    # u1 had a touch on Jan 12 which is AFTER the last conversion (Jan 10)
    # Jan 12 touch must be truncated so the last touch in the journey is Email (Jan 10)
    u1 = unified.filter(pl.col("journey_id") == "u1")
    assert u1["channels"][0].to_list() == ["Search", "Direct", "Social", "Email"]
    assert u1["time_till_conv"][0][-1] == 0.0  # Email is 0.0h
    assert u1["time_till_conv"][0].to_list() == [224.0, 198.0, 123.0, 0.0]

    # Non-converting user u2 is not truncated
    u2 = unified.filter(pl.col("journey_id") == "u2")
    assert u2["channels"][0].to_list() == ["Display", "Search"]
    assert u2["has_conversion"][0] is False


def test_disjoint_journey_split_strategy(multi_conversion_session_df):
    """Test strategy='disjoint' creates separate _J0 and _J1 journeys."""
    unified = MAMPipeline.preprocess(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="disjoint",
    )

    # u1 is split into _J0, _J1, and _J2 (post-conversion touch Jan 12)
    # u2 is _J0
    assert set(unified["journey_id"]) == {"u1_J0", "u1_J1", "u1_J2", "u2_J0"}

    j0 = unified.filter(pl.col("journey_id") == "u1_J0")
    assert j0["channels"][0].to_list() == ["Search", "Direct"]
    assert j0["conversion_value"][0] == 100.0

    j1 = unified.filter(pl.col("journey_id") == "u1_J1")
    assert j1["channels"][0].to_list() == ["Social", "Email"]
    assert j1["conversion_value"][0] == 200.0

    j2 = unified.filter(pl.col("journey_id") == "u1_J2")
    assert j2["channels"][0].to_list() == ["Direct"]
    assert j2["has_conversion"][0] is False
    assert j2["conversion_value"][0] == 0.0


def test_mam_class_cumulative_all_models(multi_conversion_session_df):
    """Test that all attribution models run seamlessly via MAM class with cumulative strategy."""
    from mam.core import MAM

    mam = MAM(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="cumulative",
    )

    # 1. Last Click: Direct gets 100, Email gets 200
    lc = mam.run_last_click().to_polars()
    lc_map = dict(zip(lc["channels"].to_list(), lc["attribution"].to_list()))
    assert lc_map.get("Direct") == 100.0
    assert lc_map.get("Email") == 200.0
    assert lc_map.get("Search", 0.0) == 0.0

    # 2. First Click: Search gets 300 (first touch of both cumulative journeys)
    fc = mam.run_first_click().to_polars()
    fc_map = dict(zip(fc["channels"].to_list(), fc["attribution"].to_list()))
    assert fc_map.get("Search") == 300.0

    # 3. Linear: Total revenue 300.0 conserved
    lin = mam.run_linear().to_polars()
    assert abs(lin["attribution"].sum() - 300.0) < 1e-4

    # 4. Position Based: Total revenue 300.0 conserved
    pb = mam.run_position_based().to_polars()
    assert abs(pb["attribution"].sum() - 300.0) < 1e-4

    # 5. Time Decay: Total revenue 300.0 conserved
    td = mam.run_time_decay(half_life_hours=168.0).to_polars()
    assert abs(td["attribution"].sum() - 300.0) < 1e-4

    # 6. Markov: Runs without error
    markov = mam.run_markov().to_polars()
    assert abs(markov["attribution"].sum() - 300.0) < 1e-4

    # 7. Shapley: Runs without error
    shapley = mam.run_shapley().to_polars()
    assert abs(shapley["attribution"].sum() - 300.0) < 1e-4


def test_jatoolbox_cumulative_integration(multi_conversion_session_df):
    """Test JAToolbox initialization with journey_split_strategy='cumulative'."""
    from mam.analysis import JAToolbox

    toolbox = JAToolbox(
        df=multi_conversion_session_df,
        format_type="session",
        channels_col="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        journey_split_strategy="cumulative",
    )

    assert toolbox.df is not None
    assert set(toolbox.df["journey_id"]) == {"u1_C0", "u1_C1", "u1_NC", "u2_NC"}


def test_check_data_quality_cumulative(multi_conversion_session_df):
    """Test check_data_quality with journey_split_strategy='cumulative'."""
    from mam.quality import check_data_quality

    report = check_data_quality(
        df=multi_conversion_session_df,
        format_type="session",
        channels_colname="channel",
        journey_with_conv_colname="has_conversion",
        datetime_colname="datetime",
        user_id_colname="user_id",
        conversion_value_colname="revenue",
        journey_split_strategy="cumulative",
    )

    assert report.errors == []
    assert report.summary["revenue"] == 300.0


@pytest.mark.parametrize("strategy", ["none", "disjoint", "cumulative"])
@pytest.mark.parametrize(
    "row, where",
    [(0, "before the first conversion"), (4, "after the last conversion")],
)
def test_revenue_on_a_non_converting_row_is_an_error(
    multi_conversion_session_df, strategy, row, where
):
    """Revenue belongs on the converting row: anywhere else MAM stops."""
    from mam import InputValidationError

    bad = multi_conversion_session_df.with_columns(
        pl.when(pl.int_range(pl.len()) == row)
        .then(30.0)
        .otherwise(pl.col("revenue"))
        .alias("revenue")
    )

    with pytest.raises(
        InputValidationError,
        match="Revenue 'revenue' is above 0 on rows where conversion 'has_conversion' is false",
    ):
        MAMPipeline.preprocess(
            df=bad,
            format_type="session",
            channels_colname="channel",
            journey_with_conv_colname="has_conversion",
            datetime_colname="datetime",
            user_id_colname="user_id",
            conversion_value_colname="revenue",
            journey_split_strategy=strategy,
        )


SESSION_ARGS = dict(
    format_type="session",
    channels_colname="channel",
    journey_with_conv_colname="has_conversion",
    datetime_colname="datetime",
    user_id_colname="user_id",
    conversion_value_colname="revenue",
)


def _entry_points():
    """MAM, the pipeline and check_data_quality all take the same arguments."""
    from mam import MAM, check_data_quality

    return [
        lambda df, **kw: MAM(df, **SESSION_ARGS, **kw),
        lambda df, **kw: MAMPipeline.preprocess(df=df, **SESSION_ARGS, **kw),
        lambda df, **kw: check_data_quality(df, **SESSION_ARGS, **kw),
    ]


@pytest.mark.parametrize("entry", range(3), ids=["MAM", "pipeline", "quality"])
@pytest.mark.parametrize(
    "strategy", ["Disjoint", "CUMULATIVE", " none", "cumulative ", "foo", ""]
)
def test_strategy_must_be_one_of_the_exact_names(
    multi_conversion_session_df, entry, strategy
):
    """Only the exact lower-case names run, and the error lists them."""
    with pytest.raises(ValueError, match=r"'none', 'disjoint', 'cumulative'") as raised:
        _entry_points()[entry](
            multi_conversion_session_df, journey_split_strategy=strategy
        )
    assert repr(strategy) in str(raised.value)


@pytest.mark.parametrize("entry", range(3), ids=["MAM", "pipeline", "quality"])
@pytest.mark.parametrize(
    "hours", [0, 0.0, -5, -0.5, float("nan"), float("inf"), "720", True]
)
def test_lookback_window_must_be_a_number_above_zero(
    multi_conversion_session_df, entry, hours
):
    with pytest.raises(
        ValueError, match="lookback_window_hours must be a number above 0"
    ):
        _entry_points()[entry](
            multi_conversion_session_df,
            journey_split_strategy="cumulative",
            lookback_window_hours=hours,
        )


@pytest.mark.parametrize("entry", range(3), ids=["MAM", "pipeline", "quality"])
@pytest.mark.parametrize("hours", [1, 0.5, 720.0])
def test_positive_lookback_window_runs(multi_conversion_session_df, entry, hours):
    _entry_points()[entry](
        multi_conversion_session_df,
        journey_split_strategy="cumulative",
        lookback_window_hours=hours,
    )


def _outlier_session_df():
    """Session data where a few journeys are outliers on n_steps."""
    # 30 journeys of 2 to 5 touches, plus 'big' (40 touches before its first
    # conversion, then 1 more and a second conversion) and 'late' (40 touches after
    # its conversion)
    rows = []
    start = datetime.datetime(2026, 1, 1)

    def touch(user, hours, channel, conv=False, revenue=0.0):
        when = start + datetime.timedelta(hours=hours)
        rows.append((user, when, channel, conv, revenue))

    for i in range(30):
        for k in range(i % 4 + 1):
            touch(f"u{i}", -1000 + 10 * i + k, "Search")
        touch(f"u{i}", -1000 + 10 * i + 5, "Email", True, 10.0)
    for h in range(40):
        touch("big", 100 + h, f"ch{h % 5}")
    touch("big", 140, "Email", True, 10.0)
    touch("big", 141, "Direct")
    touch("big", 142, "Email", True, 10.0)
    touch("late", 200, "Search")
    touch("late", 201, "Email", True, 10.0)
    for h in range(40):
        touch("late", 202 + h, f"ch{h % 5}")
    return pl.DataFrame(
        rows,
        schema=["user_id", "datetime", "channel", "has_conversion", "revenue"],
        orient="row",
    )


def _unified_steps(df, **kw):
    unified = MAMPipeline.preprocess(df=df, **SESSION_ARGS, **kw)
    return dict(
        zip(unified["journey_id"].to_list(), unified["channels"].list.len().to_list())
    )


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({}, {"big"}),
        ({"truncate_post_conversion": False}, {"big", "late"}),
        ({"journey_split_strategy": "disjoint"}, {"big_J0", "late_J1"}),
        ({"journey_split_strategy": "cumulative"}, {"big_C0", "big_C1", "late_NC"}),
    ],
)
def test_quality_outliers_are_the_journeys_mam_builds(kw, expected):
    """check_data_quality builds its journeys with the same strategy as MAM."""
    from mam import check_data_quality

    df = _outlier_session_df()
    report = check_data_quality(df, **SESSION_ARGS, **kw)
    steps = _unified_steps(df, **kw)

    flagged = report.outlier_journeys.filter(
        pl.col("outlier_on").str.contains("n_steps")
    )
    assert set(flagged["journey_id"]) == expected
    assert set(flagged["journey_id"]) <= set(steps)
    assert report.summary["journeys"] == len(steps)


@pytest.mark.parametrize(
    "kw, big_rows_left, late_rows_left",
    [
        # 'big' has 43 rows and 'late' 42 (2 up to its conversion, then 40)
        ({}, 0, 42),
        ({"truncate_post_conversion": False}, 0, 0),
        ({"journey_split_strategy": "disjoint"}, 2, 2),
        ({"journey_split_strategy": "cumulative"}, 0, 2),
    ],
)
def test_remove_outliers_drops_the_rows_of_the_flagged_journeys(
    kw, big_rows_left, late_rows_left
):
    """Every input row of a flagged journey goes, and only those rows."""
    from mam import check_data_quality

    df = _outlier_session_df()
    report = check_data_quality(df, **SESSION_ARGS, **kw)

    left = report.remove_outliers(df).group_by("user_id").len()
    counts = dict(zip(left["user_id"].to_list(), left["len"].to_list()))
    assert counts.get("big", 0) == big_rows_left
    assert counts.get("late", 0) == late_rows_left
    assert sum(n for u, n in counts.items() if u.startswith("u")) == 103
