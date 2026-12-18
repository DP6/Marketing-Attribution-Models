"""Duration histogram of format 3 (duration_hist_colname): the journeys of a grouped
row by whole hours of duration, so grouped data keeps its journey durations."""

import random

import polars as pl
import pytest

from mam import MAM, InputValidationError, check_data_quality

GROUPED = dict(
    format_type="grouped_journey",
    channels_colname="path",
    journey_with_conv_colname="converted",
    occurrences_colname="count",
    duration_hist_colname="durations",
)
HIST = pl.List(pl.Struct({"hours": pl.Int64, "journeys": pl.Int64}))


def grouped_df(**columns):
    base = {
        "path": ["Google > Direct", "Google > Direct", "Email"],
        "converted": [True, False, False],
        "count": [7, 8, 1],
        "durations": ["0:3 > 26:4", "2:8", "0:1"],
    }
    base.update(columns)
    return pl.DataFrame(base)


def checks(excinfo):
    return {problem.check for problem in excinfo.value.problems}


def test_reads_the_histogram_into_the_unified_df():
    unified = MAM(grouped_df(), **GROUPED).unified_df
    assert unified.schema["duration_hist"] == HIST
    assert unified.get_column("duration_hist").to_list() == [
        [{"hours": 0, "journeys": 3}, {"hours": 26, "journeys": 4}],
        [{"hours": 2, "journeys": 8}],
        [{"hours": 0, "journeys": 1}],
    ]
    # Times per touch stay unknown
    assert unified.get_column("time_till_conv").to_list() == [
        [None, None],
        [None, None],
        [None],
    ]


def test_spaces_around_items_are_trimmed():
    df = grouped_df(durations=[" 0:3  >  26:4 ", "2:8", "0:1"])
    unified = MAM(df, **GROUPED).unified_df
    assert unified.get_column("duration_hist").to_list()[0] == [
        {"hours": 0, "journeys": 3},
        {"hours": 26, "journeys": 4},
    ]


def test_without_the_argument_there_is_no_column():
    args = {k: v for k, v in GROUPED.items() if k != "duration_hist_colname"}
    unified = MAM(grouped_df(), **args).unified_df
    assert "duration_hist" not in unified.columns


@pytest.mark.parametrize(
    "durations, counts, check",
    [
        (["0:3 > 26:x", "2:8", "0:1"], [7, 8, 1], "invalid_duration_hist_item"),
        (["0:3 > 26", "2:8", "0:1"], [7, 8, 1], "invalid_duration_hist_item"),
        (["-1:3 > 26:4", "2:8", "0:1"], [7, 8, 1], "invalid_duration_hist_item"),
        (["0.5:3 > 26:4", "2:8", "0:1"], [7, 8, 1], "invalid_duration_hist_item"),
        (["", "2:8", "0:1"], [7, 8, 1], "invalid_duration_hist_item"),
        (
            ["0:3 > 26:99999999999999999999", "2:8", "0:1"],
            [7, 8, 1],
            "invalid_duration_hist_item",
        ),
        (
            ["99999999999999999999:7", "2:8", "0:1"],
            [7, 8, 1],
            "invalid_duration_hist_item",
        ),
        (
            ["0:7 > 26:0", "2:8", "0:1"],
            [7, 8, 1],
            "non_positive_duration_hist_journeys",
        ),
        (["0:3 > 0:4", "2:8", "0:1"], [7, 8, 1], "repeated_duration_hist_hours"),
        (["0:3 > 26:4", "2:8", "0:1"], [7, 9, 1], "duration_hist_occurrences_mismatch"),
        ([None, "2:8", "0:1"], [7, 8, 1], "null_duration_hist"),
    ],
)
def test_refuses_invalid_histograms(durations, counts, check):
    df = grouped_df(durations=durations, count=counts)
    with pytest.raises(InputValidationError) as excinfo:
        MAM(df, **GROUPED)
    assert check in checks(excinfo)


def test_refuses_a_non_text_column():
    df = grouped_df(durations=[1, 2, 3])
    with pytest.raises(InputValidationError) as excinfo:
        MAM(df, **GROUPED)
    assert checks(excinfo) == {"invalid_duration_hist_type"}


def test_refuses_a_missing_column():
    with pytest.raises(InputValidationError) as excinfo:
        MAM(grouped_df().drop("durations"), **GROUPED)
    assert "missing_columns" in checks(excinfo)


def test_is_only_for_grouped_journeys():
    df = pl.DataFrame(
        {
            "id": ["a"],
            "path": ["A > B"],
            "converted": [True],
            "times": ["5 > 0"],
            "durations": ["5:1"],
        }
    )
    with pytest.raises(InputValidationError) as excinfo:
        MAM(
            df,
            format_type="journey",
            channels_colname="path",
            journey_with_conv_colname="converted",
            user_id_colname="id",
            time_till_conv_colname="times",
            duration_hist_colname="durations",
        )
    assert checks(excinfo) == {"duration_hist_outside_grouped_journey"}


def test_warns_on_durations_longer_than_a_year():
    df = grouped_df(durations=["0:3 > 9000:4", "2:8", "0:1"])
    with pytest.warns(UserWarning, match="longer than a year"):
        MAM(df, **GROUPED)


def test_check_data_quality_reports_the_same_problems():
    df = grouped_df(durations=["0:3 > 0:4", "2:8", "0:1"])
    report = check_data_quality(df, **GROUPED)
    assert not report.ok
    assert "repeated_duration_hist_hours" in {p.check for p in report.errors}
    assert "hours:journeys" in report.expected_types["durations"]


def test_models_ignore_the_histogram():
    args = {k: v for k, v in GROUPED.items() if k != "duration_hist_colname"}
    with_hist = MAM(grouped_df(), **GROUPED)
    without = MAM(grouped_df(), **args)
    for run in ("run_last_click", "run_linear", "run_markov", "run_shapley"):
        a = getattr(with_hist, run)().to_polars().sort("channels")
        b = getattr(without, run)().to_polars().sort("channels")
        assert a.equals(b), run


def test_save_and_load_keep_the_histogram(tmp_path):
    mam = MAM(grouped_df(), **GROUPED)
    manifest = mam.save(str(tmp_path / "a.mam"), models=["last_click"])
    assert manifest["input"]["duration_hist_column"] == "durations"

    loaded = MAM.load(str(tmp_path / "a.mam"))
    assert loaded.duration_hist_colname == "durations"
    assert loaded.unified_df.get_column("duration_hist").to_list() == (
        mam.unified_df.get_column("duration_hist").to_list()
    )


def test_files_without_the_histogram_load_as_before(tmp_path):
    args = {k: v for k, v in GROUPED.items() if k != "duration_hist_colname"}
    MAM(grouped_df(), **args).save(str(tmp_path / "a.mam"), models=["last_click"])
    loaded = MAM.load(str(tmp_path / "a.mam"))
    assert loaded.duration_hist_colname is None
    assert "duration_hist" not in loaded.unified_df.columns


def journeys_and_their_grouping(seed=7, n=400):
    """The same journeys as format 2 (whole-hour times) and as format 3 with a
    duration histogram built by the query the README shows."""
    rng = random.Random(seed)
    channels = ["Google", "Meta", "Email", "Direct"]
    rows = []
    for i in range(n):
        size = rng.randint(1, 3)
        path = " > ".join(rng.choice(channels) for _ in range(size))
        duration = rng.choice([0, 1, 5, 26, 48, 170])
        times = [duration] + sorted(
            (rng.randint(0, duration) for _ in range(size - 1)), reverse=True
        )
        times[-1] = 0 if size > 1 else times[-1]
        rows.append(
            {
                "id": f"j{i}",
                "path": path,
                "converted": rng.random() < 0.3,
                "times": " > ".join(str(t) for t in times),
                "duration": max(times),
            }
        )
    journeys = pl.DataFrame(rows)
    grouped = (
        journeys.group_by("path", "converted", "duration")
        .agg(pl.len().alias("journeys"))
        .sort("duration")
        .group_by("path", "converted", maintain_order=True)
        .agg(
            pl.col("journeys").sum().alias("count"),
            pl.concat_str(
                [
                    pl.col("duration").cast(pl.String),
                    pl.col("journeys").cast(pl.String),
                ],
                separator=":",
            )
            .str.join(" > ")
            .alias("durations"),
        )
    )
    return journeys.drop("duration"), grouped


def test_report_durations_match_the_journeys(tmp_path):
    journeys, grouped = journeys_and_their_grouping()
    one_by_one = MAM(
        journeys,
        format_type="journey",
        channels_colname="path",
        journey_with_conv_colname="converted",
        user_id_colname="id",
        time_till_conv_colname="times",
    )
    aggregated = MAM(grouped, **GROUPED)
    assert aggregated.unified_df.height < one_by_one.unified_df.height

    def durations(mam, name):
        report = mam.generate_report(
            models=["last_click"],
            output_html_path=str(tmp_path / f"{name}.html"),
            output_json_path=str(tmp_path / f"{name}.json"),
        )
        return report["journey_statistics"]["duration_statistics"]

    assert durations(aggregated, "grouped") == durations(one_by_one, "journeys")


def test_report_without_the_histogram_has_no_durations(tmp_path):
    args = {k: v for k, v in GROUPED.items() if k != "duration_hist_colname"}
    report = MAM(grouped_df(), **args).generate_report(
        models=["last_click"],
        output_html_path=str(tmp_path / "r.html"),
        output_json_path=str(tmp_path / "r.json"),
    )
    assert report["journey_statistics"]["duration_statistics"]["available"] is False
