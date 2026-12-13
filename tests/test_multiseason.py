"""What changes when the store holds more than one season.

Each of these failed, or would have, the first time two seasons were built
together.
"""

from pathlib import Path

import pandas as pd
import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.features.build import _expanding_prior
from mlb_env_bot.parse.verify import _check_park_join
from mlb_env_bot.storage import clear_table, read_table, write_table_part


def test_a_game_with_no_batted_ball_keeps_the_earlier_prior() -> None:
    batted = pd.DataFrame(
        {
            "batter_id": [1, 1, 1],
            "game_pk": [10, 10, 30],
            "first_pitch_utc": ["2021-04-01", "2021-04-01", "2021-04-03"],
            "exit_velocity": [90.0, 100.0, 80.0],
        }
    )
    appearances = pd.DataFrame(
        {
            "batter_id": [1, 1, 1],
            "game_pk": [10, 20, 30],
            "first_pitch_utc": ["2021-04-01", "2021-04-02", "2021-04-03"],
        }
    )
    out = _expanding_prior(
        batted,
        "batter_id",
        "game_pk",
        "first_pitch_utc",
        {"exit_velocity": batted["exit_velocity"]},
        appearances=appearances,
    ).set_index("game_pk")
    assert out.loc[20, "prior_events"] == 2
    assert out.loc[20, "prior_exit_velocity"] == 190.0
    assert out.loc[30, "prior_events"] == 2


def test_padding_adds_no_events() -> None:
    batted = pd.DataFrame(
        {"batter_id": [1], "game_pk": [10], "first_pitch_utc": ["2021-04-01"], "x": [1.0]}
    )
    out = _expanding_prior(
        batted,
        "batter_id",
        "game_pk",
        "first_pitch_utc",
        {"x": batted["x"]},
        appearances=batted[["batter_id", "game_pk", "first_pitch_utc"]],
    )
    assert out["prior_events"].tolist() == [0.0]


def _games(venues: list[int], parks: list[str | None]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_pk": range(len(venues)),
            "venue_id": venues,
            "venue_name": [f"v{v}" for v in venues],
            "park_id": parks,
        }
    )


def test_a_venue_the_table_does_not_hold_is_listed_not_failed() -> None:
    check = _check_park_join(_games([10, 15], [None, "coors_field"]), {15})
    assert check.passed
    assert any("v10" in line for line in check.offenders)


def test_a_venue_the_table_holds_without_a_park_fails() -> None:
    check = _check_park_join(_games([15], [None]), {15})
    assert not check.passed


def test_seasons_with_different_column_types_read_together(tmp_path: Path) -> None:
    settings = Settings(silver_dir=tmp_path / "silver")
    write_table_part(
        pd.DataFrame({"game_pk": [1], "flag": [None]}), "silver", "t", "2021", settings
    )
    write_table_part(
        pd.DataFrame({"game_pk": [2], "flag": [True]}), "silver", "t", "2026", settings
    )
    frame = read_table("silver", "t", settings).sort_values("game_pk")
    assert frame["game_pk"].tolist() == [1, 2]
    assert frame["flag"].iloc[1]
    clear_table("silver", "t", settings)
    assert read_table("silver", "t", settings).empty


def test_raw_is_never_cleared() -> None:
    with pytest.raises(ValueError, match="immutable"):
        clear_table("raw", "anything")


def test_the_daily_run_parses_every_season() -> None:
    import inspect

    from mlb_env_bot.automation import pipeline

    for step in (
        pipeline._step_parse_bronze,
        pipeline._step_parse_statcast,
        pipeline._step_parse_weather,
    ):
        assert "context.season" not in inspect.getsource(step)


def _hourly(start: str, days: int, null_tail_hours: int = 0) -> dict[str, object]:
    times = pd.date_range(start, periods=days * 24, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    temps: list[float | None] = [70.0] * len(times)
    for i in range(1, null_tail_hours + 1):
        temps[-i] = None
    return {"elevation": 10.0, "hourly": {"time": times, "temperature_2m": temps}}


def test_a_season_fetched_mid_way_is_topped_up_not_rewritten(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first fetch of a live season ends on the day it ran.

    Keyed by park and season alone it was never fetched again, so a daily run
    received no weather after its first morning. A top-up must cover only what
    is missing, under its own key, and leave the first file untouched.
    """
    import httpx

    import mlb_env_bot.ingest.open_meteo as om

    requests: list[tuple[str, str]] = []
    first = _hourly("2026-03-01", 3, null_tail_hours=5)

    def handler(request: httpx.Request) -> httpx.Response:
        start, end = request.url.params["start_date"], request.url.params["end_date"]
        requests.append((start, end))
        days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
        return httpx.Response(200, json=_hourly(start, days) if requests[1:] else first)

    def today_is(day: str) -> None:
        monkeypatch.setattr(
            om, "clamp_end_date", lambda end, _today=None: clamp(end, pd.Timestamp(day).date())
        )

    clamp = om.clamp_end_date
    client = httpx.Client(transport=httpx.MockTransport(handler))
    ingest = om.OpenMeteoIngest(tmp_settings, client=client)
    ingest.limiter.requests_per_second = 1000.0
    ingest.budget.requests_per_second = 1e6
    root = tmp_settings.raw / "open_meteo" / "archive" / "2026"
    window = ("2026-03-01", "2026-11-15")

    today_is("2026-03-03")
    ingest.fetch_park_season("p", 1.0, 2.0, 2026, "archive", *window)
    before = {f.name: f.read_bytes() for f in root.glob("*.json.gz")}
    today_is("2026-03-06")
    again = ingest.fetch_park_season("p", 1.0, 2.0, 2026, "archive", *window)
    settled = ingest.fetch_park_season("p", 1.0, 2.0, 2026, "archive", *window)
    ingest.close()

    assert requests == [("2026-03-01", "2026-03-03"), ("2026-03-03", "2026-03-06")]
    assert again.fetched
    assert settled.cached
    for name, body in before.items():
        assert (root / name).read_bytes() == body
    assert len(list(root.glob("*.json.gz"))) == 2


def test_overlapping_weather_pieces_keep_one_reading_per_hour() -> None:
    """The overlap day is kept once, from the more complete reading."""
    from mlb_env_bot.parse.open_meteo import build_weather_bronze

    early = _hourly("2026-03-01", 2, null_tail_hours=3)
    late = _hourly("2026-03-02", 2)
    frame, _ = build_weather_bronze([("p", early, False), ("p", late, False)])
    assert frame["valid_time_utc"].is_unique
    assert len(frame) == 72
    assert frame["temp_f"].notna().all()


def test_a_former_home_park_does_not_give_a_club_two_homes() -> None:
    """Turner Field is Atlanta's in 2016 and not now; it joins as a former park."""
    from mlb_env_bot.reference.stadiums import BuildReport, extend_from_archive
    from mlb_env_bot.schemas import Stadium

    current = Stadium(park_id="truist_park", name="Truist Park", team_id=144, mlb_venue_id=4705)
    old = Stadium(park_id="turner_field", name="Turner Field", team_id=144, mlb_venue_id=16)
    neutral = Stadium(
        park_id="london_stadium",
        name="London Stadium",
        mlb_venue_id=5381,
        venue_role="neutral_site",
    )
    unused = Stadium(park_id="idle_park", name="Idle Park", team_id=999, mlb_venue_id=77)
    report = BuildReport((current, old, neutral, unused), (), (), (), ())
    added = extend_from_archive((current,), report, 2016, {4705: 81, 16: 81, 5381: 2})

    roles = {s.park_id: s.venue_role for s in added}
    assert roles == {"turner_field": "former_home_park", "london_stadium": "neutral_site"}
