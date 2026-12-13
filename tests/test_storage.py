"""Storage behaviour, especially the absent-versus-empty distinction."""

import pandas as pd
import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.storage import read_table, table_status, write_table


def test_absent_table_is_reported_as_absent(tmp_settings: Settings) -> None:
    """A table that was never built is absent, with a null row count.

    Reporting zero rows here would let the dashboard draw an empty chart that
    reads as a real finding.
    """
    st = table_status("gold", "batter_season", tmp_settings)
    assert not st.exists
    assert st.row_count is None


def test_written_table_round_trips(tmp_settings: Settings) -> None:
    """Write then read returns the same rows."""
    frame = pd.DataFrame({"player_id": ["p1", "p2"], "obp": [0.412, 0.301]})
    write_table(frame, "gold", "batter_season", settings=tmp_settings)

    st = table_status("gold", "batter_season", tmp_settings)
    assert st.exists
    assert st.row_count == 2

    back = read_table("gold", "batter_season", tmp_settings)
    assert len(back) == 2
    assert set(back.columns) == {"player_id", "obp"}


def test_read_of_absent_table_returns_empty_frame(tmp_settings: Settings) -> None:
    """Reading an absent table is not an error, but it is distinguishable."""
    frame = read_table("gold", "does_not_exist", tmp_settings)
    assert frame.empty


def test_raw_layer_is_not_writable_through_a_dataframe(tmp_settings: Settings) -> None:
    """CLAUDE.md rule 6: raw holds exact API responses, never parsed output."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="exact API responses"):
        write_table(frame, "raw", "anything", settings=tmp_settings)


def test_unknown_layer_raises(tmp_settings: Settings) -> None:
    """A typo in a layer name fails loudly."""
    from mlb_env_bot.storage import layer_dir

    with pytest.raises(ValueError, match="unknown layer"):
        layer_dir("platinum", tmp_settings)
