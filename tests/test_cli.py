"""CLI smoke tests. Every command must at least run."""

from typer.testing import CliRunner

from mlb_env_bot.cli import app

runner = CliRunner()


def test_status_runs() -> None:
    """`envbot status` reports the layout and catalog size."""
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "Catalog" in result.output
    assert "Feature store" in result.output


def test_catalog_list_runs() -> None:
    """`envbot catalog list` lists statistics and conditions."""
    result = runner.invoke(app, ["catalog", "list"])
    assert result.exit_code == 0, result.output
    assert "obp" in result.output
    assert "wind_out_mph" in result.output


def test_catalog_show_statistic() -> None:
    """`envbot catalog show obp` explains one statistic."""
    result = runner.invoke(app, ["catalog", "show", "obp"])
    assert result.exit_code == 0, result.output
    assert "On Base Percentage" in result.output


def test_catalog_show_condition() -> None:
    """The same command resolves condition keys."""
    result = runner.invoke(app, ["catalog", "show", "wind_out_mph"])
    assert result.exit_code == 0, result.output
    assert "prior" in result.output.lower()


def test_catalog_show_unknown_key_fails() -> None:
    """An unknown key exits non-zero rather than printing nothing."""
    result = runner.invoke(app, ["catalog", "show", "not_a_real_key"])
    assert result.exit_code == 1


def test_catalog_splits_reports_the_budget() -> None:
    """The split policies and the multiple-comparison budget are printed."""
    result = runner.invoke(app, ["catalog", "splits"])
    assert result.exit_code == 0, result.output
    assert "multiple-comparison budget" in result.output


def test_leakage_command_runs() -> None:
    """`envbot leakage` runs with an empty registry."""
    result = runner.invoke(app, ["leakage"])
    assert result.exit_code == 0, result.output


def test_data_tables_runs() -> None:
    """`envbot data tables` lists expected tables."""
    result = runner.invoke(app, ["data", "tables"])
    assert result.exit_code == 0, result.output
    assert "batter_condition_split" in result.output


def test_export_doc_writes_a_file(tmp_path) -> None:
    """`envbot catalog export-doc` writes markdown covering the catalog."""
    out = tmp_path / "STATISTICS.md"
    result = runner.invoke(app, ["catalog", "export-doc", "--out", str(out)])
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert "Tracked statistics" in text
    assert "`obp`" in text
    assert "`wind_out_mph`" in text
