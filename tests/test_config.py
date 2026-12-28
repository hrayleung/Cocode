"""Settings come from the environment, then from .env files, and mistakes are explained."""

import pytest

from cocode_mcp.config import CocodeError, Settings


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    """No setting of whoever runs the tests may have an influence."""
    for name in ("EMBEDDING_PROVIDER", "MAX_OUTPUT_CHARS", "TEST_WEIGHT", "ENABLE_RERANKER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("COCODE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("cocode_mcp.config.__file__", str(tmp_path / "a" / "b" / "config.py"))


def test_the_environment_wins_over_the_file(monkeypatch, tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / ".env").write_text("EMBEDDING_PROVIDER=mistral\nMAX_OUTPUT_CHARS=9000\n")
    monkeypatch.setenv("EMBEDDING_PROVIDER", " Cohere ")
    settings = Settings.from_env()
    assert (settings.embedding_provider, settings.output_chars) == ("cohere", 9_000)


def test_other_projects_are_not_asked(tmp_path, monkeypatch):
    """Installed in a project's virtual environment, cocode must not read that project's .env."""
    package = tmp_path / "shop" / ".venv" / "lib" / "python3.13" / "site-packages" / "cocode_mcp"
    (tmp_path / "shop").joinpath(".env").parent.mkdir()
    (tmp_path / "shop" / ".env").write_text("EMBEDDING_PROVIDER=openai\n")
    monkeypatch.setattr("cocode_mcp.config.__file__", str(package / "config.py"))
    assert Settings.from_env().embedding_provider == "google"


@pytest.mark.parametrize("value", ["20k", "-1", "nan", "inf"])
def test_numbers_that_make_no_sense(monkeypatch, value):
    monkeypatch.setenv("MAX_OUTPUT_CHARS", value)
    with pytest.raises(CocodeError, match="MAX_OUTPUT_CHARS must be"):
        Settings.from_env()
