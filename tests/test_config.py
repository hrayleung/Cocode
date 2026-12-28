"""Settings come from the environment, then from .env files, and mistakes are explained."""

import os

import pytest

from cocode_mcp.config import CocodeError, Settings, api_key, overruled_key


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


@pytest.fixture
def no_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("exported", ["old-key", ""])
def test_a_key_that_is_not_the_one_in_the_file(no_keys, monkeypatch, tmp_path, exported):
    """Somebody edits .env, but a shell profile still exports the key from last year."""
    file = tmp_path / "home" / ".env"
    file.parent.mkdir()
    file.write_text("OPENAI_API_KEY=new-key\n")
    monkeypatch.setenv("OPENAI_API_KEY", exported)
    Settings.from_env()
    assert api_key("OPENAI_API_KEY") == exported
    assert overruled_key("OPENAI_API_KEY") == (
        " OPENAI_API_KEY from the environment, such as a shell profile, wins over "
        f"OPENAI_API_KEY from {file}."
    )
    monkeypatch.setenv("OPENAI_API_KEY", "new-key")
    assert overruled_key("OPENAI_API_KEY", "GOOGLE_API_KEY") == ""
    monkeypatch.delenv("OPENAI_API_KEY")
    assert (api_key("OPENAI_API_KEY"), overruled_key("OPENAI_API_KEY")) == ("new-key", "")
    assert "OPENAI_API_KEY" not in os.environ  # it would be passed on to git


def test_other_keys_that_are_not_used(no_keys, monkeypatch, tmp_path):
    home, checkout = tmp_path / "home" / ".env", tmp_path / ".env"
    monkeypatch.setattr("cocode_mcp.config.__file__", str(tmp_path / "src" / "pkg" / "config.py"))
    (tmp_path / "pyproject.toml").touch()
    home.parent.mkdir()
    home.write_text("OPENAI_API_KEY=old\nGOOGLE_API_KEY=old\n")
    checkout.write_text("OPENAI_API_KEY=new\nGEMINI_API_KEY=new\n")
    Settings.from_env()
    assert api_key("OPENAI_API_KEY") == api_key("GOOGLE_API_KEY", "GEMINI_API_KEY") == "old"
    assert overruled_key("OPENAI_API_KEY") == (
        f" OPENAI_API_KEY from {home} wins over OPENAI_API_KEY from {checkout}."
    )
    assert overruled_key("GOOGLE_API_KEY", "GEMINI_API_KEY") == (
        f" GOOGLE_API_KEY from {home} wins over GEMINI_API_KEY from {checkout}."
    )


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
