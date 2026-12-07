from askdocs.config import load_settings


def test_load_settings_has_llm_model():
    settings = load_settings()

    assert isinstance(settings, dict)
    assert settings["llm"]["model"]
