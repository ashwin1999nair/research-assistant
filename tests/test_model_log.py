from types import SimpleNamespace

from agents.content import model_log_line


def test_reports_returned_model_when_it_matches():
    response = SimpleNamespace(response_metadata={"model_name": "gemini-3.5-flash"})
    assert model_log_line("gemini-3.5-flash", response) == (
        "[model] requested=gemini-3.5-flash returned=gemini-3.5-flash"
    )


def test_flags_mismatch_when_provider_reroutes():
    # The 1 December failure: asked for one model, served by another
    response = SimpleNamespace(response_metadata={"model_name": "gemini-3.5-flash-lite"})
    line = model_log_line("gemini-2.5-flash", response)
    assert "returned=gemini-3.5-flash-lite" in line
    assert "MISMATCH" in line


def test_missing_model_name_is_logged_plainly():
    # The library omits the key when the API sends no model_version
    response = SimpleNamespace(response_metadata={"model_provider": "google_genai"})
    line = model_log_line("gemini-3.5-flash", response)
    assert "returned=MISSING" in line
    assert "MISMATCH" not in line


def test_missing_or_malformed_metadata_never_raises():
    for response in [
        SimpleNamespace(),                                  # no attribute at all
        SimpleNamespace(response_metadata=None),
        SimpleNamespace(response_metadata="not a dict"),
        SimpleNamespace(response_metadata={"model_name": ""}),
        SimpleNamespace(response_metadata={"model_name": None}),
        None,
    ]:
        assert "returned=MISSING" in model_log_line("gemini-3.5-flash", response)
