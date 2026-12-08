from agents.content import extract_text
import pytest

def test_plain_string_passes_through():
    assert extract_text("A report.") == "A report."

def test_list_of_strings_is_joined():
    assert extract_text(["Part one. ", "Part two."]) == "Part one. Part two."

def test_text_blocks_extracted_from_dicts():
    # Shape Gemini returned on 7 Dec: text block with nested signature data
    content = [{"type": "text", "text": "The report.", "extras": {"signature": "abc123="}}]
    assert extract_text(content) == "The report."

def test_non_text_blocks_are_ignored():
    content = [
        {"type": "thinking", "thinking": "internal reasoning"},
        {"type": "text", "text": "Visible report."},
    ]
    assert extract_text(content) == "Visible report."

def test_empty_extraction_raises():
    # A list with no text blocks must fail loudly, not return ""
    with pytest.raises(ValueError):
        extract_text([{"type": "thinking", "thinking": "only reasoning"}])

def test_empty_string_raises():
    with pytest.raises(ValueError):
        extract_text("   ")
