def extract_text(content) -> str:
    """Returns the text of an LLM message's content, whatever shape it arrives in.

    Handles a plain str, a list of strs, and a list of content-block dicts
    (only blocks with type == "text" contribute). Raises ValueError if
    nothing is extracted, so an empty report fails loudly instead of silently."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        text = "".join(parts)
    else:
        raise TypeError(f"Unexpected message content type: {type(content).__name__}")

    if not text.strip():
        raise ValueError("LLM response contained no text")
    return text


def model_log_line(requested: str, response) -> str:
    """Returns one log line comparing the model we asked for with the model
    Gemini reports having used, so a silent reroute shows up in the logs.

    langchain-google-genai puts the API's model_version in
    response.response_metadata["model_name"], and omits the key when the
    version is missing or empty. Never raises: a missing or odd-shaped field
    is logged as MISSING rather than breaking the request."""
    try:
        metadata = getattr(response, "response_metadata", None)
        returned = metadata.get("model_name") if isinstance(metadata, dict) else None
    except Exception:
        returned = None

    if not isinstance(returned, str) or not returned.strip():
        return f"[model] requested={requested} returned=MISSING (no model_name in response metadata)"
    flag = "" if returned == requested else "  MISMATCH"
    return f"[model] requested={requested} returned={returned}{flag}"
