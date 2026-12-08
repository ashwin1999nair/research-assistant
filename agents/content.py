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
