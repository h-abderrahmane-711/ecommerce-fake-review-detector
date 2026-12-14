from app.config import FAKE_PHRASES

def analyze_linguistic_cues(text: str) -> str:
    """Scans review text for synthetic bigram patterns identified during Week 3 EDA."""
    lower_text = text.lower()
    detected = [phrase for phrase in FAKE_PHRASES if phrase in lower_text]
    word_count = len(text.split())

    lines = [f"- **Word Count:** {word_count} words"]
    if detected:
        formatted_phrases = "`, `".join(detected)
        lines.append(f"- **Template Bigrams Detected (Week 3 Signal):** `{formatted_phrases}`")
    else:
        lines.append("- **Template Bigrams Detected:** None of the top synthetic bigrams found.")

    return "\n".join(lines)