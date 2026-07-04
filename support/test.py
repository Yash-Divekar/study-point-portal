def summarize_article(article, model):
    prompt = (
        "Summarize the following news article in exactly 2 sentences. "
        "If the summary exceeds 50 words, truncate it to the nearest complete sentence.\n\n"
        f"Article:\n{article}"
    )

    response = model.generate_content(prompt)
    summary = response.text.strip()

    sentences = summary.split(". ")
    trimmed = []
    word_count = 0
    for s in sentences:
        words = s.split()
        if word_count + len(words) <= 50:
            trimmed.append(s)
            word_count += len(words)
        else:
            break

    final_summary = ". ".join(trimmed).strip()
    if not final_summary.endswith("."):
        final_summary += "."
    return final_summary
