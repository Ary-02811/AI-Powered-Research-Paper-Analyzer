
def build_context(retrieved_chunks: list[dict]) -> str:
    """
    Combine retrieved passages while preserving
    their original PDF filenames and page numbers.
    """

    if not retrieved_chunks:
        return ""

    context_parts = []

    for chunk in retrieved_chunks:

        filename = chunk.get("source", "Unknown.pdf")
        page_number = chunk["page_number"]
        text = chunk["text"]

        context_parts.append(
            f"[Source: {filename} | Page: {page_number}]\n{text}"
        )

    return "\n\n".join(context_parts)
