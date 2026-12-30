def create_chunks(
    pages: list[dict],
    chunk_size: int = 250,
    overlap: int = 50,
    min_chunk_size: int = 80
) -> list[dict]:
    """
    Create overlapping, page-aware text chunks.

    Small leftover chunks are merged with the preceding
    chunk to avoid excessively short retrieval passages.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    if min_chunk_size <= 0 or min_chunk_size > chunk_size:
        raise ValueError(
            "Minimum chunk size must be positive and no greater than chunk size."
        )

    chunks = []
    chunk_id = 0

    for page in pages:

        if "text" not in page or "page_number" not in page:
            raise ValueError(
                "Every page must contain text and page_number."
            )

        words = page["text"].split()
        page_number = page["page_number"]

        if not words:
            continue

        page_chunks = []
        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            page_chunks.append(words[start:end])

            if end == len(words):
                break

            start += chunk_size - overlap

        # Merge a very small final chunk with its predecessor.
        if (
            len(page_chunks) > 1
            and len(page_chunks[-1]) < min_chunk_size
        ):
            page_chunks[-2].extend(page_chunks[-1][overlap:])
            page_chunks.pop()

        for chunk_words in page_chunks:

            chunks.append({
                "chunk_id": chunk_id,
                "page_number": page_number,
                "text": " ".join(chunk_words)
            })

            chunk_id += 1

    return chunks