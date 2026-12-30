
import re
import math
import numpy as np

from collections import defaultdict, Counter

from app.retrieval.embedding_model import generate_query_embedding
from app.retrieval.query_expansion import expand_query
from app.retrieval.reranker import rerank_chunks


# Common English words that usually add little search value.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "am",
    "and", "or", "but", "if",
    "of", "in", "on", "at", "to", "for",
    "from", "by", "with", "about", "into",
    "what", "which", "who", "whom", "when",
    "where", "why", "how",
    "do", "does", "did",
    "has", "have", "had",
    "can", "could", "should", "would",
    "will", "shall", "may", "might",
    "this", "that", "these", "those",
    "it", "its", "they", "them",
    "their", "there", "here",
    "explain", "describe", "discuss",
    "define", "give", "show", "list"
}


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable words."""

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return [
        word for word in words
        if word not in STOPWORDS
    ]


def keyword_search(
    query: str,
    chunks: list[dict],
    k1: float = 1.5,
    b: float = 0.75
) -> list[dict]:
    """
    Rank document chunks using BM25.

    The query is expanded before keyword matching
    to improve retrieval of related technical terms.
    """

    expanded_query = expand_query(query)
    query_terms = tokenize(expanded_query)

    if not query_terms:
        return []

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    total_chunks = len(tokenized_chunks)

    if total_chunks == 0:
        return []

    average_length = (
        sum(len(words) for words in tokenized_chunks)
        / total_chunks
    )

    if average_length == 0:
        return []

    document_frequency = Counter()

    for words in tokenized_chunks:
        document_frequency.update(set(words))

    results = []

    for index, words in enumerate(tokenized_chunks):

        word_counts = Counter(words)
        document_length = len(words)

        score = 0.0

        for term in query_terms:

            frequency = word_counts.get(term, 0)

            if frequency == 0:
                continue

            df = document_frequency[term]

            idf = math.log(
                1 + (
                    total_chunks - df + 0.5
                ) / (
                    df + 0.5
                )
            )

            numerator = frequency * (k1 + 1)

            denominator = frequency + k1 * (
                1 - b + b * (
                    document_length / average_length
                )
            )

            score += idf * (numerator / denominator)

        if score > 0:
            results.append({
                "index": index,
                "keyword_score": float(score)
            })

    results.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    return results


def retrieve_relevant_chunks(
    query: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    top_k: int = 5,
    min_similarity: float | None = None,
    rrf_k: int = 60,
    apply_reranking: bool = True
) -> list[dict]:
    """
    Hybrid retrieval using:

    1. Semantic similarity.
    2. Expanded BM25 keyword search.
    3. Weighted Reciprocal Rank Fusion.
    4. Intent-aware reranking.

    When apply_reranking is True, a wider candidate pool
    is retrieved before reranking the final results.

    Set apply_reranking=False to inspect raw hybrid
    retrieval results without intent-aware reranking.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not chunks:
        raise ValueError("No document chunks available.")

    if not isinstance(apply_reranking, bool):
        raise ValueError("apply_reranking must be True or False.")

    embeddings = np.asarray(embeddings)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be two-dimensional.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(rrf_k, int)
        or isinstance(rrf_k, bool)
        or rrf_k <= 0
    ):
        raise ValueError("rrf_k must be a positive integer.")

    if min_similarity is not None:
        if (
            not isinstance(min_similarity, (int, float))
            or isinstance(min_similarity, bool)
            or not -1 <= min_similarity <= 1
        ):
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

    # Determine how many candidates should be retrieved.
    if apply_reranking:
        candidate_k = min(
            len(chunks),
            max(top_k * 3, 15)
        )
    else:
        candidate_k = top_k

    # 1. Semantic retrieval uses the original query.
    query_embedding = generate_query_embedding(query)

    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            "Query and document embedding dimensions differ."
        )

    similarities = np.dot(
        embeddings,
        query_embedding
    )

    semantic_indices = np.argsort(similarities)[::-1]

    # 2. BM25 retrieval uses the expanded query internally.
    keyword_results = keyword_search(
        query=query,
        chunks=chunks
    )

    # 3. Weighted Reciprocal Rank Fusion.
    semantic_weight = 0.6
    keyword_weight = 0.4

    rrf_scores = defaultdict(float)

    for rank, index in enumerate(
        semantic_indices,
        start=1
    ):
        rrf_scores[index] += (
            semantic_weight / (rrf_k + rank)
        )

    for rank, item in enumerate(
        keyword_results,
        start=1
    ):
        rrf_scores[item["index"]] += (
            keyword_weight / (rrf_k + rank)
        )

    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # 4. Build the hybrid retrieval candidate pool.
    candidates = []

    for index in ranked_indices:

        similarity_score = float(similarities[index])

        if (
            min_similarity is not None
            and similarity_score < min_similarity
        ):
            continue

        result = chunks[index].copy()

        result["similarity_score"] = similarity_score
        result["rrf_score"] = float(rrf_scores[index])

        candidates.append(result)

        if len(candidates) >= candidate_k:
            break

    if not candidates:
        return []

    # 5. Apply intent-aware reranking.
    if apply_reranking:
        results = rerank_chunks(
            query=query,
            chunks=candidates,
            top_k=top_k
        )
    else:
        results = candidates[:top_k]

    return results
