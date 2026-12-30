
import numpy as np

from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import keyword_search
from app.retrieval.embedding_model import generate_query_embedding


filename = "unit 1 Dwbi.pdf"
query = "Explain the ETL process."

with open(f"data/uploads/{filename}", "rb") as file:
    document = process_pdf(file.read(), filename)

chunks = document["chunks"]
embeddings = document["embeddings"]

# Semantic ranking uses the original question.
query_embedding = generate_query_embedding(query)
similarities = np.dot(embeddings, query_embedding)

semantic_indices = np.argsort(similarities)[::-1]

# Keyword ranking uses the expanded query internally.
keyword_results = keyword_search(query, chunks)

semantic_ranks = {
    index: rank
    for rank, index in enumerate(semantic_indices, start=1)
}

keyword_ranks = {
    item["index"]: rank
    for rank, item in enumerate(keyword_results, start=1)
}

keyword_scores = {
    item["index"]: item["keyword_score"]
    for item in keyword_results
}

rrf_k = 60
semantic_weight = 0.6
keyword_weight = 0.4

print("\nETL RETRIEVAL DIAGNOSTICS")
print("=" * 75)

for index, chunk in enumerate(chunks):

    if chunk["page_number"] not in [11, 18]:
        continue

    semantic_rank = semantic_ranks.get(index)
    keyword_rank = keyword_ranks.get(index)

    semantic_score = (
        semantic_weight / (rrf_k + semantic_rank)
        if semantic_rank else 0
    )

    keyword_score = (
        keyword_weight / (rrf_k + keyword_rank)
        if keyword_rank else 0
    )

    rrf_score = semantic_score + keyword_score

    print("\nPage:", chunk["page_number"])
    print("Semantic rank:", semantic_rank)
    print("Semantic similarity:", round(float(similarities[index]), 4))
    print("Keyword rank:", keyword_rank)
    print("BM25 score:", round(keyword_scores.get(index, 0), 4))
    print("RRF score:", round(rrf_score, 6))
    print("-" * 75)
    print(chunk["text"][:500])
