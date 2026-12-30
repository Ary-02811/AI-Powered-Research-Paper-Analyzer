
from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import retrieve_relevant_chunks
from app.retrieval.reranker import (
    detect_query_intent,
    calculate_intent_score
)

filename = "unit 1 Dwbi.pdf"
query = "Define ETL."

with open(f"data/uploads/{filename}", "rb") as file:
    document = process_pdf(file.read(), filename)

candidates = retrieve_relevant_chunks(
    query=query,
    chunks=document["chunks"],
    embeddings=document["embeddings"],
    top_k=15
)

intent = detect_query_intent(query)

print("\nDEFINITION DIAGNOSTICS")
print("=" * 70)

for chunk in candidates:

    if chunk["page_number"] not in [8, 10, 18]:
        continue

    score = calculate_intent_score(
        query=query,
        chunk=chunk,
        intent=intent
    )

    print("\nPage:", chunk["page_number"])
    print("RRF score:", round(chunk["rrf_score"], 6))
    print("Intent score:", round(score, 4))
    print("-" * 70)
    print(chunk["text"])
