
from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import retrieve_relevant_chunks
from app.retrieval.reranker import detect_query_intent


filename = "unit 1 Dwbi.pdf"

queries = [
    "What is a data warehouse?",
    "Explain the characteristics of a data warehouse.",
    "What are the components of a data warehouse?",
    "Define ETL",
    "Explain the ETL process",
    "What are ETL tools?"
]


with open(f"data/uploads/{filename}", "rb") as file:
    document = process_pdf(file.read(), filename)


for query in queries:

    print("\n" + "=" * 80)
    print("QUESTION:", query)
    print("DETECTED INTENT:", detect_query_intent(query))
    print("=" * 80)

    results = retrieve_relevant_chunks(
        query=query,
        chunks=document["chunks"],
        embeddings=document["embeddings"],
        top_k=5,
        apply_reranking=True
    )

    for rank, chunk in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Page:", chunk["page_number"])
        print("Similarity:", round(chunk["similarity_score"], 4))
        print("RRF score:", round(chunk["rrf_score"], 6))
        print("Intent score:", round(chunk["intent_score"], 4))
        print("Final score:", round(chunk["final_score"], 6))
        print("-" * 70)
        print(chunk["text"][:900])

    print("\n")
