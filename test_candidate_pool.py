from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import retrieve_relevant_chunks

filename = "unit 1 Dwbi.pdf"
query = "Explain the ETL process."

with open(f"data/uploads/{filename}", "rb") as file:
    document = process_pdf(file.read(), filename)

candidates = retrieve_relevant_chunks(
    query=query,
    chunks=document["chunks"],
    embeddings=document["embeddings"],
    top_k=15
)

print("\nTOP 15 RETRIEVED CANDIDATES")
print("=" * 70)

for rank, chunk in enumerate(candidates, start=1):
    print(
        f"\nRank: {rank}"
        f"\nPage: {chunk['page_number']}"
        f"\nSemantic similarity: {chunk['similarity_score']:.4f}"
        f"\nRRF score: {chunk['rrf_score']:.6f}"
    )
    print(chunk["text"][:250])