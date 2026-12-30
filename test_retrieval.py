from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import (
    retrieve_relevant_chunks,
    keyword_search
)


# Load both DWBI PDFs
pdf_files = [
    "unit 1 Dwbi.pdf",
    "unit 2 dwbi.pdf"
]

documents = {}

for filename in pdf_files:

    print(f"\nLoading: {filename}")

    with open(f"data/uploads/{filename}", "rb") as file:
        pdf_bytes = file.read()

    documents[filename] = process_pdf(
        pdf_bytes,
        filename
    )


# Questions for retrieval evaluation
questions = [
    "What are the four characteristics of a data warehouse?",
    "Explain the ETL process.",
    "What are the different OLAP operations?",
    "What is the difference between a star schema and a snowflake schema?"
]


print("\n========== RETRIEVAL QUALITY TEST ==========")


for question in questions:

    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)

    # Search both documents independently
    for filename, document in documents.items():

        print(f"\nDOCUMENT: {filename}")

        keyword_results = keyword_search(question, document["chunks"])

        print("\nBM25 KEYWORD RANKING:")
        for rank, item in enumerate(keyword_results[:5], start=1):
             chunk = document["chunks"][item["index"]]
             print(
                f"Rank: {rank} | "
                f"Page: {chunk['page_number']} | "
                f"BM25 Score: {item['keyword_score']:.4f}"
    )
        results = retrieve_relevant_chunks(
            query=question,
            chunks=document["chunks"],
            embeddings=document["embeddings"],
            top_k=3
        )

        for rank, chunk in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(
                f"Similarity Score: "
                f"{chunk['similarity_score']:.4f}"
            )
            print("RRF Score:", chunk["rrf_score"])
            print(f"Page Number: {chunk['page_number']}")

            print("\nRetrieved Text:")
            print(chunk["text"])

            print("-" * 50)


print("\nRETRIEVAL QUALITY TEST COMPLETED")