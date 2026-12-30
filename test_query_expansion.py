from app.rag_pipeline import process_pdf
from app.retrieval.vector_search import keyword_search

files = [
    "unit 1 Dwbi.pdf",
    "unit 2 dwbi.pdf"
]

query = "ETL process extract transform load"

for filename in files:

    print("\n" + "=" * 80)
    print("DOCUMENT:", filename)
    print("=" * 80)

    with open(f"data/uploads/{filename}", "rb") as file:
        document = process_pdf(file.read(), filename)

    results = keyword_search(query, document["chunks"])

    for rank, result in enumerate(results[:5], start=1):

        chunk = document["chunks"][result["index"]]

        print("\n" + "-" * 60)
        print(
            f"RANK: {rank} | "
            f"PAGE: {chunk['page_number']} | "
            f"SCORE: {result['keyword_score']:.4f}"
        )
        print("-" * 60)

        print(chunk["text"][:1200])