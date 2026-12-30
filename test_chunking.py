from app.rag_pipeline import process_pdf


pdf_files = [
    "unit 1 Dwbi.pdf",
    "unit 2 dwbi.pdf"
]

for filename in pdf_files:

    print("\n" + "=" * 65)
    print("DOCUMENT:", filename)
    print("=" * 65)

    with open(f"data/uploads/{filename}", "rb") as file:
        pdf_bytes = file.read()

    document = process_pdf(pdf_bytes, filename)

    chunks = document["chunks"]

    word_counts = [
        len(chunk["text"].split())
        for chunk in chunks
    ]

    print("Total pages:", len(document["pages"]))
    print("Total chunks:", len(chunks))
    print("Smallest chunk:", min(word_counts), "words")
    print("Largest chunk:", max(word_counts), "words")
    print(
        "Average chunk size:",
        round(sum(word_counts) / len(word_counts), 2),
        "words"
    )

    print("\nFirst 10 chunks:")

    for chunk in chunks[:10]:

        print(
            f"Chunk {chunk['chunk_id']} | "
            f"Page {chunk['page_number']} | "
            f"Words: {len(chunk['text'].split())}"
        )