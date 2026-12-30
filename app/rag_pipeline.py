
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_chunker import create_chunks
from app.ingestion.document_cache import (
    load_cached_document,
    save_cached_document
)
from app.retrieval.embedding_model import generate_embeddings
from app.retrieval.vector_search import retrieve_relevant_chunks
from app.retrieval.context_builder import build_context

from app.llm.gemini_client import generate_response



def process_pdf(pdf_bytes: bytes, filename: str = "Unknown.pdf") -> dict:
    """
    Process a PDF or load its previously processed data.

    Uses persistent disk caching to avoid repeating OCR,
    chunking and embedding generation.
    """

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    # Check whether this PDF was processed previously.
    cached_document = load_cached_document(
        pdf_bytes,
        filename
    )

    if cached_document is not None:
        return cached_document

    print(f"Processing new PDF: {filename}")

    # Extract text while preserving page numbers.
    pages = extract_pages(pdf_bytes)

    # Divide extracted text into chunks.
    chunks = create_chunks(pages)

    # Attach source filename to every chunk.
    for chunk in chunks:
        chunk["source"] = filename

    # Generate embeddings.
    embeddings = generate_embeddings(chunks)

    document_data = {
        "filename": filename,
        "pages": pages,
        "chunks": chunks,
        "embeddings": embeddings
    }

    # Save processed document for future use.
    save_cached_document(
        pdf_bytes,
        filename,
        document_data
    )

    return document_data



def combine_documents(documents: list[dict]) -> dict:
    """
    Combine multiple processed PDFs into one searchable collection.
    """

    if not documents:
        raise ValueError("No processed documents provided.")

    all_chunks = []
    all_embeddings = []

    for document in documents:
        all_chunks.extend(document["chunks"])
        all_embeddings.append(document["embeddings"])

    import numpy as np

    combined_embeddings = np.vstack(all_embeddings)

    return {
        "documents": documents,
        "chunks": all_chunks,
        "embeddings": combined_embeddings
    }


def ask_question(
    question: str,
    document_data: dict,
    top_k: int = 3
) -> dict:
    """
    Answer a question using one or multiple research papers.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not document_data:
        raise ValueError("Please process at least one PDF first.")

    chunks = document_data["chunks"]
    embeddings = document_data["embeddings"]

    # Retrieve relevant passages across all uploaded papers.
    retrieved_chunks = retrieve_relevant_chunks(
        query=question,
        chunks=chunks,
        embeddings=embeddings,
        top_k=top_k
    )

    # Build context with source filenames and page numbers.
    context = build_context(retrieved_chunks)

    prompt = f"""
You are an AI research paper analysis assistant.

Answer the user's question using ONLY the research paper
context provided below.

RULES:
1. Base your answer strictly on the provided context.
2. Never invent facts or information.
3. If the answer is unavailable, clearly say so.
4. Keep the answer clear, accurate, and structured.
5. Cite every relevant source using this format:
   [Source: filename.pdf, Page X]
6. When information comes from multiple papers,
   distinguish between their findings.
7. Do not confuse pages belonging to different PDFs.
8. Do not create citations for sources not provided.

RESEARCH PAPER CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    answer = generate_response(prompt)

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "context": context
    }
