
from app.llm.gemini_client import generate_response


def summarize_document(
    document_data: dict,
    batch_size: int = 5
) -> dict:
    """
    Generate a structured summary of an entire research paper.

    Uses hierarchical summarization:
    1. Divide document chunks into batches.
    2. Summarize each batch independently.
    3. Combine intermediate summaries into a final summary.

    This allows the system to summarize long research papers
    without sending the entire document in one API request.
    """

    if not document_data:
        raise ValueError("No document data provided.")

    chunks = document_data.get("chunks", [])

    if not chunks:
        raise ValueError("The document contains no text chunks.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    filename = document_data.get(
        "filename",
        "Unknown research paper"
    )

    # Divide chunks into smaller batches.
    batches = [
        chunks[i:i + batch_size]
        for i in range(0, len(chunks), batch_size)
    ]

    intermediate_summaries = []

    # -----------------------------------------
    # STAGE 1: SUMMARIZE INDIVIDUAL BATCHES
    # -----------------------------------------

    for batch_number, batch in enumerate(batches, start=1):

        context_parts = []

        for chunk in batch:

            page_number = chunk["page_number"]
            text = chunk["text"]

            context_parts.append(
                f"[Page {page_number}]\n{text}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are an academic research paper analysis assistant.

Analyze the following section of a research paper.

PAPER:
{filename}

SECTION {batch_number} OF {len(batches)}

INSTRUCTIONS:
1. Identify the main topics discussed.
2. Extract important concepts and arguments.
3. Identify research objectives, methods, and findings
   whenever they appear in this section.
4. Preserve important technical terminology.
5. Do not invent information.
6. Avoid unnecessary repetition.
7. Retain relevant page numbers in your notes.
8. If a detail is unclear, do not guess.

RESEARCH PAPER CONTENT:

{context}

Provide a concise but informative section summary.
"""

        summary = generate_response(prompt)

        intermediate_summaries.append({
            "section": batch_number,
            "summary": summary
        })

    # -----------------------------------------
    # STAGE 2: GENERATE FINAL SUMMARY
    # -----------------------------------------

    combined_summaries = "\n\n".join(
        [
            f"SECTION {item['section']} SUMMARY:\n"
            f"{item['summary']}"
            for item in intermediate_summaries
        ]
    )

    final_prompt = f"""
You are an expert academic research paper analyst.

Create a comprehensive and structured summary of the
following research paper using the intermediate summaries.

PAPER:
{filename}

INSTRUCTIONS:

Organize the final summary using these headings:

1. Research Overview
2. Research Problem
3. Research Objectives
4. Methodology
5. Data and Techniques Used
6. Key Findings
7. Main Contributions
8. Limitations
9. Conclusion

IMPORTANT RULES:

- Use only the information in the supplied summaries.
- Do not invent missing details.
- If a heading is not supported by the available information,
  explicitly state that it could not be identified.
- Preserve important technical terminology.
- Write in clear academic language.
- Avoid unnecessary repetition.
- Include original page references wherever available.
- Do not fabricate page citations.

INTERMEDIATE RESEARCH PAPER SUMMARIES:

{combined_summaries}

Generate the final structured research paper summary.
"""

    final_summary = generate_response(final_prompt)

    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "total_batches": len(batches),
        "section_summaries": intermediate_summaries,
        "final_summary": final_summary
    }
