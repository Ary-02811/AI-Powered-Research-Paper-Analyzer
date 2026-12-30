
from app.llm.gemini_client import generate_response


def analyze_research_gaps(
    document_data: dict,
    batch_size: int = 10
) -> dict:
    """
    Analyse research gaps, limitations and future directions.

    Distinguishes between:
    - Explicitly stated research gaps
    - Author-acknowledged limitations
    - Author-suggested future research
    - Evidence-supported AI-inferred potential gaps

    Does not treat topics omitted from educational or
    technical documents as research gaps.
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

    batches = [
        chunks[i:i + batch_size]
        for i in range(0, len(chunks), batch_size)
    ]

    research_notes = []

    # ==========================================
    # STAGE 1: DOCUMENT AND EVIDENCE ANALYSIS
    # ==========================================

    for batch_number, batch in enumerate(batches, start=1):

        context_parts = []

        for chunk in batch:

            page_number = chunk.get(
                "page_number",
                "Unknown"
            )

            text = chunk.get("text", "")

            if not text.strip():
                continue

            context_parts.append(
                f"[Page {page_number}]\n{text}"
            )

        context = "\n\n".join(context_parts)

        if not context.strip():
            continue

        prompt = f"""
You are an expert academic research gap analyst.

Analyse the supplied section of the document.

DOCUMENT: {filename}

SECTION: {batch_number} of {len(batches)}

First determine the apparent nature of the document.

Possible document types:

- Empirical research paper
- Experimental research paper
- Survey or observational study
- Case study
- Literature review
- Systematic review
- Conceptual or theoretical paper
- Technical tutorial or educational material
- Technical documentation
- Other or unclear

Do not assume that every document is a research paper.

CLASSIFY THE FOLLOWING INFORMATION:

A. EXPLICITLY STATED RESEARCH GAPS

Identify gaps directly acknowledged by the authors.

B. AUTHOR-ACKNOWLEDGED LIMITATIONS

Identify limitations explicitly associated with an actual
study or research discussed in the document.

Do not classify general technical disadvantages as
limitations of an academic study.

C. FUTURE RESEARCH DIRECTIONS

Identify future research explicitly suggested by authors.

D. UNANSWERED RESEARCH QUESTIONS

Identify questions that the document explicitly leaves
unanswered or unresolved.

E. POTENTIAL GAPS IDENTIFIED BY AI

This category requires particularly strict reasoning.

An AI-inferred potential gap is acceptable only when
the document provides meaningful evidence of an
unresolved problem, incomplete investigation, conflicting
findings, methodological weakness or limitation.

DO NOT generate potential research gaps merely because:

- A technology or topic is not discussed.
- A document focuses on older technologies.
- A tutorial does not cover advanced concepts.
- A technical explanation is introductory.
- A particular algorithm or architecture is omitted.
- The document does not discuss every possible application.

For technical tutorials, lecture notes and educational
documents, do not generate AI-inferred research gaps
based only on omitted topics.

If the document does not contain sufficient evidence
of an unresolved research problem, state:

"No evidence-supported potential research gaps
identified in this section."

For every potential gap that is genuinely supported:

- Identify the specific evidence.
- Explain the unresolved issue.
- Explain why it may deserve investigation.
- Label it as an AI inference.
- State that external literature review is necessary.

IMPORTANT RULES:

1. Use only the supplied document section.
2. Never invent research gaps or limitations.
3. Distinguish author statements from AI interpretations.
4. Do not confuse technical disadvantages with
   research limitations.
5. Do not treat educational examples as actual research.
6. Do not infer gaps from missing topics alone.
7. Preserve technical terminology.
8. Include original page numbers for every finding.
9. If no relevant evidence is found, state that clearly.
10. Do not force academic research-gap categories onto
    technical or educational material.

OUTPUT FORMAT:

1. Apparent Document Type
2. Explicitly Stated Research Gaps
3. Author-Acknowledged Limitations
4. Author-Suggested Future Research
5. Unanswered Research Questions
6. Evidence-Supported AI-Inferred Potential Gaps

DOCUMENT CONTENT:

{context}

Provide concise, evidence-based analysis notes.
"""

        notes = generate_response(prompt)

        research_notes.append({
            "section": batch_number,
            "notes": notes
        })

    if not research_notes:
        raise ValueError(
            "No usable text was found in the document batches."
        )

    # ==========================================
    # STAGE 2: FINAL RESEARCH GAP ANALYSIS
    # ==========================================

    combined_notes = "\n\n".join(
        [
            f"SECTION {item['section']}:\n{item['notes']}"
            for item in research_notes
        ]
    )

    final_prompt = f"""
You are an expert academic research gap analyst.

Prepare a structured research gap analysis for:

DOCUMENT: {filename}

Use ONLY the extracted evidence provided below.

Your most important responsibility is to distinguish
genuine research gaps from general technical discussions
and topics omitted from educational material.

DOCUMENT CLASSIFICATION:

Determine whether the document is primarily:

- An empirical research paper
- A literature or systematic review
- A conceptual paper
- A case study
- A technical tutorial or educational document
- Other or unclear

Do not force a research gap analysis when the document
does not describe research.

USE THESE HEADINGS:

### 1. Document Type and Nature

Explain the apparent nature and purpose of the document.

### 2. Explicitly Stated Research Gaps

Report only gaps explicitly acknowledged by the authors.

If none were identified, write:
"Not explicitly identified in the document."

### 3. Author-Acknowledged Limitations

Describe limitations explicitly acknowledged by authors.

Do not confuse general technical disadvantages with
limitations of an actual research study.

### 4. Author-Suggested Future Research

Describe future research directions explicitly
suggested by the authors.

Do not invent future work.

### 5. Unanswered Research Questions

List unresolved research questions only when
supported by the document.

### 6. Evidence-Supported AI-Inferred Potential Gaps

Apply the following strict conditions:

A potential gap must be supported by meaningful
evidence of an unresolved research problem.

Acceptable evidence may include:

- A limitation affecting the study's conclusions.
- Conflicting findings that remain unresolved.
- An acknowledged methodological weakness.
- An incomplete investigation explicitly indicated
  by the document.
- A result or problem that the document identifies
  but does not adequately resolve.

DO NOT generate gaps merely because:

- A topic is missing from the document.
- A newer technology is not discussed.
- The document is introductory.
- A tutorial does not cover advanced methods.
- A technical architecture has not been compared
  with every possible alternative.

SPECIAL RULE FOR EDUCATIONAL AND TECHNICAL DOCUMENTS:

If the document is primarily a tutorial, lecture note,
educational resource or technical reference:

- Do not infer research gaps from omitted topics.
- Do not suggest modern technologies as gaps simply
  because they are absent.
- Report no evidence-supported AI-inferred gaps unless
  the document itself identifies a meaningful
  unresolved problem.

For genuine research papers, potential gaps may be
suggested only when the extracted evidence supports them.

Every AI-inferred gap must:

1. Be clearly labelled as an AI inference.
2. Include supporting page references.
3. Explain the unresolved problem.
4. Explain why further investigation may be useful.
5. State that external literature review is required
   before confirming it as a genuine research gap.

If no evidence-supported gaps exist, write:

"No evidence-supported AI-inferred potential research
gaps identified in the document."

### 7. Overall Research Gap Summary

Summarize what the document actually establishes.

If it is not an empirical or review-based research paper,
explain that a conventional academic research-gap analysis
may not be applicable.

GENERAL RULES:

- Never invent information.
- Use only evidence in the extracted notes.
- Distinguish author statements from AI inferences.
- Preserve page citations.
- Use only page numbers present in extracted notes.
- Do not fabricate citations.
- Do not treat absence of information in one section
  as proof of absence from the entire document.
- Avoid unnecessary repetition.
- Do not overstate certainty.

EXTRACTED NOTES:

{combined_notes}

Generate the final structured research gap analysis.
"""

    final_analysis = generate_response(final_prompt)

    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "total_batches": len(batches),
        "research_notes": research_notes,
        "gap_analysis": final_analysis
    }
