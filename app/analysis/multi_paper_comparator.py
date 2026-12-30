
from app.llm.gemini_client import generate_response


def compare_papers(
    documents: list[dict],
    batch_size: int = 10
) -> dict:
    """
    Compare multiple academic papers or technical documents.

    Extracts evidence from each document independently,
    then performs an evidence-grounded comparison.

    Distinguishes between:
    - Actual research findings
    - Technical explanations
    - Illustrative examples
    - Proposed methods
    - Author-stated limitations
    - AI-inferred observations
    """

    if not documents:
        raise ValueError("No research papers provided.")

    if len(documents) < 2:
        raise ValueError(
            "At least two research papers are required for comparison."
        )

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    paper_notes = []

    # =====================================================
    # STAGE 1: EXTRACT INFORMATION FROM EACH DOCUMENT
    # =====================================================

    for paper_index, document in enumerate(documents, start=1):

        filename = document.get(
            "filename",
            f"Research Paper {paper_index}"
        )

        chunks = document.get("chunks", [])

        if not chunks:
            raise ValueError(
                f"No readable text found in {filename}."
            )

        batches = [
            chunks[i:i + batch_size]
            for i in range(0, len(chunks), batch_size)
        ]

        section_notes = []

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
You are an expert academic research and technical
document analyst.

Analyse the following section of a document.

DOCUMENT: {filename}
SECTION: {batch_number} of {len(batches)}

First identify the apparent nature of the document.

Possible types include:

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

Do not assume that every document is an academic
research paper.

EXTRACT THE FOLLOWING INFORMATION:

1. Document type and purpose.

2. Research objectives and problem statement.
   Distinguish actual research objectives from
   general educational objectives.

3. Research methodology and design.
   Separate academic research methods from technical
   workflows, architectures and development processes.

4. Dataset, population, sample and data sources.
   Distinguish actual research datasets from
   hypothetical examples and illustrative business data.

5. Algorithms, models and techniques.
   Distinguish methods actually applied from those
   merely explained, proposed or recommended.

6. Results and key findings.
   Report actual experimental findings separately
   from conceptual explanations and examples.

7. Performance metrics and numerical results.
   Preserve exact values and their page references.
   Do not invent missing metrics.

8. Author-acknowledged limitations.
   Distinguish limitations of an actual study from
   general technical disadvantages.

9. Explicit research gaps and future directions.
   Separate author-stated information from AI inference.

10. Software, tools and technologies.
    Distinguish tools actually used from tools
    mentioned as examples.

IMPORTANT RULES:

- Use only the supplied document content.
- Do not invent missing information.
- Preserve technical terminology and numerical results.
- Include original page numbers for every finding.
- Clearly distinguish actual findings from examples.
- Do not treat hypothetical data as an actual dataset.
- Do not treat technical workflows as academic research
  methodology.
- Do not assume a method was implemented merely because
  it is mentioned.
- Do not interpret missing topics as research gaps.
- Do not present general technical disadvantages as
  limitations of an academic study.
- If information is unavailable in this section,
  state that it was not identified in this section.

DOCUMENT CONTENT:

{context}

Provide concise, structured analysis notes.
"""

            notes = generate_response(prompt)

            section_notes.append({
                "section": batch_number,
                "notes": notes
            })

        if not section_notes:
            raise ValueError(
                f"No usable text found in {filename}."
            )

        paper_notes.append({
            "filename": filename,
            "total_chunks": len(chunks),
            "total_batches": len(batches),
            "section_notes": section_notes
        })

    # =====================================================
    # STAGE 2: PREPARE INDIVIDUAL DOCUMENT ANALYSIS
    # =====================================================

    comparison_context = []

    for paper in paper_notes:

        paper_content = "\n\n".join(
            [
                f"SECTION {item['section']}:\n{item['notes']}"
                for item in paper["section_notes"]
            ]
        )

        comparison_context.append(
            f"""
DOCUMENT: {paper['filename']}

EXTRACTED ANALYSIS:

{paper_content}
"""
        )

    combined_context = "\n\n".join(comparison_context)

    paper_names = ", ".join(
        paper["filename"] for paper in paper_notes
    )

    # =====================================================
    # STAGE 3: EVIDENCE-GROUNDED COMPARISON
    # =====================================================

    final_prompt = f"""
You are an expert academic research analyst.

Compare the following documents:

{paper_names}

Use ONLY the extracted analysis notes supplied below.

IMPORTANT:

Not every uploaded document is necessarily a research paper.

Some may be:
- Research papers
- Literature reviews
- Technical tutorials
- Educational notes
- Conceptual documents
- Technical documentation

First identify the nature of each document.

Do not force an academic research comparison when
the documents are fundamentally different in purpose.

Prepare the comparison using these headings:

### 1. Document Types and Objectives

Identify the nature and purpose of each document.

Distinguish research objectives from educational
or technical learning objectives.

### 2. Research Problems and Objectives

Compare research problems and objectives only where
the documents actually describe them.

### 3. Research Methodologies and Technical Approaches

Separate academic research designs from technical
architectures, development lifecycles and workflows.

### 4. Datasets and Data Sources

Compare actual datasets, populations and samples.

Keep hypothetical examples and illustrative data
separate from actual research datasets.

### 5. Algorithms, Models and Techniques

Compare methods and techniques discussed or applied.

Clearly distinguish actual implementation from
conceptual explanation or recommendation.

### 6. Results and Key Findings

Compare actual findings supported by the documents.

Do not treat technical explanations or hypothetical
examples as experimental results.

### 7. Performance Comparison

Compare numerical performance only when the available
evidence establishes that the results are meaningfully
comparable.

Consider:
- Dataset differences
- Evaluation metric differences
- Experimental conditions
- Model configurations
- Testing procedures

If these conditions differ or are unavailable,
state that direct numerical comparison is not possible.

### 8. Limitations

Separate author-acknowledged research limitations
from general technical disadvantages.

### 9. Research Gaps and Future Directions

Report author-stated gaps and future research separately.

AI-inferred opportunities must be clearly labelled
and supported by evidence.

Do not generate research gaps merely because a
document does not discuss a particular topic.

For tutorials and educational documents, avoid
inventing academic research gaps.

### 10. Similarities Between the Documents

Identify genuine common concepts, methods, findings
or subject areas.

### 11. Major Differences Between the Documents

Explain meaningful differences in scope, approach,
purpose, methods and findings.

### 12. Overall Comparative Analysis

Provide a balanced conclusion.

Do not automatically declare one document superior.

If documents have different purposes, explain why
their direct academic comparison is limited.

COMPARISON RULES:

1. Use only evidence from the extracted notes.
2. Attribute findings to the correct filename.
3. Include page references for specific findings.
4. Do not invent results, datasets, metrics or methods.
5. Distinguish actual findings from illustrative examples.
6. Distinguish author-stated limitations from AI observations.
7. Do not compare incompatible numerical results.
8. Do not assume that every document is a research paper.
9. Explicitly identify unavailable information.
10. Do not fabricate citations.
11. Avoid unnecessary repetition.
12. Maintain clear academic language.
13. If information is missing, say so rather than guessing.

EXTRACTED DOCUMENT ANALYSIS:

{combined_context}

Generate the final evidence-grounded comparative analysis.
"""

    comparison_result = generate_response(final_prompt)

    # =====================================================
    # RETURN COMPARISON RESULTS
    # =====================================================

    return {
        "paper_names": [
            paper["filename"] for paper in paper_notes
        ],
        "total_papers": len(documents),
        "paper_notes": paper_notes,
        "comparison_analysis": comparison_result
    }
