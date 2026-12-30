
from app.llm.gemini_client import generate_response


def extract_methodology(
    document_data: dict,
    batch_size: int = 10
) -> dict:
    """
    Extract and classify methodology-related information.

    Distinguishes between:
    - Actual academic research methodology
    - Technical methodology and workflows
    - Illustrative examples
    - Proposed or recommended methods

    Uses batch processing to analyze long documents.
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

    # Divide document chunks into batches.
    batches = [
        chunks[i:i + batch_size]
        for i in range(0, len(chunks), batch_size)
    ]

    methodology_notes = []

    # ==========================================
    # STAGE 1: EXTRACT AND CLASSIFY EVIDENCE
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
You are an expert academic research analyst.

Your task is to identify and classify methodology-related
information in the provided document section.

PAPER: {filename}

SECTION {batch_number} OF {len(batches)}

IMPORTANT: First determine what kind of document or material
the text appears to describe.

Possible document types include:

- Empirical research paper
- Experimental research paper
- Survey or observational study
- Case study
- Literature review
- Conceptual or theoretical paper
- Technical tutorial or educational material
- Software or system development document
- Other or unclear

Do not force the document into an academic research category
when the evidence does not support it.

CLASSIFY INFORMATION INTO THESE CATEGORIES:

A. ACTUAL ACADEMIC RESEARCH METHODS

Information explicitly describing research that was actually
conducted.

Examples:
- Research design
- Qualitative, quantitative or mixed-method approach
- Actual study population and sample
- Sampling method
- Data collected for the study
- Surveys, interviews or experiments conducted
- Statistical analysis performed
- Research evaluation and validation

B. TECHNICAL METHODOLOGY

Technical processes, architectures and workflows explained
in the document.

Examples:
- Data warehouse development lifecycle
- ETL and ELT workflows
- Software development processes
- System architecture
- Database design
- Data modelling
- Algorithms and technical procedures

These must NOT automatically be described as academic
research methods.

C. ILLUSTRATIVE EXAMPLES

Examples used only to explain a concept.

Examples:
- A hypothetical retail company
- An imaginary university dataset
- Example customer or sales records
- Sample fact tables used for teaching
- Hypothetical business scenarios

Do not treat illustrative examples as actual study datasets,
research participants or collected observations.

D. PROPOSED OR RECOMMENDED METHODS

Methods suggested, discussed or recommended but not
necessarily implemented or used in an actual study.

E. SOFTWARE, TOOLS AND TECHNOLOGIES

Identify technologies mentioned in the text.

Distinguish between tools actually used in a study and tools
merely listed as examples or recommendations.

F. EVALUATION AND VALIDATION

Distinguish between:
- Research evaluation
- Experimental validation
- Statistical evaluation
- Technical data quality checks
- General recommendations

EXTRACTION RULES:

1. Extract only information supported by the supplied text.
2. Do not invent missing details.
3. Preserve technical terminology.
4. Include the original page number for every finding.
5. Clearly distinguish actual use from explanation,
   recommendation and illustration.
6. Do not interpret a technical workflow as academic
   research design.
7. Do not interpret example data as an actual dataset.
8. Do not assume that a mentioned tool or algorithm
   was actually used.
9. If the text does not establish whether something
   was actually performed, state that its status is unclear.
10. Do not infer a research approach merely from the
    subject matter.

Use this output structure:

1. Apparent Document Type
2. Actual Academic Research Methods
3. Technical Methodology and Workflows
4. Illustrative Examples
5. Proposed or Recommended Methods
6. Dataset and Data Sources
7. Software, Tools and Technologies
8. Evaluation and Validation

Attach page references to every finding.

If a category has no supporting information in this section,
omit it rather than inventing content.

DOCUMENT CONTENT:

{context}

Provide concise, evidence-based extraction notes.
"""

        notes = generate_response(prompt)

        methodology_notes.append({
            "section": batch_number,
            "notes": notes
        })

    if not methodology_notes:
        raise ValueError(
            "No usable text was found in the document batches."
        )

    # ==========================================
    # STAGE 2: COMBINE AND CLASSIFY FINDINGS
    # ==========================================

    combined_notes = "\n\n".join(
        [
            f"SECTION {item['section']}:\n{item['notes']}"
            for item in methodology_notes
        ]
    )

    final_prompt = f"""
You are an expert academic research methodology analyst.

Prepare a structured methodology analysis of the following
document:

PAPER: {filename}

Use ONLY the extracted evidence provided below.

Your most important responsibility is to distinguish
academic research methodology from technical methodology.

A technical document may explain complex processes,
architectures, algorithms and tools without describing
an actual academic research study.

Do not convert technical explanations into academic
research methods.

Use the following structure:

### 1. Document Type and Nature

Identify the apparent document type.

Explain briefly whether it describes an empirical study,
a case study, a conceptual discussion, a literature review,
a technical tutorial or another type of document.

Do not claim certainty if the evidence is insufficient.

### 2. Research Design

Describe the academic research design only if it is
explicitly supported by the document.

If the document does not describe an actual research
design, state:

"Not explicitly mentioned in the paper."

### 3. Research Approach and Type

Identify qualitative, quantitative or mixed-method
approaches only when explicitly supported.

Do not classify a technical explanation as a research
approach.

### 4. Dataset and Sample

Separate information into:

- Actual dataset used in the research
- Population and sample size
- Illustrative or hypothetical datasets
- Example business data and source systems

Never present an illustrative example as an actual
research dataset.

If no actual dataset or sample is established, say so.

### 5. Data Sources and Collection Methods

Describe actual research data collection methods
separately from technical data extraction processes.

For example, ETL extraction from ERP or CRM systems
is a technical data integration process unless the
document explicitly establishes that it was used
to collect data for a research study.

### 6. Sampling Technique

Report the sampling technique only if it is explicitly
identified in the document.

Do not infer a sampling technique from example data.

### 7. Technical Methodology and Workflows

Describe technical processes, architectures, lifecycles
and workflows discussed in the document.

Examples include:
- Data warehouse development lifecycle
- ETL and ELT processes
- Top-Down and Bottom-Up approaches
- Dimensional modelling
- Database and system architecture

Clearly label these as technical methodologies,
not academic research designs.

### 8. Algorithms, Models and Techniques

Identify relevant algorithms, models, frameworks,
statistical techniques and technical approaches.

Distinguish between techniques actually applied and
those merely explained or recommended.

### 9. Software and Tools Used

List software, databases, frameworks and technologies.

Separate tools explicitly used from tools merely
mentioned as examples or recommendations.

### 10. Evaluation and Validation Methods

Separate academic research evaluation and experimental
validation from technical data quality checks.

Do not describe data cleaning or duplicate removal
as research evaluation unless the document supports
that interpretation.

### 11. Overall Methodology Summary

Provide a concise summary of what the document actually
describes.

If it is primarily a technical or educational document
rather than an empirical research paper, explicitly
mention that distinction.

GENERAL RULES:

- Do not invent information.
- Use only evidence present in the extracted notes.
- Write "Not explicitly mentioned in the paper"
  when information is unavailable.
- Distinguish actual, proposed, illustrative and
  unexplained methods.
- Avoid repeating the same information.
- Preserve technical terminology.
- Attach page citations to individual findings.
- Use only page numbers present in the extracted notes.
- Do not fabricate citations.
- Do not treat the absence of information in one batch
  as proof that it is absent from the entire document.
- If the document type is unclear, say so.

EXTRACTED EVIDENCE:

{combined_notes}

Generate the final structured methodology analysis.
"""

    final_analysis = generate_response(final_prompt)

    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "total_batches": len(batches),
        "methodology_notes": methodology_notes,
        "methodology_analysis": final_analysis
    }
