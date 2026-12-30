import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.rag_pipeline import (
    process_pdf,
    combine_documents,
    ask_question
)

from app.analysis.paper_analyzer import summarize_document
from app.analysis.methodology_extractor import extract_methodology
from app.analysis.research_gap_analyzer import analyze_research_gaps
from app.analysis.multi_paper_comparator import compare_papers
from app.ui.report_viewer import render_report_viewer

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Research Paper Analyzer",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

/* Main application background */

.stApp {
    background-color: #111418;
    color: #E6EAF0;
}

/* Main content area */

.block-container {
    max-width: 1450px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #171C22;
    border-right: 1px solid #29313B;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

/* Typography */

h1, h2, h3, h4 {
    color: #EDF1F6 !important;
    letter-spacing: -0.4px;
}

p, label, span {
    color: #C1CAD5;
}

[data-testid="stCaptionContainer"] {
    color: #8793A2;
}

/* Header */

.app-eyebrow {
    display: block;
    color: #78A9D4;
    font-size: 0.75rem;
    font-weight: 700;
    line-height: 1.6;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding-top: 0.2rem;
    padding-bottom: 0.15rem;
    margin-bottom: 0.5rem;
    overflow: visible;
}

.app-title {
    color: #F1F4F8;
    font-size: 2.15rem;
    font-weight: 700;
    letter-spacing: -1px;
    margin-bottom: 0.35rem;
}

.app-description {
    color: #8E9BAA;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

/* Section labels */

.section-label {
    color: #80AFCF;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: #191F27;
    border: 1px solid #2B3541;
    border-radius: 8px;
    padding: 18px 20px;
}

[data-testid="stMetricLabel"] {
    color: #91A0B0 !important;
    font-size: 0.82rem;
}

[data-testid="stMetricValue"] {
    color: #EAF0F6 !important;
    font-size: 1.8rem;
    font-weight: 650;
}

/* Buttons */

.stButton > button {
    background-color: #416F96;
    color: #FFFFFF;
    border: 1px solid #507FA6;
    border-radius: 6px;
    min-height: 42px;
    font-weight: 600;
    transition: background-color 0.15s ease;
}

.stButton > button:hover {
    background-color: #507FA6;
    border-color: #6594BA;
    color: #FFFFFF;
}

.stButton > button:focus {
    box-shadow: 0 0 0 2px #78A9D4;
}

/* Input fields */

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background-color: #1A2028;
    color: #E6EAF0;
    border-color: #35404D;
    border-radius: 6px;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #303A46;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    color: #98A5B4;
    border-radius: 5px 5px 0 0;
    padding: 12px 17px;
    font-weight: 550;
}

.stTabs [aria-selected="true"] {
    color: #A9CBE5 !important;
    border-bottom: 2px solid #6D9FC7;
}

/* Expanders */

[data-testid="stExpander"] {
    background-color: #191F27;
    border: 1px solid #2B3541;
    border-radius: 7px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background-color: #191F27;
    border: 1px dashed #3A4857;
    border-radius: 7px;
    padding: 10px;
}

/* Dividers */

hr {
    border-color: #2B3541 !important;
}

/* Chat */

[data-testid="stChatMessage"] {
    background-color: #191F27;
    border: 1px solid #293440;
    border-radius: 8px;
    padding: 15px;
}

/* Chat input */

[data-testid="stChatInput"] {
    background-color: #191F27;
}

/* Status messages */

[data-testid="stAlert"] {
    border-radius: 7px;
}

/* Remove excessive top decoration */

header[data-testid="stHeader"] {
    background-color: #111418;
}

/* Footer */

.app-footer {
    color: #667484;
    font-size: 0.75rem;
    text-align: center;
    padding-top: 2rem;
    border-top: 1px solid #29313B;
    margin-top: 3rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CACHED PDF PROCESSING
# =========================================================

@st.cache_data(show_spinner=False)
def process_pdf_cached(pdf_bytes: bytes, filename: str):

    return process_pdf(
        pdf_bytes=pdf_bytes,
        filename=filename
    )


# =========================================================
# SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "processed_documents": [],
    "document_data": None,
    "chat_history": [],
    "summary_result": None,
    "methodology_result": None,
    "research_gap_result": None,
    "comparison_result": None,
    "processed_file_signature": None
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# APPLICATION HEADER
# =========================================================

st.markdown("""
<div class="app-eyebrow">ACADEMIC RESEARCH WORKSPACE</div>

<div class="app-title">Research Paper Analyzer</div>

<div class="app-description">
Upload, explore and analyze academic papers using
Retrieval-Augmented Generation.
</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## Research Workspace")

    st.caption("DOCUMENT MANAGEMENT")

    uploaded_files = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more academic PDF documents."
    )

    process_button = st.button(
        "Process Documents",
        use_container_width=True,
        type="primary"
    )

    if process_button:

        if not uploaded_files:

            st.warning("Please upload at least one PDF.")

        else:

            progress_bar = st.progress(0)
            status_text = st.empty()

            processed_documents = []

            try:

                for index, uploaded_file in enumerate(uploaded_files):

                    filename = uploaded_file.name

                    status_text.write(
                        f"Processing {filename} "
                        f"({index + 1}/{len(uploaded_files)})..."
                    )

                    pdf_bytes = uploaded_file.getvalue()

                    document = process_pdf_cached(
                        pdf_bytes,
                        filename
                    )

                    processed_documents.append(document)

                    progress_bar.progress(
                        (index + 1) / len(uploaded_files)
                    )

                combined_data = combine_documents(
                    processed_documents
                )

                st.session_state.processed_documents = (
                    processed_documents
                )

                st.session_state.document_data = combined_data

                st.session_state.chat_history = []
                st.session_state.summary_result = None
                st.session_state.methodology_result = None
                st.session_state.research_gap_result = None
                st.session_state.comparison_result = None

                st.session_state.processed_file_signature = tuple(
                    (
                        item.name,
                        len(item.getvalue())
                    )
                    for item in uploaded_files
                )

                status_text.success(
                    "Documents processed successfully."
                )

            except Exception as error:

                status_text.empty()

                st.error(
                    f"Processing failed: {error}"
                )

    st.divider()

    st.markdown("### Processed Documents")

    if st.session_state.processed_documents:

        for document in st.session_state.processed_documents:

            with st.container():

                st.markdown(
                    f"**{document['filename']}**"
                )

                st.caption(
                    f"{len(document['pages'])} pages Â· "
                    f"{len(document['chunks'])} chunks"
                )

    else:

        st.caption("No documents processed yet.")

    st.divider()

    st.caption("RAG ENGINE")

    st.markdown("""
    <div style="
        background:#1D2832;
        border:1px solid #354B5D;
        border-radius:6px;
        padding:12px;
    ">
        <div style="color:#9BBBD5;font-weight:600;font-size:0.85rem;">
            Hybrid Retrieval
        </div>
        <div style="color:#8999A9;font-size:0.75rem;margin-top:5px;">
            Semantic search Â· BM25 Â· Reranking
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div style='height:20px'></div>",
        unsafe_allow_html=True
    )

    st.caption("RESEARCH PAPER ANALYZER Â· LOCAL WORKSPACE")


# =========================================================
# MAIN WORKSPACE
# =========================================================

if st.session_state.document_data:

    document_data = st.session_state.document_data

    documents = document_data["documents"]

    st.markdown(
        '<div class="section-label">WORKSPACE OVERVIEW</div>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # DOCUMENT STATISTICS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Documents",
            len(documents)
        )

    with col2:

        st.metric(
            "Total Chunks",
            len(document_data["chunks"])
        )

    with col3:

        st.metric(
            "Embedding Dimensions",
            document_data["embeddings"].shape[1]
        )

    st.markdown(
        "<div style='height:18px'></div>",
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # WORKSPACE TABS
    # -----------------------------------------------------

    chat_tab, summary_tab, methodology_tab, gaps_tab, comparison_tab = (
        st.tabs([
            "Research Chat",
            "Paper Summary",
            "Methodology",
            "Research Gaps",
            "Paper Comparison"
        ])
    )

    # =====================================================
    # TAB 1 - RESEARCH CHAT
    # =====================================================

    with chat_tab:

        st.subheader("Ask Your Research Papers")

        st.caption(
            "Ask questions across your uploaded documents. "
            "Answers are generated using retrieved paper content."
        )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        question = st.chat_input(
            "Ask a research question..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating an answer..."
                ):

                    try:

                        result = ask_question(
                            question=question,
                            document_data=document_data,
                            top_k=5
                        )

                        st.markdown(result["answer"])

                        with st.expander("Retrieved Sources"):

                            for chunk in result["retrieved_chunks"]:

                                st.markdown(
                                    f"**{chunk['source']} Â· "
                                    f"Page {chunk['page_number']}**"
                                )

                                st.caption(
                                    f"Similarity score: "
                                    f"{chunk['similarity_score']:.3f}"
                                )

                                st.write(chunk["text"])

                                st.divider()

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["answer"]
                        })

                    except Exception as error:

                        st.error(
                            f"Question answering failed: {error}"
                        )

    # =====================================================
    # TAB 2 - PAPER SUMMARY
    # =====================================================

    with summary_tab:

        st.subheader("Research Paper Summarizer")

        st.caption(
            "Generate a structured summary of an individual research paper."
        )

        summary_document = st.selectbox(
            "Select a document",

            options=range(len(documents)),

            format_func=lambda index:
                documents[index]["filename"],

            key="summary_document_selector"
        )

        if st.button(
            "Generate Summary",
            key="generate_summary",
            type="primary"
        ):

            selected_paper = documents[summary_document]

            with st.spinner(
                "Analyzing the paper and generating its summary..."
            ):

                try:

                    st.session_state.summary_result = summarize_document(
                        selected_paper
                    )

                except Exception as error:

                    st.error(
                        f"Summary generation failed: {error}"
                    )

        if st.session_state.summary_result:

            summary = st.session_state.summary_result

            st.divider()

            render_report_viewer(
                filename=summary["filename"],
                report_text=summary["final_summary"],
                report_type="Research Paper Summary"
            )

            with st.expander("Intermediate Section Summaries"):

                for item in summary["section_summaries"]:

                    st.markdown(
                        f"**Section {item['section']}**"
                    )

                    st.write(item["summary"])

                    st.divider()

    # =====================================================
    # TAB 3 - METHODOLOGY
    # =====================================================

    with methodology_tab:

        st.subheader("Research Methodology Extractor")

        st.caption(
            "Explore research design, datasets, sampling, "
            "algorithms, tools and evaluation methods."
        )

        methodology_document = st.selectbox(
            "Select a document",

            options=range(len(documents)),

            format_func=lambda index:
                documents[index]["filename"],

            key="methodology_document_selector"
        )

        if st.button(
            "Extract Methodology",
            key="extract_methodology",
            type="primary"
        ):

            selected_paper = documents[methodology_document]

            with st.spinner(
                "Extracting research methodology..."
            ):

                try:

                    st.session_state.methodology_result = (
                        extract_methodology(selected_paper)
                    )

                except Exception as error:

                    st.error(
                        f"Methodology extraction failed: {error}"
                    )

        if st.session_state.methodology_result:

            methodology = st.session_state.methodology_result

            st.divider()

            render_report_viewer(
    filename=methodology["filename"],
    report_text=methodology["methodology_analysis"],
    report_type="Research Methodology Analysis"
)

            with st.expander("Intermediate Methodology Notes"):

                for item in methodology["methodology_notes"]:

                    st.markdown(
                        f"**Section {item['section']}**"
                    )

                    st.write(item["notes"])

                    st.divider()

    # =====================================================
    # TAB 4 - RESEARCH GAPS
    # =====================================================

    with gaps_tab:

        st.subheader("Research Gap Analyzer")

        st.caption(
            "Identify research gaps, author limitations, "
            "future directions and unanswered questions."
        )

        gap_document = st.selectbox(
            "Select a document",

            options=range(len(documents)),

            format_func=lambda index:
                documents[index]["filename"],

            key="gap_document_selector"
        )

        if st.button(
            "Analyze Research Gaps",
            key="analyze_gaps",
            type="primary"
        ):

            selected_paper = documents[gap_document]

            with st.spinner(
                "Analyzing research gaps and limitations..."
            ):

                try:

                    st.session_state.research_gap_result = (
                        analyze_research_gaps(selected_paper)
                    )

                except Exception as error:

                    st.error(
                        f"Research gap analysis failed: {error}"
                    )

        if st.session_state.research_gap_result:

            gap_analysis = st.session_state.research_gap_result

            st.divider()

            render_report_viewer(
                filename=gap_analysis["filename"],
                report_text=gap_analysis["gap_analysis"],
                report_type="Research Gap Analysis"
            )

            with st.expander("Intermediate Research Analysis Notes"):

                for item in gap_analysis["research_notes"]:

                    st.markdown(
                        f"**Section {item['section']}**"
                    )

                    st.write(item["notes"])

                    st.divider()

# =====================================================
    # TAB 5 - PAPER COMPARISON
    # =====================================================

    with comparison_tab:

        st.subheader("Multi-Paper Comparison")

        st.caption(
            "Compare objectives, methodologies, datasets, "
            "algorithms, findings and limitations."
        )

        selected_papers = st.multiselect(
            "Select papers to compare",

            options=range(len(documents)),

            format_func=lambda index:
                documents[index]["filename"],

            key="comparison_document_selector"
        )

        if st.button(
            "Compare Research Papers",
            key="compare_papers",
            type="primary"
        ):

            if len(selected_papers) < 2:

                st.warning(
                    "Select at least two research papers."
                )

            else:

                comparison_documents = [
                    documents[index]
                    for index in selected_papers
                ]

                with st.spinner(
                    "Comparing research papers..."
                ):

                    try:

                        st.session_state.comparison_result = (
                            compare_papers(comparison_documents)
                        )

                    except Exception as error:

                        st.error(
                            f"Paper comparison failed: {error}"
                        )

        if st.session_state.comparison_result:

            comparison = st.session_state.comparison_result

            st.divider()

            render_report_viewer(
                filename=", ".join(comparison["paper_names"]),
                report_text=comparison["comparison_analysis"],
                report_type="Comparative Research Analysis"
            )

            with st.expander("Individual Paper Analysis Notes"):

                for paper in comparison["paper_notes"]:

                    st.markdown(
                        f"### {paper['filename']}"
                    )

                    st.caption(
                        f"{paper['total_chunks']} chunks Â· "
                        f"{paper['total_batches']} batches"
                    )

                    for item in paper["section_notes"]:

                        st.markdown(
                            f"**Section {item['section']}**"
                        )

                        st.write(item["notes"])

                        st.divider()

                    st.divider()


# =========================================================
# EMPTY STATE
# =========================================================

else:

    st.markdown(
        '<div class="section-label">GETTING STARTED</div>',
        unsafe_allow_html=True
    )

    st.subheader("Your research workspace is ready.")

    st.markdown(
        "Upload academic papers from the sidebar and process "
        "them to begin exploring their contents."
    )

    st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### Research Exploration")

            st.write(
                "Ask questions, retrieve relevant passages, "
                "explore source pages and generate paper summaries."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### Structured Analysis")

            st.write(
                "Extract methodologies, identify research gaps "
                "and compare multiple academic documents."
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="app-footer">
    RESEARCH PAPER ANALYZER Â· AI-POWERED ACADEMIC RESEARCH WORKSPACE
</div>
""", unsafe_allow_html=True)

