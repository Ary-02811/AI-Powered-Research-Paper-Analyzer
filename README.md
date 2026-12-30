# AI-Powered Research Paper Analyzer Using RAG

An intelligent research document analysis application built using **Retrieval-Augmented Generation (RAG)**. The system allows users to upload PDF documents, ask questions about their content, and generate structured academic analysis using Google's Gemini API.

## Overview

Reading and analyzing lengthy research papers can be time-consuming. This project aims to simplify the process by combining semantic search, keyword retrieval, and Large Language Models (LLMs).

Users can upload PDF documents and interact with their contents through a conversational interface. The application retrieves relevant document sections before generating responses, helping keep answers grounded in the uploaded material.

## Features

- **PDF Processing:** Extracts text from uploaded PDF documents, with OCR support for scanned pages.
- **Intelligent Chunking:** Divides documents into smaller sections while retaining page information.
- **Semantic Search:** Uses Sentence Transformers to generate document embeddings.
- **Hybrid Retrieval:** Combines vector similarity search and BM25 keyword retrieval.
- **Query Expansion:** Expands user queries to improve retrieval coverage.
- **Reciprocal Rank Fusion:** Combines results from different retrieval methods.
- **Intent-Aware Reranking:** Reorders retrieved passages according to the user's query intent.
- **Research Chat:** Ask questions and receive context-based answers about uploaded documents.
- **Paper Summarization:** Generates structured summaries of uploaded documents.
- **Methodology Extraction:** Identifies and explains research methodologies, datasets, techniques, and evaluation methods where documented.
- **Research Gap Analysis:** Identifies explicitly stated research gaps while avoiding unsupported assumptions.
- **Multi-Paper Comparison:** Compares multiple uploaded documents across relevant aspects.
- **Document Caching:** Reuses previously processed documents to reduce unnecessary processing.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Google Gemini |
| RAG Framework | LangChain |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Similarity | NumPy |
| Keyword Retrieval | BM25 |
| PDF Extraction | PyMuPDF |
| OCR | Tesseract OCR |
| Environment Management | python-dotenv |

## Project Structure

```text
Research-Paper-Analyzer/
│
├── app/
│   ├── main.py
│   ├── rag_pipeline.py
│   │
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   ├── text_chunker.py
│   │   └── document_cache.py
│   │
│   ├── retrieval/
│   │   ├── embedding_model.py
│   │   ├── vector_search.py
│   │   ├── context_builder.py
│   │   ├── query_expansion.py
│   │   └── reranker.py
│   │
│   ├── llm/
│   │   └── gemini_client.py
│   │
│   ├── analysis/
│   │   ├── paper_analyzer.py
│   │   ├── methodology_extractor.py
│   │   ├── research_gap_analyzer.py
│   │   └── multi_paper_comparator.py
│   │
│   └── ui/
│       └── report_viewer.py
│
├── data/
│   ├── uploads/
│   ├── vectorstore/
│   └── processed_cache/
│
├── .streamlit/
│   └── config.toml
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a virtual environment

Python 3.11 is recommended.

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Obtain an API key through [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your actual `.env` file or API key to GitHub.

### 5. Install Tesseract OCR

Install Tesseract OCR separately because it is a system-level dependency.

Official repository: [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)

Make sure the application can locate the Tesseract executable. If necessary, configure its installation path in the PDF loader.

### 6. Run the application

From the project root directory, execute:

```bash
python -m streamlit run app/main.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

## How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Upload:** The user uploads one or more PDF documents.
2. **Text Extraction:** Text is extracted from the documents, using OCR where required.
3. **Text Chunking:** Extracted content is divided into smaller, manageable chunks.
4. **Embedding Generation:** Sentence Transformers converts chunks into numerical vector representations.
5. **Hybrid Retrieval:** Semantic similarity and BM25 keyword search retrieve relevant passages.
6. **Reranking:** Retrieved passages are reordered based on query intent.
7. **Context Construction:** Relevant passages are combined into context for the language model.
8. **Response Generation:** Gemini generates an answer using the retrieved document context.

## Limitations

- Answer quality depends on the quality and completeness of the uploaded documents.
- OCR accuracy may vary depending on scanned document quality.
- Responses generated by an LLM should be verified against the original source material.
- The application requires a valid Gemini API key and internet connectivity for LLM responses.
- Large documents may require additional processing time and memory.

## Future Improvements

- Improved citation and source-reference visualization.
- More advanced document comparison.
- Support for additional document formats.
- Improved retrieval evaluation and benchmarking.
- Deployment with secure API-key management.

## Author

Developed as an academic and portfolio project exploring Retrieval-Augmented Generation, Natural Language Processing, semantic retrieval, and Large Language Models.