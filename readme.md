# Multilingual Agentic RAG Assistant

A Databricks app for multilingual document question answering over PDFs. The application ingests uploaded PDF files, extracts text from native and scanned documents, builds an in-memory retrieval index, answers user questions with citations, and can translate responses into user-selected languages.

## Overview

This repository contains a Streamlit-based Databricks app focused on multilingual PDF retrieval-augmented generation.

Core capabilities:
* Upload PDF documents and build a temporary knowledge base
* Support both native-text PDFs and scanned/image-based PDFs
* Use a vision-capable model for scanned PDF extraction
* Detect document language and support multilingual interactions
* Generate answers grounded in retrieved document chunks
* Return citations and document diagnostics in the UI
* Produce document summaries and translated responses

## Repository structure

| Path | Purpose |
| --- | --- |
| `app.py` | Main Streamlit application entry point |
| `server.py` | Server bootstrap file |
| `app.yaml` | Databricks app deployment configuration |
| `requirements.txt` | Python dependencies |
| `langgraphrag/` | Core orchestration, ingestion, vector store, LLM client, and language utilities |
| `diagrams/` | Architecture and workflow visuals |
| `WORKFLOW_DIAGRAM.md` | Workflow documentation |

## Application flow

1. User uploads a PDF in the Streamlit UI.
2. The app extracts text using PyMuPDF and can use a vision model for scanned PDFs.
3. The document is chunked and embedded into an in-memory vector store.
4. A LangGraph workflow orchestrates retrieval and response generation.
5. The user chats with the document and receives grounded answers with citations.
6. Responses can be translated to the target output language.

## Technology stack

* Streamlit for the app UI
* LangGraph for workflow orchestration
* Databricks Model Serving endpoints for chat, embeddings, and vision
* PyMuPDF for PDF text extraction
* Optional OCR dependencies for fallback handling
* NumPy-based in-memory vector operations

## Prerequisites

Before running the app, configure access to:

* A Databricks workspace
* Databricks Model Serving chat endpoint
* Databricks embedding endpoint
* Databricks vision-capable endpoint for scanned PDFs

Default environment variables used by the app:

| Variable | Description | Default |
| --- | --- | --- |
| `CHAT_MODEL_ENDPOINT` | Chat/generation serving endpoint | `databricks-claude-sonnet-4-5` |
| `EMBED_MODEL_ENDPOINT` | Embedding serving endpoint | `databricks-gte-large-en` |
| `VISION_MODEL_ENDPOINT` | Vision extraction serving endpoint | `databricks-claude-sonnet-4-5` |
| `DATABRICKS_HOST` | Workspace URL for local execution | none |
| `DATABRICKS_TOKEN` | Personal access token for local execution | none |

## Local development

1. Install dependencies from `requirements.txt`.
2. Export Databricks authentication environment variables.
3. Start the Streamlit app.

Typical local workflow:
* Install Python packages from `requirements.txt`
* Set `DATABRICKS_HOST`
* Set `DATABRICKS_TOKEN`
* Run the Streamlit app using `app.py`

## Databricks app deployment

This repository is structured for Databricks Apps deployment using `app.yaml`.

Deployment steps:
* Upload or sync the repository into the Databricks workspace
* Create or redeploy the app from the workspace folder
* Configure model endpoint environment variables if needed
* Launch the app and validate PDF ingestion and chat flows

## Notes and limitations

* The current vector store is in-memory and scoped to the active app session.
* For production-grade persistence, replace the in-memory store with a managed vector database or Databricks-native persistent retrieval layer.
* Scanned PDF extraction quality depends on the selected vision model and document quality.
* Large documents may increase latency and model inference cost.

## Suggested next enhancements

* Persist document chunks and embeddings in Unity Catalog-backed storage
* Add evaluation and monitoring for answer quality
* Add authentication-aware user session isolation
* Introduce conversation history persistence and audit logging
* Replace session-local retrieval with production vector search

## License

Internal project repository unless a separate license is added.
