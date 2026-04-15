# Translation with RAG Agent (Multilingual) — Workflow Diagram

---

## 1. Architecture Diagram — Agents, Process & Tech Stack

### Ingestion-Time Pipeline

```mermaid
flowchart LR
    subgraph INGEST["📄 INGESTION TIME — Build Knowledge Base"]
        direction LR
        A["<b>PDF Upload</b><br/>─────────────<br/>📦 Agent: Streamlit UI<br/>🔧 Tech: Streamlit<br/>file_uploader widget"]
        --> B["<b>Extract Text Data</b><br/>─────────────<br/>📦 Agent: PDF Extractor<br/>🔧 Tech: PyMuPDF / pypdf<br/>+ Claude Vision fallback<br/>for scanned docs"]
        --> C["<b>Chunking</b><br/>─────────────<br/>📦 Agent: Text Splitter<br/>🔧 Tech: Custom chunker<br/>size=1200, overlap=150"]
        --> D["<b>Detect Language</b><br/>─────────────<br/>📦 Agent: i18n Module<br/>🔧 Tech: langdetect<br/>ISO 639 codes"]
        --> E["<b>Translate to EN</b><br/>─────────────<br/>📦 Agent: Translation LLM<br/>🔧 Tech: Claude Sonnet 4.5<br/>via Databricks Serving"]
        --> F["<b>Generate Embeddings</b><br/>─────────────<br/>📦 Agent: Embedding Client<br/>🔧 Tech: databricks-gte-large-en<br/>batch_size=64"]
        --> G["<b>InMemory VectorStore</b><br/>─────────────<br/>📦 Agent: Vector Store<br/>🔧 Tech: NumPy<br/>L2-normalized cosine sim"]
    end

    style A fill:#E60012,color:#fff,stroke:#c50010
    style B fill:#E60012,color:#fff,stroke:#c50010
    style C fill:#E60012,color:#fff,stroke:#c50010
    style D fill:#E60012,color:#fff,stroke:#c50010
    style E fill:#E60012,color:#fff,stroke:#c50010
    style F fill:#E60012,color:#fff,stroke:#c50010
    style G fill:#E60012,color:#fff,stroke:#c50010
```

### Query-Time LangGraph Agent Pipeline

```mermaid
flowchart LR
    subgraph QUERY["💬 QUERY TIME — LangGraph StateGraph Agent"]
        direction LR
        H["<b>Preprocess</b><br/>─────────────<br/>📦 Node: preprocess<br/>🔧 Tech: langdetect +<br/>Claude Sonnet 4.5<br/>─────────────<br/>1. Detect input lang<br/>2. Translate query → EN"]
        --> I["<b>Retrieve</b><br/>─────────────<br/>📦 Node: retrieve<br/>🔧 Tech: gte-large-en +<br/>NumPy VectorStore<br/>─────────────<br/>• Embed EN query<br/>• Top-6 cosine search"]
        --> J["<b>Answer / Response</b><br/>─────────────<br/>📦 Node: answer<br/>🔧 Tech: Claude Sonnet 4.5<br/>via Databricks Serving<br/>─────────────<br/>• Grounded generation<br/>• Citations [pX-cY]"]
        --> K["<b>Translate Answer</b><br/>─────────────<br/>📦 Node: translateanswer<br/>🔧 Tech: Claude Sonnet 4.5<br/>─────────────<br/>• To user output lang<br/>• Preserve citations"]
    end

    style H fill:#E60012,color:#fff,stroke:#c50010
    style I fill:#E60012,color:#fff,stroke:#c50010
    style J fill:#E60012,color:#fff,stroke:#c50010
    style K fill:#E60012,color:#fff,stroke:#c50010
```

### Report-Time LangGraph Agent Pipeline

```mermaid
flowchart LR
    subgraph REPORT["📊 REPORT PATH — LangGraph StateGraph Agent"]
        direction LR
        L["<b>Make Report</b><br/>─────────────<br/>📦 Node: makereport<br/>🔧 Tech: Claude Sonnet 4.5<br/>─────────────<br/>• Summarize last 20 msgs<br/>• Executive Summary<br/>• Key Findings<br/>• Recommendations"]
        --> M["<b>Translate Report</b><br/>─────────────<br/>📦 Node: translatereport<br/>🔧 Tech: Claude Sonnet 4.5<br/>─────────────<br/>• Multi-lang output<br/>• Preserve [pX-cY] cites<br/>• PDF download ready"]
    end

    style L fill:#E60012,color:#fff,stroke:#c50010
    style M fill:#E60012,color:#fff,stroke:#c50010
```

### Full End-to-End Flow with Router

```mermaid
flowchart TB
    USER(("👤 User<br/>Streamlit UI"))

    subgraph INGEST_PHASE["INGESTION TIME"]
        direction LR
        A1[PDF Upload] --> A2[Extract Text<br/>PyMuPDF / Vision] --> A3[Chunk<br/>1200 / 150] --> A4[Detect Lang<br/>langdetect] --> A5[Translate → EN<br/>Claude Sonnet] --> A6[Embed<br/>gte-large-en] --> A7[(VectorStore<br/>NumPy)]
    end

    subgraph QUERY_PHASE["QUERY TIME — LangGraph Agent"]
        direction TB
        ROUTER{{"🔀 Router<br/>makereport?"}}

        subgraph CHAT["Chat Path"]
            direction LR
            N1["preprocess<br/>─────<br/>langdetect<br/>Claude Sonnet"] --> N2["retrieve<br/>─────<br/>gte-large-en<br/>NumPy cosine"] --> N3["answer<br/>─────<br/>Claude Sonnet<br/>RAG grounding"] --> N4["translateanswer<br/>─────<br/>Claude Sonnet<br/>50+ langs"]
        end

        subgraph RPT["Report Path"]
            direction LR
            N5["makereport<br/>─────<br/>Claude Sonnet<br/>Structured report"] --> N6["translatereport<br/>─────<br/>Claude Sonnet<br/>Multi-lang PDF"]
        end

        ROUTER -->|"makereport = false"| N1
        ROUTER -->|"makereport = true"| N5
    end

    USER -->|Upload PDF| A1
    USER -->|Ask Question| ROUTER
    A7 -.->|Vector Search| N2
    N4 -->|"Chat Response + Citations"| USER
    N6 -->|"Multilingual Report"| USER

    style A1 fill:#E60012,color:#fff,stroke:#c50010
    style A2 fill:#E60012,color:#fff,stroke:#c50010
    style A3 fill:#E60012,color:#fff,stroke:#c50010
    style A4 fill:#E60012,color:#fff,stroke:#c50010
    style A5 fill:#E60012,color:#fff,stroke:#c50010
    style A6 fill:#E60012,color:#fff,stroke:#c50010
    style A7 fill:#E60012,color:#fff,stroke:#c50010
    style N1 fill:#E60012,color:#fff,stroke:#c50010
    style N2 fill:#E60012,color:#fff,stroke:#c50010
    style N3 fill:#E60012,color:#fff,stroke:#c50010
    style N4 fill:#E60012,color:#fff,stroke:#c50010
    style N5 fill:#E60012,color:#fff,stroke:#c50010
    style N6 fill:#E60012,color:#fff,stroke:#c50010
    style ROUTER fill:#8B0000,color:#fff,stroke:#660000
    style USER fill:#1B3A4B,color:#fff,stroke:#0d1f2d
```

---

### Agent & Node Inventory

| # | Agent / Node | Phase | Module | Role | Tech Stack |
|---|---|---|---|---|---|
| 1 | **Streamlit UI** | Entry | `app.py` | PDF upload, chat input, language selection, report trigger | Streamlit, Python |
| 2 | **PDF Extractor** | Ingestion | `pdfingest.py` | Extract text from PDF pages | PyMuPDF (fitz), pypdf, pdf2image |
| 3 | **Vision Extractor** | Ingestion | `pdfingest.py` + `llmclient.py` | OCR fallback for scanned PDFs (< 100 chars/page) | Claude Sonnet 4.5 Vision, base64 PNG |
| 4 | **Text Splitter** | Ingestion | `pdfingest.py` | Split pages into overlapping chunks | Custom Python (size=1200, overlap=150) |
| 5 | **Language Detector** | Ingestion + Query | `i18n.py` | Detect language of text (ISO 639 codes) | langdetect library |
| 6 | **Translation Agent** | Ingestion + Query | `llmclient.py` | Translate non-English text to/from English | Claude Sonnet 4.5 via Databricks Serving |
| 7 | **Embedding Agent** | Ingestion + Query | `llmclient.py` | Generate vector embeddings for chunks and queries | databricks-gte-large-en (batch=64) |
| 8 | **Vector Store** | Ingestion + Query | `vectorstore.py` | Store and search embeddings via cosine similarity | NumPy (L2-normalized matrix) |
| 9 | **Router** | Query | `graphbuild.py` | Conditional edge: chat vs report path | LangGraph conditional_edges |
| 10 | **preprocess** node | Query (Chat) | `graphbuild.py` | Detect input lang + translate query to English | langdetect + Claude Sonnet 4.5 |
| 11 | **retrieve** node | Query (Chat) | `graphbuild.py` | Embed query + top-6 vector search | gte-large-en + NumPy cosine |
| 12 | **answer** node | Query (Chat) | `graphbuild.py` | RAG grounded answer with [pX-cY] citations | Claude Sonnet 4.5 |
| 13 | **translateanswer** node | Query (Chat) | `graphbuild.py` | Translate English answer to user's output language | Claude Sonnet 4.5 |
| 14 | **makereport** node | Query (Report) | `graphbuild.py` | Generate structured report from conversation history | Claude Sonnet 4.5 |
| 15 | **translatereport** node | Query (Report) | `graphbuild.py` | Translate report into multiple target languages | Claude Sonnet 4.5 |
| 16 | **summarize_document** | Post-Ingest | `pdfingest.py` | Structured document summary (title, about, key points) | Claude Sonnet 4.5 |
| 17 | **Checkpointer** | Query | `graphbuild.py` | Multi-turn conversation memory | SQLite (`/tmp/langgraphrag.sqlite`) |

### Tech Stack Summary

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | Streamlit | Web UI, file upload, chat, language selector |
| **Orchestration** | LangGraph (StateGraph) | Agent node graph, conditional routing, state management |
| **LLM (Chat)** | Claude Sonnet 4.5 via Databricks Model Serving | Translation, answering, report generation |
| **LLM (Vision)** | Claude Sonnet 4.5 (multimodal) | Scanned PDF OCR fallback |
| **Embeddings** | databricks-gte-large-en | Chunk and query vectorization |
| **Vector Search** | NumPy (in-memory) | L2-normalized cosine similarity, top-k retrieval |
| **PDF Parsing** | PyMuPDF (fitz), pypdf, pdf2image, pytesseract | Multi-strategy text extraction |
| **Language Detection** | langdetect | ISO 639 code detection |
| **Memory** | SQLite (LangGraph SqliteSaver) | Multi-turn conversation checkpointing |
| **Client SDK** | Databricks SDK (WorkspaceClient) | OpenAI-compatible API for model serving |
| **Cloud** | AWS (Databricks on AWS) | Infrastructure and model endpoints |

---

## 2. High-Level Architecture

```mermaid
graph TB
    subgraph "Streamlit UI (app.py)"
        A[User] -->|Upload PDF| B[PDF Upload Widget]
        A -->|Ask Question| C[Chat Input]
        A -->|Request Report| D[Report Button]
        A -->|Select Language| E[Language Selector<br/>50+ languages]
    end

    subgraph "PDF Ingestion Pipeline (pdfingest.py)"
        B --> F[Extract Pages]
        F --> G[Detect Language per Page<br/>i18n.detectlang]
        G --> H[Translate non-English → English<br/>LLM Translation]
        H --> I[Chunk Text<br/>size=1200, overlap=150]
        I --> J[Generate Embeddings<br/>databricks-gte-large-en]
        J --> K[(InMemoryVectorStore<br/>numpy cosine similarity)]
    end

    subgraph "LangGraph Agent (graphbuild.py)"
        C --> L{Router:<br/>makereport?}
        D --> L

        L -->|Chat Path| M[Preprocess Node]
        M --> N[Retrieve Node]
        N --> O[Answer Node]
        O --> P[TranslateAnswer Node]

        L -->|Report Path| Q[MakeReport Node]
        Q --> R[TranslateReport Node]
    end

    subgraph "Databricks Model Serving (llmclient.py)"
        S[Chat Model<br/>databricks-claude-sonnet-4-5]
        T[Embedding Model<br/>databricks-gte-large-en]
        U[Vision Model<br/>databricks-claude-sonnet-4-5]
    end

    K -.->|Vector Search| N
    M -.->|Translation| S
    O -.->|RAG Answer| S
    P -.->|Translation| S
    Q -.->|Report Gen| S
    R -.->|Translation| S
    J -.->|Embed| T
    N -.->|Embed Query| T
    F -.->|Scanned PDF Fallback| U

    P --> V[Chat Response<br/>with Citations]
    R --> W[Multilingual Reports<br/>PDF Download]
    V --> A
    W --> A
```

---

## 3. LangGraph State Machine (Core Agent Flow)

```mermaid
stateDiagram-v2
    [*] --> Router

    state Router <<choice>>
    Router --> Preprocess : makereport = false (Chat)
    Router --> MakeReport : makereport = true (Report)

    state "Chat Path" as ChatPath {
        Preprocess --> Retrieve
        Retrieve --> Answer
        Answer --> TranslateAnswer
    }

    state "Report Path" as ReportPath {
        MakeReport --> TranslateReport
    }

    TranslateAnswer --> [*]
    TranslateReport --> [*]

    note right of Preprocess
        1. Extract last user message
        2. Detect input language (langdetect)
        3. If non-English → translate to English via LLM
        Output: inputlang, queryen
    end note

    note right of Retrieve
        1. Embed English query (databricks-gte-large-en)
        2. Cosine similarity search in VectorStore (top-6)
        3. Return chunks with page/score metadata
        Output: retrieved[], citations[]
    end note

    note right of Answer
        1. Build context from retrieved chunks with [pX-cY] tags
        2. System prompt: answer ONLY from PDF context
        3. LLM generates grounded answer in English
        Output: answeren
    end note

    note right of TranslateAnswer
        1. If outlang = "en" → pass through
        2. Else → translate answeren to target language
        3. Preserve citations [pX-cY] during translation
        Output: assistantmsg, messages[]
    end note

    note right of MakeReport
        1. Summarize last 20 conversation messages
        2. Generate structured report (Executive Summary,
           Key Findings, Open Questions, Recommendations)
        Output: reporten
    end note

    note right of TranslateReport
        1. For each target language code in reportlangcodes
        2. Translate English report, preserving citations
        Output: reports{lang_code: text}
    end note
```

---

## 4. PDF Ingestion Pipeline (Detailed)

```mermaid
flowchart TD
    A[PDF Upload<br/>bytes + filename] --> B{PyMuPDF<br/>available?}

    B -->|Yes| C[PyMuPDF Extraction<br/>fitz.open → page.get_text]
    B -->|No| D{pypdf<br/>available?}
    D -->|Yes| E[pypdf Extraction<br/>PdfReader → extract_text]
    D -->|No| F[Error: No PDF reader]

    C --> G{Text < 100 chars<br/>per page?}
    G -->|Yes + Vision Model| H[Vision Model Fallback<br/>Render page → image<br/>→ Claude vision_chat]
    G -->|No| I[Text OK]
    H --> I

    E --> I

    I --> J[Detect Language per Page<br/>langdetect library]
    J --> K{Language = English?}
    K -->|Yes| L[Use original text]
    K -->|No| M[Translate to English via LLM<br/>Store both: text + texten]
    L --> N[Chunk Text]
    M --> N

    N --> O[Overlapping Chunks<br/>size=1200, overlap=150<br/>Each chunk: chunkid, page, text, texten, source]

    O --> P[Batch Embed Chunks<br/>databricks-gte-large-en<br/>batch_size=64]

    P --> Q[InMemoryVectorStore<br/>numpy L2-normalized matrix<br/>Cosine similarity search]

    Q --> R[Knowledge Base Ready<br/>Metadata: pages, chunks, detected_lang]

    style H fill:#fff3cd,stroke:#ffc107
    style M fill:#d1ecf1,stroke:#0dcaf0
    style Q fill:#d4edda,stroke:#28a745
```

---

## 5. Graph State Schema

```mermaid
classDiagram
    class State {
        +List~Dict~ messages          ▸ Conversation history (append-only)
        +str outlang                   ▸ Target output language code
        +bool makereport               ▸ Trigger report generation
        +List~str~ reportlangcodes     ▸ Languages for report translation
        ---
        +str inputlang                 ▸ Detected input language
        +str queryen                   ▸ User query translated to English
        +List~Dict~ retrieved          ▸ Retrieved chunks from VectorStore
        +str answeren                  ▸ English answer from LLM
        +str assistantmsg              ▸ Final translated answer
        +List~Dict~ citations          ▸ Source citations (chunkid, page, score)
        ---
        +str reporten                  ▸ English report
        +Dict~str,str~ reports         ▸ Translated reports by lang code
    }
```

---

## 6. Module Dependency Map

```mermaid
graph LR
    subgraph "Entry Point"
        APP[app.py<br/>Streamlit UI]
    end

    subgraph "langgraphrag/"
        GB[graphbuild.py<br/>LangGraph StateGraph]
        LLM[llmclient.py<br/>DbxModelClient]
        PDF[pdfingest.py<br/>PDF extraction + chunking]
        VS[vectorstore.py<br/>InMemoryVectorStore]
        I18N[i18n.py<br/>Language detection]
    end

    subgraph "External Services"
        DM[Databricks Model Serving<br/>Chat / Embed / Vision]
        SC[SQLite Checkpointer<br/>/tmp/langgraphrag.sqlite]
    end

    APP --> GB
    APP --> PDF
    APP --> VS
    APP --> LLM
    APP --> I18N

    GB --> I18N
    GB --> LLM
    PDF --> I18N
    PDF --> LLM

    LLM --> DM
    GB --> SC

    style APP fill:#E60012,color:#fff,stroke:#c50010
    style DM fill:#1B3A4B,color:#fff
```

---

## 7. Supported Languages

The system supports **50+ languages** via the `i18n.py` module, including:

| Region | Languages |
| --- | --- |
| East Asia | Chinese (zh), Japanese (ja), Korean (ko), Vietnamese (vi), Thai (th), Burmese (my) |
| South Asia | Hindi (hi), Bengali (bn), Urdu (ur), Tamil (ta), Telugu (te), Marathi (mr), Gujarati (gu), Kannada (kn), Malayalam (ml), Punjabi (pa) |
| Europe | Spanish (es), French (fr), German (de), Portuguese (pt), Russian (ru), Italian (it), Dutch (nl), Polish (pl), Swedish (sv), etc. |
| Africa | Swahili (sw), Amharic (am), Yoruba (yo), Igbo (ig), Zulu (zu), Afrikaans (af), Hausa (ha) |
| Middle East | Arabic (ar), Persian (fa), Hebrew (he), Turkish (tr) |
| Southeast Asia | Indonesian (id), Malay (ms), Javanese (jv), Tagalog (tl) |

---

## 8. Key Design Decisions

| Decision | Implementation |
| --- | --- |
| All RAG in English | Queries translated to English before retrieval; answers translated back to target language |
| Vision fallback for scanned PDFs | Pages with < 100 chars of text automatically sent to Claude vision model |
| In-memory vector store | numpy cosine similarity; no external DB dependency for demo/app use |
| Multi-turn memory | SQLite-backed LangGraph checkpointer at `/tmp/langgraphrag.sqlite` |
| Conditional graph routing | Single LangGraph with chat path and report path, chosen at START |
