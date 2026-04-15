import os
import uuid
import time
import streamlit as st

from langgraphrag.graphbuild import buildgraph
from langgraphrag.pdfingest import ingestpdf, summarize_document
from langgraphrag.vectorstore import InMemoryVectorStore
from langgraphrag.llmclient import DbxModelClient
from langgraphrag.i18n import LANGUAGES, normalize_lang_choice

# Check PDF extraction capabilities
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    from pdf2image import convert_from_bytes
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

APP_TITLE = "Multilingual Agentic PDF RAG Assistant"
TAKEDA_RED = "#E60012"

st.set_page_config(page_title=APP_TITLE, layout="wide")

# PDF extraction capabilities are checked silently
# PyMuPDF handles most PDFs including scanned ones automatically

# Custom CSS for styling
st.markdown(f"""
<style>
    .header-bar {{
        background-color: {TAKEDA_RED};
        color: white;
        padding: 15px 20px;
        border-radius: 5px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}
    .header-title {{
        font-size: 24px;
        font-weight: bold;
        margin: 0;
    }}
    .header-info {{
        font-size: 14px;
        margin: 0 10px;
    }}
    .stButton>button {{
        background-color: {TAKEDA_RED};
        color: white;
        border: none;
    }}
    .stButton>button:hover {{
        background-color: #c50010;
        color: white;
    }}
    .source-section {{
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 5px;
        height: 600px;
        overflow-y: auto;
    }}
    .tools-section {{
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 5px;
        height: 600px;
        overflow-y: auto;
    }}
    .chat-section {{
        height: 600px;
        overflow-y: auto;
        padding: 10px;
        border: 1px solid #ddd;
        border-radius: 5px;
    }}
    .citation-item {{
        background-color: #fff;
        padding: 8px;
        margin: 5px 0;
        border-left: 3px solid {TAKEDA_RED};
        border-radius: 3px;
    }}
    .upload-box {{
        border: 2px dashed #ddd;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        background-color: #f8f9fa;
    }}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Session initialization
# -----------------------------
if "threadid" not in st.session_state:
    st.session_state.threadid = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "kb" not in st.session_state:
    st.session_state.kb = None

if "pdfmeta" not in st.session_state:
    st.session_state.pdfmeta = None

if "reportcache" not in st.session_state:
    st.session_state.reportcache = {}

if "citations" not in st.session_state:
    st.session_state.citations = []

if "chatmodel" not in st.session_state:
    st.session_state.chatmodel = os.getenv("CHAT_MODEL_ENDPOINT", "databricks-claude-sonnet-4-5")

if "embedmodel" not in st.session_state:
    st.session_state.embedmodel = os.getenv("EMBED_MODEL_ENDPOINT", "databricks-gte-large-en")

if "visionmodel" not in st.session_state:
    st.session_state.visionmodel = os.getenv("VISION_MODEL_ENDPOINT", "databricks-claude-sonnet-4-5")

if "outlang" not in st.session_state:
    st.session_state.outlang = "English (en)"

# Initialize LLM client + graph (cached per session)
@st.cache_resource
def getclientandgraph(chatendpoint: str, embedendpoint: str, visionendpoint: str):
    client = DbxModelClient(chatmodel=chatendpoint, embedmodel=embedendpoint, visionmodel=visionendpoint)
    graph = buildgraph(client)
    return client, graph

# Wrap client initialization in try-except to prevent startup crashes
try:
    client, graph = getclientandgraph(st.session_state.chatmodel, st.session_state.embedmodel, st.session_state.visionmodel)
except Exception as e:
    st.error(f"⚠️ **Error initializing Databricks client**: {str(e)}")
    st.info("**Possible causes:**\n* Missing or invalid Databricks credentials\n* Model endpoints not accessible\n* Network connectivity issues")
    st.stop()

# -----------------------------
# Header Bar
# -----------------------------
header_col1, header_col2, header_col3 = st.columns([3, 3, 2])

with header_col1:
    st.markdown(f"<div style='color:{TAKEDA_RED};font-size:28px;font-weight:bold;'>{APP_TITLE}</div>", unsafe_allow_html=True)

with header_col2:
    if st.session_state.pdfmeta:
        doc_name = st.session_state.pdfmeta.get("name", "N/A")
        status = "Ready" if st.session_state.kb else "Not Ready"
        status_color = "green" if st.session_state.kb else "orange"
        st.markdown(f"**Document:** {doc_name[:20]}... | <span style='color:{status_color};'>**Status:** {status}</span>", unsafe_allow_html=True)
    else:
        st.markdown("**Document:** None | **Status:** Not Ready")

with header_col3:
    pass  # Empty for now

st.divider()

# -----------------------------
# Three Column Layout
# -----------------------------
left_col, center_col, right_col = st.columns([1, 2, 1])

# -----------------------------
# LEFT COLUMN: Sources
# -----------------------------
with left_col:
    st.markdown(f"<div style='color:{TAKEDA_RED};font-size:18px;font-weight:bold;margin-bottom:10px;'>📚 Sources</div>", unsafe_allow_html=True)
    
    with st.container():
        st.markdown("##### Document Info")
        if st.session_state.pdfmeta:
            meta = st.session_state.pdfmeta
            st.markdown(f"""
            * **Name:** {meta.get('name', 'N/A')}
            * **Language:** {meta.get('detectedlang', 'N/A')}
            * **Pages:** {meta.get('pages', 0)}
            * **Chunks:** {meta.get('chunks', 0)}
            """)
            
            # Add diagnostic button
            if st.button("🔍 Check KB Status", use_container_width=True):
                if st.session_state.kb and st.session_state.kb._chunks:
                    chunks = st.session_state.kb._chunks
                    non_empty = sum(1 for c in chunks if c.get("texten", "").strip() or c.get("text", "").strip())
                    total_chars = sum(len(c.get("texten", "") or c.get("text", "")) for c in chunks)
                    
                    # Check embeddings
                    has_embeddings = st.session_state.kb._mat is not None
                    embedding_shape = st.session_state.kb._mat.shape if has_embeddings else "None"
                    
                    st.info(f"""
                    **KB Diagnostics:**
                    * Total chunks: {len(chunks)}
                    * Non-empty chunks: {non_empty}
                    * Total characters: {total_chars:,}
                    * Average chars/chunk: {total_chars // max(non_empty, 1)}
                    * Embeddings: {embedding_shape}
                    * PyMuPDF: {PYMUPDF_AVAILABLE}
                    * OCR (Tesseract): {OCR_AVAILABLE}
                    """)
                    
                    # Show sample of first 3 chunks
                    if non_empty > 0:
                        st.markdown("**Sample Chunks:**")
                        shown = 0
                        for i, c in enumerate(chunks):
                            text = c.get("texten", "").strip() or c.get("text", "").strip()
                            if text and shown < 3:
                                st.text_area(
                                    f"Chunk {i} (Page {c.get('page', '?')}):", 
                                    text[:300] + ("..." if len(text) > 300 else ""),
                                    height=100,
                                    key=f"chunk_sample_{i}"
                                )
                                shown += 1
                    else:
                        st.error("❌ All chunks are EMPTY! OCR did not extract any text.")
                else:
                    st.warning("Knowledge base is empty or not initialized")
        else:
            st.info("No document loaded")
        
        st.divider()
        
        st.markdown("##### Upload & Build")
        uploaded = st.file_uploader("Choose PDF", type=["pdf"], label_visibility="collapsed", key="pdf_upload")
        
        # Vision-based extraction for scanned PDFs
        use_vision = st.checkbox(
            "📄 Enable this if it's a scanned PDF", 
            value=True, 
            help="Use AI vision model to extract text from scanned documents, forms, and image-based PDFs"
        )
        
        force_ocr = False  # Disabled legacy OCR
        
        if st.button("🔨 Build KB", type="primary", disabled=(uploaded is None), use_container_width=True):
            if uploaded is None:
                st.warning("Upload a PDF first.")
            else:
                # Create a log container
                log_container = st.empty()
                
                mode_text = "VISION AI" if use_vision else ("TESSERACT OCR" if force_ocr else "AUTO")
                with st.spinner(f"Processing PDF... (Mode: {mode_text})"):
                    # Capture logs
                    import sys
                    from io import StringIO
                    
                    old_stdout = sys.stdout
                    sys.stdout = log_buffer = StringIO()
                    
                    try:
                        pdfbytes = uploaded.getvalue()
                        doc = ingestpdf(
                            pdfbytes=pdfbytes,
                            filename=uploaded.name,
                            llm=client,
                            maxpages=int(os.getenv("MAX_PDF_PAGES", "200")),
                            chunksize=int(os.getenv("CHUNK_SIZE_CHARS", "1200")),
                            chunkoverlap=int(os.getenv("CHUNK_OVERLAP_CHARS", "150")),
                            force_ocr=force_ocr,
                            use_vision=use_vision,
                        )
                    finally:
                        sys.stdout = old_stdout
                        log_output = log_buffer.getvalue()
                    
                    # Show logs in expander
                    if log_output:
                        with st.expander("📋 Processing Logs (click to expand)", expanded=False):
                            st.code(log_output, language="text")
                    
                    kb = InMemoryVectorStore()
                    kb.add(doc["chunks"], vectors=doc["embeddings"])
                    st.session_state.kb = kb
                    st.session_state.pdfmeta = {
                        "name": uploaded.name,
                        "detectedlang": doc["detectedlang"],
                        "pages": doc["pages"],
                        "chunks": len(doc["chunks"]),
                    }
                    st.session_state.messages = []
                    st.session_state.reportcache = {}
                    st.session_state.citations = []
                    
                    # Debug: Check if chunks have content
                    non_empty_chunks = sum(1 for c in doc["chunks"] if c.get("texten", "").strip() or c.get("text", "").strip())
                    total_chars = sum(len(c.get("texten", "") or c.get("text", "")) for c in doc["chunks"])
                    
                    if non_empty_chunks == 0:
                        st.error(f"⚠️ **Warning**: All {len(doc['chunks'])} chunks are empty! This PDF appears to be scanned and OCR is not working.")
                        st.info("**Possible solutions:**\n1. Ensure the app is deployed with the custom Docker image\n2. Check that Tesseract OCR is installed\n3. Try a text-based PDF instead")
                    elif total_chars < 500:
                        st.warning(f"⚠️ **Warning**: Very little text extracted ({total_chars} characters from {non_empty_chunks} chunks). Results may be limited.")
                    else:
                        st.success(f"✅ KB Ready! Extracted {total_chars:,} characters from {non_empty_chunks} chunks across {doc['pages']} pages.")
                

                    
                    # ---- NEW: Generate PDF Summary ----
                    if non_empty_chunks > 0:
                        with st.spinner("📝 Generating document summary..."):
                            try:
                                doc_summary = summarize_document(doc["chunks"], client)
                                st.session_state.pdfmeta["doc_summary"] = doc_summary
                                
                                # Build formatted summary message for chat
                                key_points_md = "\n".join([f"- {kp}" for kp in doc_summary["key_points"]])
                                
                                summary_msg = (
                                    f"📄 **{doc_summary['title']}**\n\n"
                                    f"---\n\n"
                                    f"**What is this document about?**\n"
                                    f"{doc_summary['about']}\n\n"
                                    f"**Key Points:**\n"
                                    f"{key_points_md}\n\n"
                                    f"**Executive Summary:**\n"
                                    f"{doc_summary['summary_text']}\n\n"
                                    f"---\n"
                                    f"*✅ Knowledge base is ready. You can now ask questions about this document.*"
                                )
                                
                                # Inject as first assistant message in chat
                                st.session_state.messages = [
                                    {"role": "assistant", "content": summary_msg, "lang": "en"}
                                ]
                                
                            except Exception as e:
                                print(f"Summary generation failed: {e}")
                                st.session_state.messages = [
                                    {"role": "assistant", "content": f"✅ Knowledge base built successfully! You can now ask questions about **{uploaded.name}**.", "lang": "en"}
                                ]
                    # ---- END NEW ----
                st.rerun()

# -----------------------------
# CENTER COLUMN: Chat
# -----------------------------
with center_col:
    # Chat header with language selector
    chat_header_col1, chat_header_col2 = st.columns([3, 1])
    
    with chat_header_col1:
        st.markdown(f"<div style='color:{TAKEDA_RED};font-size:18px;font-weight:bold;margin-bottom:10px;'>💬 Chat</div>", unsafe_allow_html=True)
    
    with chat_header_col2:
        outlang = st.selectbox(
            "Language",
            options=[label for (label, _code) in LANGUAGES],
            index=[label for (label, _code) in LANGUAGES].index(st.session_state.outlang) if st.session_state.outlang in [label for (label, _code) in LANGUAGES] else 0,
            label_visibility="collapsed",
            key="lang_selector"
        )
        st.session_state.outlang = outlang
        outlangcode = normalize_lang_choice(outlang)
    
    # Chat container
    chat_container = st.container(height=550)
    
    with chat_container:
        if st.session_state.kb is None:
            st.warning("⚠️ Build a knowledge base first to start chatting.")
        else:
            # Show message history
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

# -----------------------------
# RIGHT COLUMN: Tools
# -----------------------------
with right_col:
    st.markdown(f"<div style='color:{TAKEDA_RED};font-size:18px;font-weight:bold;margin-bottom:10px;'>🛠️ Tools</div>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["⚙️ Setup", "📊 Report"])
    
    with tab1:
        st.markdown("##### Model Configuration")
        
        chatmodel_input = st.text_input(
            "Chat Model",
            value=st.session_state.chatmodel,
            help="Databricks Model Serving endpoint",
            key="chat_model_input"
        )
        if chatmodel_input != st.session_state.chatmodel:
            st.session_state.chatmodel = chatmodel_input
            st.cache_resource.clear()
            st.rerun()
        
        embedmodel_input = st.text_input(
            "Embed Model",
            value=st.session_state.embedmodel,
            help="Databricks Embedding endpoint",
            key="embed_model_input"
        )
        if embedmodel_input != st.session_state.embedmodel:
            st.session_state.embedmodel = embedmodel_input
            st.cache_resource.clear()
            st.rerun()
        
        visionmodel_input = st.text_input(
            "Vision Model (Multimodal)",
            value=st.session_state.visionmodel,
            help="Databricks Vision/Multimodal endpoint for analyzing images, charts, and diagrams",
            key="vision_model_input"
        )
        if visionmodel_input != st.session_state.visionmodel:
            st.session_state.visionmodel = visionmodel_input
            st.cache_resource.clear()
            st.rerun()
        
        st.divider()
        
        st.markdown("##### Session Info")
        st.caption(f"Thread ID: `{st.session_state.threadid[:8]}...`")
        st.caption(f"Messages: {len(st.session_state.messages)}")
        
        if st.button("🔄 Reset Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.citations = []
            st.session_state.reportcache = {}
            st.rerun()
    
    with tab2:
        st.markdown("##### Generate Report")
        
        reportlangs = st.multiselect(
            "Languages",
            options=[label for (label, _code) in LANGUAGES],
            default=["English (en)"],
            help="Select report languages",
            key="report_langs"
        )
        reportlangcodes = [normalize_lang_choice(l) for l in reportlangs]
        
        include_images = st.checkbox(
            "🖼️ Analyze Images/Charts",
            value=False,
            help="Use vision model to analyze images, charts, and diagrams in the PDF (requires multimodal endpoint)",
            key="include_images_checkbox"
        )
        
        if st.button("📝 Generate", disabled=(len(st.session_state.messages) == 0), use_container_width=True):
            with st.spinner("Generating report..."):
                reportthread = st.session_state.threadid + "-report"
                inputs = {
                    "messages": st.session_state.messages,
                    "outlang": "en",
                    "makereport": True,
                    "reportlangcodes": reportlangcodes,
                }
                config = {
                    "configurable": {
                        "thread_id": reportthread,
                        "kb": st.session_state.kb,
                    }
                }
                result = graph.invoke(inputs, config)
                reports = result.get("reports", {})
                st.session_state.reportcache = reports
            st.success("✅ Report ready!")
        
        st.divider()
        
        if st.session_state.reportcache:
            st.markdown("##### Download Reports")
            for langcode, text in st.session_state.reportcache.items():
                filename = f"report-{langcode}.md"
                st.download_button(
                    label=f"⬇️ {langcode}",
                    data=text.encode("utf-8"),
                    file_name=filename,
                    mime="text/markdown",
                    use_container_width=True,
                    key=f"download_{langcode}"
                )
            
            with st.expander("👁️ Preview (English)"):
                st.markdown(st.session_state.reportcache.get("en", "No English report"))

# -----------------------------
# BOTTOM: Fixed Prompt Input
# -----------------------------
st.divider()

# Prompt input (always visible at bottom)
if st.session_state.kb is not None:
    userprompt = st.chat_input("💭 Ask a question about the PDF...", key="main_chat_input")
    if userprompt:
        st.session_state.messages.append({"role": "user", "content": userprompt, "lang": "auto"})
        
        with st.spinner("🤔 Thinking (RAG + translation)..."):
            inputs = {
                "messages": [{"role": "user", "content": userprompt, "lang": "auto"}],
                "outlang": outlangcode,
            }
            config = {
                "configurable": {
                    "thread_id": st.session_state.threadid,
                    "kb": st.session_state.kb,
                }
            }
            result = graph.invoke(inputs, config)
            
            assistanttext = result.get("assistantmsg", "")
            citations = result.get("citations", [])
            
            st.session_state.messages.append({"role": "assistant", "content": assistanttext, "lang": outlangcode})
            st.session_state.citations = citations
        
        st.rerun()
else:
    st.chat_input("💭 Build a knowledge base first...", disabled=True, key="disabled_chat_input")
