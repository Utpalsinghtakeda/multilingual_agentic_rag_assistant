from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import RunnableConfig

from langgraphrag.i18n import detectlang


class State(TypedDict, total=False):
    # Inputs
    messages: Annotated[List[Dict[str, Any]], operator.add]
    outlang: str
    makereport: bool
    reportlangcodes: List[str]

    # Internal
    inputlang: str
    queryen: str
    retrieved: List[Dict[str, Any]]
    answeren: str
    assistantmsg: str
    citations: List[Dict[str, Any]]

    # Report outputs
    reporten: str
    reports: Dict[str, str]


def buildgraph(llmclient):
    # Lightweight local sqlite checkpointer for multi-turn memory
    conn = sqlite3.connect("/tmp/langgraphrag.sqlite", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    g = StateGraph(State)

    def preprocess(state: State) -> Dict[str, Any]:
        # last user message
        msgs = state.get("messages", [])
        last = None
        for m in reversed(msgs):
            if m.get("role") == "user":
                last = m.get("content", "")
                break
        last = last or ""

        inputlang = detectlang(last) if last.strip() else "unknown"
        if inputlang != "en" and inputlang != "unknown":
            prompt = [
                {"role": "system", "content": "You are a translation engine. Translate to English. Output only the translation."},
                {"role": "user", "content": last},
            ]
            queryen = llmclient.chat(prompt, max_tokens=600, temperature=0.0)
        else:
            queryen = last

        return {"inputlang": inputlang, "queryen": queryen}

    def retrieve(state: State, config: RunnableConfig) -> Dict[str, Any]:
        # Get kb from config instead of state
        kb = config.get("configurable", {}).get("kb")
        if kb is None:
            raise ValueError("Vector store (kb) must be provided in config['configurable']['kb']")
        
        queryen = state.get("queryen", "")
        
        # Check if kb has any chunks
        if not kb._chunks:
            print("WARNING: Knowledge base is empty - no chunks available")
            return {
                "retrieved": [],
                "citations": []
            }
        
        # embed query
        qvec = llmclient.embed([queryen])[0]
        hits = kb.search(qvec, k=6)
        
        print(f"DEBUG: Retrieved {len(hits)} chunks for query: {queryen[:100]}")

        retrieved = []
        citations = []
        for h in hits:
            ch = h.chunk
            texten = ch.get("texten", "")
            text = ch.get("text", "")
            
            # Debug: Check if chunks have content
            if not texten.strip() and not text.strip():
                print(f"WARNING: Empty chunk found - chunkid: {ch.get('chunkid')}, page: {ch.get('page')}")
            
            retrieved.append(
                {
                    "chunkid": ch.get("chunkid"),
                    "page": ch.get("page"),
                    "source": ch.get("source"),
                    "texten": texten,
                    "text": text,
                    "score": h.score,
                }
            )
            citations.append(
                {
                    "chunkid": ch.get("chunkid"),
                    "page": ch.get("page"),
                    "score": h.score,
                }
            )

        return {"retrieved": retrieved, "citations": citations}

    def answer(state: State) -> Dict[str, Any]:
        queryen = state.get("queryen", "")
        retrieved = state.get("retrieved", [])

        # Check if we have any retrieved context
        if not retrieved:
            answeren = (
                "I apologize, but I cannot find any relevant information in the PDF to answer your question. "
                "This could mean:\n\n"
                "1. **The PDF might be a scanned document** that wasn't properly processed with OCR\n"
                "2. **The knowledge base might be empty** or not built correctly\n"
                "3. **Your question might be about content not present** in the uploaded PDF\n\n"
                "**Please try:**\n"
                "- Click the '🔍 Check KB Status' button in the Sources panel to verify the KB has content\n"
                "- Re-upload the PDF and rebuild the knowledge base\n"
                "- If using a scanned PDF, ensure the app is deployed with OCR support (custom Docker image)\n"
                "- Try asking a more general question about the document\n\n"
                f"**Debug info:** Searched for: \"{queryen[:100]}...\""
            )
            return {"answeren": answeren}

        contextlines = []
        has_content = False
        for r in retrieved:
            texten = r.get('texten', '').strip()
            if texten:
                has_content = True
                # Provide short grounded context markers
                tag = f"[p{r['page']}-c{r['chunkid']}]"
                contextlines.append(f"{tag} {texten}".strip())

        # If no chunks have actual content
        if not has_content:
            answeren = (
                "I found relevant sections in the PDF, but they appear to be empty or unreadable. "
                "This typically happens with scanned PDFs that need OCR processing.\n\n"
                "Please try:\n"
                "1. Ensure the PDF is not a scanned image-only document\n"
                "2. If it is scanned, make sure OCR libraries (pytesseract, pdf2image) are installed\n"
                "3. Rebuild the knowledge base after installing OCR dependencies\n\n"
                "The system attempted to extract text from the following pages: " + 
                ", ".join([f"page {r['page']}" for r in retrieved[:3]])
            )
            return {"answeren": answeren}

        system = (
            "You are a careful assistant. Answer using ONLY the provided PDF context. "
            "If the context is insufficient, say so and suggest what to look for in the PDF. "
            "Cite sources inline like [pX-cY]."
        )
        user = "Question (English):\n" + queryen + "\n\nPDF context:\n" + "\n\n".join(contextlines)

        print(f"DEBUG: Sending {len(contextlines)} context chunks to LLM")

        answeren = llmclient.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=900,
            temperature=0.2,
        )
        return {"answeren": answeren}

    def translateanswer(state: State) -> Dict[str, Any]:
        outlang = (state.get("outlang") or "en").lower()
        answeren = state.get("answeren", "")

        if outlang == "en" or not answeren.strip():
            assistantmsg = answeren
        else:
            prompt = [
                {"role": "system", "content": f"You are a translation engine. Translate to {outlang}. Preserve citations like [p12-c3]. Output only the translation."},
                {"role": "user", "content": answeren},
            ]
            assistantmsg = llmclient.chat(prompt, max_tokens=1100, temperature=0.0)

        return {
            "assistantmsg": assistantmsg,
            "messages": [{"role": "assistant", "content": assistantmsg, "lang": outlang}],
        }

    def makereport(state: State) -> Dict[str, Any]:
        msgs = state.get("messages", [])
        # Build concise conversation summary prompt
        conv = []
        for m in msgs[-20:]:
            role = m.get("role", "")
            content = m.get("content", "")
            conv.append(f"{role.upper()}: {content}")
        convtxt = "\n".join(conv)

        system = (
            "You create a structured report based on a chat about a PDF. "
            "Write in English. Keep it concise but decision-ready. "
            "If the user asked questions that weren't answerable from the PDF context, list them under 'Open questions'.\n\n"
            "Required sections:\n"
            "1. Executive summary\n"
            "2. Key findings (with citations when available)\n"
            "3. Risks / uncertainties\n"
            "4. Recommended next steps\n"
        )
        reporten = llmclient.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": convtxt}],
            max_tokens=1100,
            temperature=0.2,
        )
        return {"reporten": reporten}

    def translatereport(state: State) -> Dict[str, Any]:
        reporten = state.get("reporten", "")
        langcodes = state.get("reportlangcodes", ["en"]) or ["en"]
        out: Dict[str, str] = {}
        for code in langcodes:
            code = (code or "en").lower()
            if code == "en":
                out["en"] = reporten
            else:
                prompt = [
                    {"role": "system", "content": f"You are a translation engine. Translate to {code}. Preserve citations like [p12-c3]. Output only the translation."},
                    {"role": "user", "content": reporten},
                ]
                out[code] = llmclient.chat(prompt, max_tokens=1400, temperature=0.0)
        return {"reports": out}

    def router(state: State) -> str:
        if state.get("makereport"):
            return "report"
        return "chat"

    g.add_node("preprocess", preprocess)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("translateanswer", translateanswer)

    g.add_node("makereport", makereport)
    g.add_node("translatereport", translatereport)

    g.add_conditional_edges(
        START,
        router,
        {
            "chat": "preprocess",
            "report": "makereport",
        },
    )

    # Chat path
    g.add_edge("preprocess", "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "translateanswer")
    g.add_edge("translateanswer", END)

    # Report path
    g.add_edge("makereport", "translatereport")
    g.add_edge("translatereport", END)

    return g.compile(checkpointer=checkpointer)
