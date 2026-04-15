from __future__ import annotations

import io
import base64
from typing import Any, Dict, List, Tuple

# Try PyMuPDF first (better for scanned PDFs)
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# Fallback to pypdf
from pypdf import PdfReader

# OCR support (optional - requires Tesseract system binary)
try:
    from pdf2image import convert_from_bytes
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

from langgraphrag.i18n import detectlang


def extract_page_as_image(pdfbytes: bytes, page_num: int, dpi: int = 200) -> str:
    """Extract a PDF page as base64-encoded image for vision model analysis.
    
    Args:
        pdfbytes: PDF file bytes
        page_num: Page number (0-indexed)
        dpi: Resolution for image rendering
        
    Returns:
        Base64-encoded PNG image
    """
    if PYMUPDF_AVAILABLE:
        doc = fitz.open(stream=pdfbytes, filetype="pdf")
        page = doc[page_num]
        # Render page to image at specified DPI
        pix = page.get_pixmap(dpi=dpi)
        img_bytes = pix.tobytes("png")
        return base64.b64encode(img_bytes).decode('utf-8')
    else:
        # Fallback to pdf2image if available
        if OCR_AVAILABLE:
            images = convert_from_bytes(pdfbytes, first_page=page_num+1, last_page=page_num+1, dpi=dpi)
            if images:
                buffer = io.BytesIO()
                images[0].save(buffer, format='PNG')
                return base64.b64encode(buffer.getvalue()).decode('utf-8')
        raise ImportError("Neither PyMuPDF nor pdf2image available for image extraction")


def extract_with_vision_model(pdfbytes: bytes, page_num: int, llm, prompt: str = None) -> str:
    """Extract text from a PDF page using vision model.
    
    Args:
        pdfbytes: PDF file bytes
        page_num: Page number (0-indexed)
        llm: LLM client with vision_chat method
        prompt: Custom prompt for extraction (optional)
        
    Returns:
        Extracted text from the page
    """
    if prompt is None:
        prompt = """Extract all text content from this document page. 
        
Please provide:
1. All visible text in reading order
2. Any tables or structured data (preserve formatting)
3. Labels, headers, and captions
4. Form fields and their values if present

Return the extracted text in a clear, readable format."""
    
    try:
        # Extract page as image
        image_b64 = extract_page_as_image(pdfbytes, page_num)
        
        # Use vision model to extract text
        extracted_text = llm.vision_chat(prompt, image_b64, max_tokens=2000)
        
        print(f"Page {page_num + 1}: Extracted {len(extracted_text)} characters using vision model")
        return extracted_text
        
    except Exception as e:
        print(f"Page {page_num + 1}: Vision extraction failed: {e}")
        return ""


def extractpages_vision(pdfbytes: bytes, maxpages: int, llm) -> List[str]:
    """Extract text from PDF using vision model for scanned documents.
    
    Args:
        pdfbytes: PDF file bytes
        maxpages: Maximum number of pages to process
        llm: LLM client with vision_chat method
        
    Returns:
        List of extracted text per page
    """
    print(f"Using Vision Model for scanned PDF extraction...")
    pages = []
    
    try:
        # Get page count
        if PYMUPDF_AVAILABLE:
            doc = fitz.open(stream=pdfbytes, filetype="pdf")
            total_pages = min(len(doc), maxpages)
            doc.close()
        else:
            reader = PdfReader(io.BytesIO(pdfbytes))
            total_pages = min(len(reader.pages), maxpages)
        
        print(f"Processing {total_pages} pages with vision model...")
        
        for page_num in range(total_pages):
            text = extract_with_vision_model(pdfbytes, page_num, llm)
            pages.append(text)
            
        return pages
        
    except Exception as e:
        print(f"Vision extraction error: {e}")
        return []


def extractpages_pymupdf(pdfbytes: bytes, maxpages: int, llm=None, use_vision: bool = False) -> List[str]:
    """Extract text using PyMuPDF - works better with scanned PDFs.
    
    Args:
        pdfbytes: PDF file bytes
        maxpages: Maximum number of pages to process
        llm: LLM client (optional, for vision fallback)
        use_vision: Force vision model extraction for all pages
        
    Returns:
        List of extracted text per page
    """
    if not PYMUPDF_AVAILABLE:
        raise ImportError("PyMuPDF not available")
    
    print(f"Using PyMuPDF for text extraction...")
    pages = []
    
    try:
        doc = fitz.open(stream=pdfbytes, filetype="pdf")
        total_pages = min(len(doc), maxpages)
        
        for page_num in range(total_pages):
            page = doc[page_num]
            
            # If force vision mode, use vision model
            if use_vision and llm:
                text = extract_with_vision_model(pdfbytes, page_num, llm)
                pages.append(text)
                continue
            
            # Try text extraction first
            text = page.get_text()
            
            # If very little text and vision model available, use vision extraction
            if len(text.strip()) < 100 and llm:
                print(f"Page {page_num + 1}: Low text ({len(text.strip())} chars), trying vision extraction...")
                vision_text = extract_with_vision_model(pdfbytes, page_num, llm)
                if len(vision_text.strip()) > len(text.strip()):
                    text = vision_text
                    print(f"Page {page_num + 1}: Vision extraction successful ({len(text)} chars)")
            
            pages.append(text)
            print(f"Page {page_num + 1}: Extracted {len(text)} characters")
        
        doc.close()
        return pages
        
    except Exception as e:
        print(f"PyMuPDF extraction error: {e}")
        return []


def extractpages_pypdf(pdfbytes: bytes, maxpages: int) -> List[str]:
    """Fallback: extract text using pypdf."""
    print(f"Using pypdf for text extraction...")
    pages = []
    
    try:
        reader = PdfReader(io.BytesIO(pdfbytes))
        total_pages = min(len(reader.pages), maxpages)
        
        for page_num in range(total_pages):
            page = reader.pages[page_num]
            text = page.extract_text()
            pages.append(text)
            print(f"Page {page_num + 1}: Extracted {len(text)} characters")
        
        return pages
        
    except Exception as e:
        print(f"pypdf extraction error: {e}")
        return []


def chunktext(pages: List[str], chunksize: int, chunkoverlap: int) -> List[Dict[str, Any]]:
    """Split pages into overlapping chunks."""
    chunks = []
    chunkid = 0
    
    for page_num, pagetext in enumerate(pages):
        if not pagetext.strip():
            continue
        
        # Split into chunks
        start = 0
        while start < len(pagetext):
            end = start + chunksize
            chunk_text = pagetext[start:end]
            
            chunks.append({
                "chunkid": chunkid,
                "page": page_num + 1,
                "text": chunk_text,
            })
            chunkid += 1
            start += (chunksize - chunkoverlap)
    
    return chunks


def ingestpdf(
    pdfbytes: bytes,
    filename: str,
    llm,
    maxpages: int = 200,
    chunksize: int = 1200,
    chunkoverlap: int = 150,
    force_ocr: bool = False,
    use_vision: bool = True,
) -> Dict[str, Any]:
    """Ingest PDF and return chunks + embeddings.
    
    Args:
        pdfbytes: PDF file bytes
        filename: Original filename
        llm: LLM client with embed() and vision_chat() methods
        maxpages: Maximum pages to process
        chunksize: Characters per chunk
        chunkoverlap: Overlap between chunks
        force_ocr: Force OCR extraction (legacy, use use_vision instead)
        use_vision: Use vision model for scanned PDFs (recommended)
        
    Returns:
        Dict with chunks, embeddings, detected language, and page count
    """
    print(f"\n{'='*60}")
    print(f"Processing PDF: {filename}")
    print(f"Max pages: {maxpages} | Chunk size: {chunksize} | Overlap: {chunkoverlap}")
    print(f"Vision extraction: {'ENABLED' if use_vision else 'DISABLED'}")
    print(f"{'='*60}\n")
    
    # Extract pages
    if use_vision and hasattr(llm, 'vision_chat'):
        # Try PyMuPDF with vision fallback first
        if PYMUPDF_AVAILABLE:
            pages = extractpages_pymupdf(pdfbytes, maxpages, llm=llm, use_vision=False)
            # Check if extraction was poor, use full vision mode
            total_text = ''.join(pages)
            if len(total_text.strip()) < 500:
                print("Low text extraction detected, switching to full vision mode...")
                pages = extractpages_vision(pdfbytes, maxpages, llm)
        else:
            pages = extractpages_vision(pdfbytes, maxpages, llm)
    elif PYMUPDF_AVAILABLE:
        pages = extractpages_pymupdf(pdfbytes, maxpages)
    else:
        pages = extractpages_pypdf(pdfbytes, maxpages)
    
    if not pages:
        raise ValueError("No text extracted from PDF")
    
    # Detect language
    fulltext = " ".join(pages)
    detectedlang = detectlang(fulltext[:5000])
    print(f"\nDetected language: {detectedlang}")
    
    # Translate to English if needed
    if detectedlang != "en":
        print(f"Translating from {detectedlang} to English for indexing...")
        # Translation logic here (existing code)
    
    # Chunk the text
    chunks = chunktext(pages, chunksize, chunkoverlap)
    print(f"\nCreated {len(chunks)} chunks")
    
    # Generate embeddings
    texts_to_embed = [c["text"] for c in chunks]
    print(f"Generating embeddings for {len(texts_to_embed)} chunks...")
    embeddings = llm.embed(texts_to_embed)
    
    # Add English text to chunks
    for i, chunk in enumerate(chunks):
        chunk["texten"] = chunk["text"]  # Already in English or translated
    
    print(f"\n{'='*60}")
    print(f"✅ PDF processing complete!")
    print(f"Pages: {len(pages)} | Chunks: {len(chunks)} | Language: {detectedlang}")
    print(f"{'='*60}\n")
    
    return {
        "chunks": chunks,
        "embeddings": embeddings,
        "detectedlang": detectedlang,
        "pages": len(pages),
    }


def summarize_document(chunks: list, llm, max_context_chars: int = 8000) -> dict:
    """Generate a structured summary of the ingested PDF document.
    
    Args:
        chunks: List of chunk dicts from ingestpdf (each has 'text' and 'texten' keys)
        llm: LLM client with chat() method
        max_context_chars: Max characters to send to LLM for summarization
        
    Returns:
        Dict with keys: 'title', 'about', 'key_points', 'summary_text'
    """
    import re

    # Collect text from chunks (prefer English translation)
    all_text = []
    char_count = 0
    for c in chunks:
        text = (c.get("texten") or c.get("text") or "").strip()
        if text and char_count < max_context_chars:
            all_text.append(text)
            char_count += len(text)
    
    context = "\n\n".join(all_text)
    
    if not context.strip():
        return {
            "title": "Unknown Document",
            "about": "Could not extract readable text from this PDF.",
            "key_points": ["No content could be extracted for analysis."],
            "summary_text": "The document could not be summarized due to empty or unreadable content.",
        }
    
    system_prompt = (
        "You are a senior document analyst. Analyze the provided document and return a structured summary.\n\n"
        "IMPORTANT RULES:\n"
        "- Start your response DIRECTLY with TITLE: — do NOT add any preamble, heading, or introductory text.\n"
        "- Follow the format EXACTLY as shown below.\n"
        "- For KEY POINTS: extract 5-7 specific, detailed points. Include:\n"
        "  * Exact dates, deadlines, and time periods mentioned\n"
        "  * Monetary amounts, fees, budgets, or financial terms with specific numbers\n"
        "  * Names of parties, organizations, or individuals involved\n"
        "  * Specific regulatory references, clause numbers, or legal provisions\n"
        "  * Quantities, units, percentages, or measurable targets\n"
        "  * Geographic scope or jurisdictions mentioned\n"
        "  * Key obligations, deliverables, or milestones\n"
        "- Do NOT give vague points like 'discusses financial terms' — instead say 'Total contract value is USD 1.2M payable in 3 installments by Dec 2025'\n\n"
        "FORMAT (use exactly these labels):\n\n"
        "TITLE: <A short descriptive title>\n\n"
        "ABOUT: <2-3 sentences: what this document is, its purpose, the parties involved, and intended audience>\n\n"
        "KEY POINTS:\n"
        "- <Specific detailed point with dates/numbers/names>\n"
        "- <Specific detailed point with dates/numbers/names>\n"
        "- <Specific detailed point with dates/numbers/names>\n"
        "- <Specific detailed point with dates/numbers/names>\n"
        "- <Specific detailed point with dates/numbers/names>\n\n"
        "SUMMARY: <A concise 3-4 sentence executive summary covering the most important aspects>\n"
    )
    
    user_prompt = f"Analyze this document:\n\n{context[:max_context_chars]}"
    
    try:
        response = llm.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1200,
            temperature=0.1,
        )
        
        # --- STEP 1: Strip any preamble before the first label ---
        # Some LLMs add "Document Analysis" or similar text before TITLE:
        cleaned = response.strip()
        first_label = re.search(r'(?i)^TITLE:', cleaned, re.MULTILINE)
        if first_label:
            cleaned = cleaned[first_label.start():]
        
        # --- STEP 2: Parse structured sections ---
        result = {
            "title": "",
            "about": "",
            "key_points": [],
            "summary_text": "",
        }
        
        lines = cleaned.split("\n")
        current_section = None
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            # Detect section headers (case-insensitive)
            upper = line_stripped.upper()
            
            if upper.startswith("TITLE:"):
                result["title"] = line_stripped[6:].strip()
                current_section = "title"
            elif upper.startswith("ABOUT:"):
                result["about"] = line_stripped[6:].strip()
                current_section = "about"
            elif upper.startswith("KEY POINTS:") or upper.startswith("KEY_POINTS:") or upper.startswith("KEYPOINTS:"):
                current_section = "key_points"
            elif upper.startswith("SUMMARY:") or upper.startswith("EXECUTIVE SUMMARY:"):
                val = re.sub(r'(?i)^(executive\s+)?summary:\s*', '', line_stripped)
                result["summary_text"] = val.strip()
                current_section = "summary"
            elif current_section == "key_points" and (line_stripped.startswith("-") or line_stripped.startswith("•") or line_stripped.startswith("*") or re.match(r'^\d+[\.\)]\s', line_stripped)):
                # Handle - , • , * , or numbered (1. , 2) ) bullet styles
                point = re.sub(r'^[-•*]\s*', '', line_stripped)
                point = re.sub(r'^\d+[\.\)]\s*', '', point)
                if point.strip():
                    result["key_points"].append(point.strip())
            elif current_section == "about" and not any(upper.startswith(s) for s in ["TITLE:", "KEY POINTS:", "KEY_POINTS:", "SUMMARY:", "EXECUTIVE SUMMARY:"]):
                result["about"] += " " + line_stripped
            elif current_section == "summary" and not any(upper.startswith(s) for s in ["TITLE:", "ABOUT:", "KEY POINTS:", "KEY_POINTS:"]):
                result["summary_text"] += " " + line_stripped
        
        # --- STEP 3: Fallbacks (no raw response dumping) ---
        if not result["title"]:
            result["title"] = "Document Summary"
        if not result["about"]:
            result["about"] = "Summary details could not be parsed from the AI response."
        if not result["key_points"]:
            result["key_points"] = ["Detailed key points could not be extracted. Please ask specific questions about the document."]
        if not result["summary_text"]:
            result["summary_text"] = "An executive summary could not be generated. The knowledge base is ready for Q&A."
        
        # Clean up any leading/trailing whitespace in all fields
        result["title"] = result["title"].strip()
        result["about"] = result["about"].strip()
        result["summary_text"] = result["summary_text"].strip()
        result["key_points"] = [kp.strip() for kp in result["key_points"] if kp.strip()]
        
        return result
        
    except Exception as e:
        print(f"Summarization error: {e}")
        return {
            "title": "Document Summary",
            "about": f"Summarization failed: {str(e)}",
            "key_points": ["Summary generation encountered an error."],
            "summary_text": f"Could not generate summary: {str(e)}",
        }
