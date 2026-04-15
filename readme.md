# Databricks LangGraph Multilingual PDF RAG App

## 🚨 URGENT: Fix "App Not Available" Error

**If you're seeing "App Not Available", do this NOW:**

1. **Delete the Dockerfile**:
   - In Databricks workspace, navigate to this folder
   - Right-click `Dockerfile` → Delete (or rename to `Dockerfile.txt`)
   
2. **Redeploy the app**:
   - Go to Compute → Apps
   - Click "Redeploy"
   - Wait 2-3 minutes

**Why?** Databricks Apps detects the Dockerfile and tries to build a custom image, which fails. The app works fine with standard Python runtime + PyMuPDF (no Docker needed).

---

This is an end-to-end **Databricks App** (Streamlit UI) that:

1. **Accepts PDF uploads** - including scanned PDFs with **AI-powered vision extraction**
2. **Extracts text using Vision AI** - multimodal models analyze scanned documents, forms, and complex layouts
3. Detects PDF language and translates it to English (for indexing)
4. Builds a RAG knowledge base on-the-fly (in-memory vectors)
5. Lets users chat against the PDF knowledge base
6. Translates answers back to a user-selected language (dropdown)
7. Generates a final report (English + optional translations)

## 🚀 NEW: Vision-Based Scanned PDF Extraction

This app now uses **multimodal AI vision models** to extract text from scanned PDFs, eliminating the need for Tesseract OCR!

**Benefits:**
* ✅ **Better accuracy** - AI understands context, layout, and formatting
* ✅ **No system dependencies** - No need to install Tesseract or Poppler
* ✅ **Handles complex documents** - Forms, tables, handwriting, and poor quality scans
* ✅ **Works out of the box** - Just deploy and use

**How it works:**
1. Upload your scanned PDF
2. Check "🤖 Use Vision Model for Scanned PDFs" (enabled by default)
3. The app converts each page to an image
4. Vision model (Claude Sonnet, GPT-4 Vision, etc.) extracts all text
5. Text is indexed and ready for chat!

## 1) What you must configure in Databricks

### Model Serving endpoints
Create (or pick) Model Serving endpoints:
- **Chat model endpoint** (example default): `databricks-claude-sonnet-4-5`
- **Embedding model endpoint** (example default): `databricks-gte-large-en`
- **Vision model endpoint** (optional, example default): `databricks-claude-sonnet-4-5`

The app reads these from environment variables:
- `CHAT_MODEL_ENDPOINT` (default: `databricks-claude-sonnet-4-5`)
- `EMBED_MODEL_ENDPOINT` (default: `databricks-gte-large-en`)
- `VISION_MODEL_ENDPOINT` (default: `databricks-claude-sonnet-4-5`)

**Multimodal/Vision Support:**
The vision model endpoint enables analysis of images, charts, diagrams, and visual content in PDFs. Use any multimodal model that supports vision capabilities (e.g., Claude Sonnet, GPT-4 Vision). Configure in the app UI under Tools → Setup → Vision Model.

You can configure these in the app UI (Compute → Apps → your app → Configuration) or with `app.yaml` env entries.

## 2) OCR Support for Scanned PDFs (Optional)

This app includes **optional OCR support** for scanned PDFs using Tesseract OCR.

**Note**: The app works perfectly with regular text-based PDFs without OCR. OCR is only needed for scanned/image-based PDFs.

### System Requirements (for OCR)
For scanned PDF support, you need:
- **Tesseract OCR** - Text recognition engine
- **poppler-utils** - PDF to image conversion

### How it works
1. **Automatic Detection** - If a page has less than 50 characters, OCR is triggered
2. **Hybrid Approach** - Tries text extraction first, falls back to OCR when needed
3. **Full OCR Mode** - If total text is less than 100 characters, uses OCR for all pages

### Python Dependencies
Already included in `requirements.txt`:
- `pdf2image>=1.17.0` - Converts PDF pages to images
- `pytesseract>=0.3.10` - Python wrapper for Tesseract
- `Pillow>=10.0.0` - Image processing

## 3) Deploy (UI)

Databricks Apps deployment builds your app from a workspace folder and runs it according to `app.yaml`.
- Upload this project folder to your workspace
- Compute → Apps → Create / Deploy → select the folder
- Deploy

**Important**: The app will work with text-based PDFs immediately. For scanned PDF support, you'll need to use a custom Docker image with Tesseract OCR pre-installed (see Databricks Apps documentation for custom images).

## 4) Local development (optional)

You can run locally if you provide a Databricks PAT and host:

### Install System Dependencies (for OCR)

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr poppler-utils
```

**macOS:**
```bash
brew install tesseract poppler
```

**Windows:**
- Download Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Download Poppler: http://blog.alivate.com.au/poppler-windows/

### Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Run the App
```bash
export DATABRICKS_HOST="https://<your-workspace-host>"
export DATABRICKS_TOKEN="<your-token>"
streamlit run app.py
```

> In Databricks Apps, you **do not** need to set these; the app runs with an app service principal.

## 5) Using with Scanned PDFs

### Quick Start for Scanned Documents:

1. **Deploy the app** (no special setup needed!)
2. **Upload your scanned PDF**
3. **✅ Ensure "Use Vision Model for Scanned PDFs"** is checked (default)
4. **Click "Build KB"** and wait (10-30 sec/page depending on model)
5. **Click "Check KB Status"** to verify extraction
6. **Ask questions** about the document

### Vision Extraction Mode (Recommended)

The app uses **AI vision models** to extract text from scanned PDFs:
- **Enabled by default**: "🤖 Use Vision Model for Scanned PDFs"
- **How it works**: Each page is converted to an image and analyzed by the vision model
- **Best for**: Scanned documents, forms, tables, handwriting, poor quality scans
- **Speed**: 10-30 seconds per page (depending on model and page complexity)
- **Accuracy**: Superior to traditional OCR for complex layouts

### Legacy OCR Mode (Optional)

If Tesseract is installed, you can use traditional OCR:
- **"Force Tesseract OCR (legacy)"** checkbox
- Only recommended for compatibility or if vision model is unavailable

### Verification Steps

After building KB, click **"🔍 Check KB Status"** to see:
- Total chunks created
- Non-empty chunks (should be > 0)
- Total characters extracted (should be > 1000 for most docs)
- Sample text preview

### Expected Results

**Good extraction:**
- Non-empty chunks: 80-100% of total
- Total characters: 1000+ per page
- Sample text shows readable content

**Poor extraction:**
- Non-empty chunks: < 50%
- Total characters: < 500 total
- Sample text is empty or gibberish

## 6) Troubleshooting

### Scanned PDFs not working
If you see "I cannot find any relevant information in the PDF":
1. Check the console logs during PDF upload - it shows OCR progress
2. Verify Tesseract is installed: `tesseract --version`
3. Ensure Python OCR libraries are installed: `pip list | grep -E "pdf2image|pytesseract"`
4. Try rebuilding the knowledge base

### OCR Warning Message
If you see "OCR libraries not installed" warning:
- In Databricks Apps: The app.yaml should handle this automatically
- Local development: Install system dependencies (see above)

## 6) Notes / limitations

- Translating an entire non-English PDF can be expensive for large documents. This demo translates chunk-by-chunk.
- The vector index is in-memory per app session. For production, replace `InMemoryVectorStore` with Mosaic AI Vector Search and persist chunks in Unity Catalog.
- OCR processing is slower than regular text extraction (expect 2-5 seconds per page)
- OCR accuracy depends on scan quality - higher DPI scans work better
