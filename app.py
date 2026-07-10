from flask import Flask, render_template, request, jsonify, send_file
import os
import io
import math
import base64
import mimetypes
import shutil
import zipfile
import tempfile
import threading
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pypdf
from docling.document_converter import DocumentConverter
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption, ImageFormatOption

app = Flask(__name__)

print("Loading Docling with Tesseract (eng+mal)...")

# tesseract is on PATH in the Docker image (apt package); on Windows dev
# machines it commonly isn't, so fall back to the default install location.
TESSERACT_CMD = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"

pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = True
pipeline_options.do_table_structure = True
pipeline_options.table_structure_options.do_cell_matching = True
pipeline_options.ocr_options = TesseractCliOcrOptions(
    lang=["eng", "mal"],
    tesseract_cmd=TESSERACT_CMD,
)

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        ),
        # Images go through Docling's separate ImageFormatOption default —
        # without this, image uploads would silently fall back to RapidOCR.
        InputFormat.IMAGE: ImageFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

# One shared, bounded pool for all concurrent conversion work — both
# multi-file batches and per-page splitting within a single large PDF submit
# here. Sharing one pool (rather than nesting a per-file pool inside a
# per-page pool) keeps total concurrent Docling conversions capped at
# WORKER_COUNT no matter how the work is fanned out; a task submitted from a
# thread that's already inside the pool just queues behind sibling tasks
# instead of spawning extra workers, so it can't multiply past the cap.
# Capped at 8 as a sensible ceiling for a typical CPU; on a constrained box
# (e.g. a 2-vCPU Hugging Face CPU Basic Space) os.cpu_count() naturally
# limits it lower.
WORKER_COUNT = max(1, min(os.cpu_count() or 1, 8))
executor = ThreadPoolExecutor(max_workers=WORKER_COUNT)

print(f"Docling ready! (worker pool size: {WORKER_COUNT})")

# PaddleOCR (handwriting) is loaded lazily on first use, not at startup — it pulls in
# a model download on first run, and most requests never need it.
_paddleocr_lock = threading.Lock()
_paddleocr_engine = None


def get_paddleocr():
    global _paddleocr_engine
    if _paddleocr_engine is None:
        with _paddleocr_lock:
            if _paddleocr_engine is None:
                print("Loading PaddleOCR — first handwritten request, this may take a while...")
                from paddleocr import PaddleOCR
                _paddleocr_engine = PaddleOCR(
                    lang="en",
                    ocr_version="PP-OCRv5",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    enable_mkldnn=False,  # works around a NotImplementedError in paddlepaddle 3.3.x's oneDNN/PIR path
                )
                print("PaddleOCR ready!")
    return _paddleocr_engine


def _process_paddleocr_image(file_bytes):
    """Runs a single image through PaddleOCR. Returns recognized text (no page/table structure)."""
    import numpy as np
    from PIL import Image
    engine = get_paddleocr()
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    result = engine.predict(np.array(image))
    lines = result[0].get("rec_texts", []) if result else []
    return "\n".join(lines)


# --- Handwriting/quality-enhancement fallback chain ------------------------
# Gemini (free tier) -> Groq (free tier) -> local Tesseract eng+mal -> PaddleOCR.
# Cloud tiers are skipped entirely if their API key isn't set, if today's
# request count has already hit the daily cap (checked proactively, not by
# waiting for a 429), or if the call errors for any other reason.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# Model ids are configurable via env var since provider catalogs shift over
# time — verify these are still current/available on your accounts.
# (gemini-2.0-flash had zero free-tier quota on this key as of 2026-07 —
# 2.5-flash-lite is the one that's actually live on the free tier; Groq's
# older 3.2 vision-preview model was decommissioned in favor of Llama 4 Scout.)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

# Gemini's free tier is ~1,500 requests/day; Groq's free tier doesn't bill
# overages but we still cap it proactively at a sane default. Both are
# overridable via env var without a code change.
GEMINI_DAILY_LIMIT = int(os.environ.get("GEMINI_DAILY_LIMIT", "1500"))
GROQ_DAILY_LIMIT = int(os.environ.get("GROQ_DAILY_LIMIT", "1000"))

OCR_PROMPT = (
    "Transcribe all text visible in this image exactly as written, preserving "
    "original line breaks. The text may be in English, Malayalam, or a mix of "
    "both, and may be handwritten. Output only the transcribed text — no "
    "commentary, no markdown, no translation."
)

_usage_lock = threading.Lock()
_usage = {"date": None, "gemini": 0, "groq": 0}


def _reserve_request(provider, daily_limit):
    """Atomically checks today's usage for `provider` against `daily_limit` and,
    if under it, counts this call and returns True. Resets at midnight."""
    today = date.today()
    with _usage_lock:
        if _usage["date"] != today:
            _usage["date"] = today
            _usage["gemini"] = 0
            _usage["groq"] = 0
        if _usage[provider] >= daily_limit:
            return False
        _usage[provider] += 1
        return True


def _call_gemini(file_bytes, mime_type):
    if not GEMINI_API_KEY:
        return None
    if not _reserve_request("gemini", GEMINI_DAILY_LIMIT):
        print("Gemini daily free-tier limit reached — skipping.")
        return None
    try:
        b64 = base64.b64encode(file_bytes).decode("ascii")
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
            # header, not the ?key= query param — requests' exception messages
            # include the request URL, which would otherwise leak the key into logs
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json={
                "contents": [{
                    "parts": [
                        {"text": OCR_PROMPT},
                        {"inline_data": {"mime_type": mime_type, "data": b64}},
                    ]
                }]
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text or None
    except Exception as e:
        print(f"Gemini OCR failed, falling back: {e}")
        return None


def _call_groq(file_bytes, mime_type):
    if not GROQ_API_KEY:
        return None
    if not _reserve_request("groq", GROQ_DAILY_LIMIT):
        print("Groq daily free-tier limit reached — skipping.")
        return None
    try:
        b64 = base64.b64encode(file_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{b64}"
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": GROQ_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        return text or None
    except Exception as e:
        print(f"Groq OCR failed, falling back: {e}")
        return None


# mimetypes' bundled database doesn't map .webp on every platform/Python
# version (confirmed missing here) — override the types this app actually
# accepts (see ALLOWED_EXT in index.html) rather than trust the guess alone.
_MIME_OVERRIDES = {".webp": "image/webp"}


def _guess_mime_type(filename):
    ext = os.path.splitext(filename)[1].lower()
    return _MIME_OVERRIDES.get(ext) or mimetypes.guess_type(filename)[0] or "image/png"


def process_handwritten_image(filename, file_bytes):
    """Handwriting/quality-enhancement path. Tries Gemini, then Groq, then
    falls back to the local Tesseract pipeline, then PaddleOCR. Returns
    (text, method) where method identifies which tier actually served it."""
    mime_type = _guess_mime_type(filename)

    text = _call_gemini(file_bytes, mime_type)
    if text:
        return text, "gemini"

    text = _call_groq(file_bytes, mime_type)
    if text:
        return text, "groq"

    suffix = os.path.splitext(filename)[1] or ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        result = converter.convert(tmp_path)
        text = result.document.export_to_markdown().strip()
    except Exception as e:
        print(f"Tesseract OCR failed, falling back to PaddleOCR: {e}")
        text = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if text:
        return text, "tesseract"

    return _process_paddleocr_image(file_bytes), "paddleocr"


def _page_ranges(num_pages, num_chunks):
    """Split 1..num_pages into up to num_chunks contiguous (start, end) ranges."""
    num_chunks = max(1, min(num_chunks, num_pages))
    chunk_size = math.ceil(num_pages / num_chunks)
    ranges = []
    start = 1
    while start <= num_pages:
        end = min(start + chunk_size - 1, num_pages)
        ranges.append((start, end))
        start = end + 1
    return ranges


def process_single_file(filename, file_bytes):
    """Runs the existing single-file pipeline. Returns (filename, text, error).

    Multi-page PDFs are split into page ranges and converted concurrently on
    the shared pool, then reassembled in page order.
    """
    suffix = '.pdf' if filename.lower().endswith('.pdf') else os.path.splitext(filename)[1]
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        num_pages = 1
        if suffix == '.pdf':
            try:
                num_pages = len(pypdf.PdfReader(tmp_path).pages)
            except Exception:
                num_pages = 1

        ranges = _page_ranges(num_pages, WORKER_COUNT) if num_pages > 1 else [(1, num_pages)]

        if len(ranges) > 1:
            futures = {
                executor.submit(converter.convert, tmp_path, page_range=r): i
                for i, r in enumerate(ranges)
            }
            chunks = [None] * len(ranges)
            for future in as_completed(futures):
                chunks[futures[future]] = future.result().document.export_to_markdown()
            markdown = "\n\n".join(chunks)
        else:
            result = converter.convert(tmp_path)
            markdown = result.document.export_to_markdown()

        return filename, markdown, None
    except Exception as e:
        return filename, None, str(e)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    """Original single-file endpoint — unchanged behaviour for the existing frontend."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = file.filename
    file_bytes = file.read()
    handwritten = request.form.get('handwritten') == 'true'

    if handwritten:
        if os.path.splitext(filename)[1].lower() == '.pdf':
            return jsonify({'error': 'Handwritten mode only supports image files right now, not PDFs.'}), 400
        print(f"Processing (handwriting/quality path): {filename}")
        try:
            text, method = process_handwritten_image(filename, file_bytes)
        except Exception as e:
            print(f"Error: {e}")
            return jsonify({'error': str(e)}), 500
        print(f"Done! {filename} (via {method})")
        return jsonify({
            'success': True,
            'total_pages': 1,
            'pages': [{
                "page": 1,
                "total": 1,
                "method": method,
                "text": text
            }],
            'full_markdown': text,
            'cloud_used': method in ("gemini", "groq")
        })

    print(f"Processing: {filename}")
    name, markdown, error = process_single_file(filename, file_bytes)

    if error:
        print(f"Error: {error}")
        return jsonify({'error': error}), 500

    try:
        num_pages = markdown.count('\f') + 1  # rough page-break estimate; adjust if Docling exposes page count directly
    except Exception:
        num_pages = 1

    print(f"Done! {filename}")

    return jsonify({
        'success': True,
        'total_pages': num_pages,
        'pages': [{
            "page": 1,
            "total": num_pages,
            "method": "docling",
            "text": markdown
        }],
        'full_markdown': markdown
    })


@app.route('/process-batch', methods=['POST'])
def process_batch():
    """
    Accepts multiple files under the 'files' form key.
    Processes them concurrently (bounded by WORKER_COUNT, shared with
    per-page splitting) and returns a ZIP containing one .txt per input
    file, named after the original file.
    """
    files = request.files.getlist('files')
    if not files:
        return jsonify({'error': 'No files uploaded'}), 400

    # Read all bytes up front — request.files streams close after the request context,
    # so we can't defer reading into the thread pool.
    jobs = [(f.filename, f.read()) for f in files if f.filename]

    if not jobs:
        return jsonify({'error': 'No valid files in upload'}), 400

    results = {}
    errors = {}

    futures = {
        executor.submit(process_single_file, name, data): name
        for name, data in jobs
    }
    for future in as_completed(futures):
        name, markdown, error = future.result()
        if error:
            errors[name] = error
        else:
            results[name] = markdown

    if not results:
        return jsonify({'error': 'All files failed', 'details': errors}), 500

    # Build a ZIP in memory — no need to touch disk for the archive itself
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name, text in results.items():
            base = os.path.splitext(name)[0]
            zf.writestr(f"{base}_texo.txt", text)
        if errors:
            error_report = "\n".join(f"{name}: {msg}" for name, msg in errors.items())
            zf.writestr("_errors.txt", error_report)

    zip_buffer.seek(0)

    return send_file(
        zip_buffer,
        mimetype='application/zip',
        as_attachment=True,
        download_name='texo_batch_results.zip'
    )


if __name__ == '__main__':
    print("=" * 50)
    print("  Texo — batch processing draft")
    print("  Open: http://localhost:7860")
    print("=" * 50)
    app.run(debug=False, host="0.0.0.0", port=7860)