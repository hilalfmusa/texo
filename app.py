from flask import Flask, render_template, request, jsonify
import os
import tempfile

# Force Docling to use onnxruntime instead of torch
os.environ["RAPIDOCR_ENGINE"] = "onnxruntime"

from docling.document_converter import DocumentConverter
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption

app = Flask(__name__)

print("Loading Docling with onnxruntime...")

pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = True
pipeline_options.do_table_structure = True
pipeline_options.table_structure_options.do_cell_matching = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

print("Docling ready!")

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = file.filename.lower()
    file_bytes = file.read()

    try:
        suffix = '.pdf' if filename.endswith('.pdf') else os.path.splitext(filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        print(f"Processing: {file.filename}")
        result = converter.convert(tmp_path)
        os.unlink(tmp_path)

        # Export to markdown — tables come out perfectly
        markdown = result.document.export_to_markdown()

        # Count pages
        try:
            num_pages = len(result.document.pages)
        except:
            num_pages = 1

        print(f"Done! {num_pages} pages processed")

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

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("  Texo v1.0 — Powered by Docling")
    print("  Open: http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, port=7860, host="0.0.0.0")
    
