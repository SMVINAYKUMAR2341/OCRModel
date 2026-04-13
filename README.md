# Electricity Bill Analyzer

OCR-based electricity bill data extractor using PaddleOCR + Flask.

## Features
- Extracts Net Payable, Units Consumed, Cost/Unit from any Indian electricity bill
- Supports BESCOM, BSES, NDMC, PVVNL and other formats
- Auto-rotation for landscape/rotated bill photos
- Web UI with drag & drop upload

## Setup

### 1. Install PaddleOCR environment
```
pip install paddlepaddle paddleocr flask opencv-python numpy pillow
```

Or use the existing venv:
```
"D:\AITVTU PROJECT\electricity-bill-ocr\venv\Scripts\python.exe"
```

### 2. Run the web server
```
python app.py
```
Open http://localhost:5000

### 3. Run CLI on a single image
```
python run_paddle.py path/to/bill.jpg
```

## Model Files
PaddleOCR models are downloaded automatically on first run to:
`C:\Users\<user>\.paddlex\official_models\`

Models used:
- `PP-OCRv5_server_det` — text detection
- `en_PP-OCRv5_mobile_rec` — English text recognition

## Files
| File | Description |
|------|-------------|
| `app.py` | Flask web server + extraction logic |
| `run_paddle.py` | CLI runner |
| `static/index.html` | Web UI |
| `electricity_bill_analyzer.py` | Original Colab notebook version |
| `Electricity_Bill_Analyzer.ipynb` | Jupyter notebook for Google Colab |
| `tests/` | Unit + property-based tests |
