"""
Electricity Bill Analyzer using PaddleOCR (from existing venv).
Uses the spatial + regex extraction logic from the electricity-bill-ocr project.

Usage:
    "D:\\AITVTU PROJECT\\electricity-bill-ocr\\venv\\Scripts\\python.exe" bill/run_paddle.py <image_path>
"""

import os
import sys
import re
import argparse
import warnings
warnings.filterwarnings('ignore')

# Disable model source check so it doesn't hang on network
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

import cv2
import numpy as np
from PIL import Image

# ── Image preprocessing ───────────────────────────────────────────────────────

def preprocess(image_path):
    img = cv2.imread(image_path)
    if img is None:
        img = np.array(Image.open(image_path).convert('RGB'))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    if w < 1000 or h < 1000:
        scale = max(1000/w, 1000/h)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    return denoised

# ── OCR ───────────────────────────────────────────────────────────────────────

def run_ocr(image_path):
    from paddleocr import PaddleOCR
    print("[*] Initializing PaddleOCR...")
    ocr = PaddleOCR(
        lang='en',
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    print("[*] Running OCR...")
    # PaddleOCR needs 3-channel BGR image
    img = cv2.imread(image_path)
    if img is None:
        img = np.array(Image.open(image_path).convert('RGB'))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    # Upscale if too small
    h, w = img.shape[:2]
    if w < 1000 or h < 1000:
        scale = max(1000/w, 1000/h)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    results = ocr.predict(img)

    lines = []
    for result in results:
        rec_texts  = result.get('rec_texts', [])
        rec_scores = result.get('rec_scores', [])
        dt_polys   = result.get('dt_polys', [])
        for i, text in enumerate(rec_texts):
            conf = float(rec_scores[i]) if i < len(rec_scores) else 0.0
            bbox = dt_polys[i].tolist() if i < len(dt_polys) else []
            lines.append({'text': text, 'confidence': conf, 'bbox': bbox})

    full_text = '\n'.join(l['text'] for l in lines)
    return lines, full_text

# ── Extraction ────────────────────────────────────────────────────────────────

def normalize(text):
    return text.lower().strip()

def extract_number(text):
    text = re.sub(r'[^\d.,]', '', text)
    text = text.replace(',', '')
    try:
        return float(text)
    except:
        return 0.0

def extract_all_numbers(text):
    cleaned = re.sub(r'[^\d.,]', ' ', text)
    nums = []
    for m in re.finditer(r'[\d,]+(?:\.\d+)?', cleaned):
        try:
            nums.append(float(m.group().replace(',', '')))
        except:
            pass
    return nums

AMOUNT_KW  = ['net payable','amount payable','total amount','bill amount','grand total',
               'amount due','total due','net amount','final amount','total charges','payable']
UNITS_KW   = ['consumption','units consumed','total units','kwh','kw h','units used',
               'billed unit','energy consumed']
RATE_KW    = ['rate per unit','cost per unit','energy charge','tariff','per unit','rs/unit',
               'unit rate','charge per unit']

AMOUNT_SKIP = ['arrear','rebate','discount','subsidy','advance','sub total','subtotal']
UNITS_SKIP  = ['meter','reading','previous','present','serial','account','history']
RATE_SKIP   = ['tax','duty','fee','subsidy']

def find_value(lines, keywords, skips, min_val, max_val, prefer_largest=False):
    """Two-pass: first try same-line match, then spatial proximity."""
    candidates = []

    # Pass 1: keyword and number on same line
    for line in lines:
        t = normalize(line['text'])
        if any(kw in t for kw in keywords) and not any(sk in t for sk in skips):
            nums = [n for n in extract_all_numbers(t) if min_val <= n <= max_val]
            if nums:
                val = max(nums) if prefer_largest else nums[-1]
                candidates.append({'value': val, 'score': 1.0, 'source': t})

    # Pass 2: spatial — find keyword box, look for number in nearby boxes
    if not candidates:
        for kline in lines:
            kt = normalize(kline['text'])
            if not (any(kw in kt for kw in keywords) and not any(sk in kt for sk in skips)):
                continue
            kb = kline.get('bbox', [])
            if not kb or len(kb) < 4:
                continue
            ky = sum(p[1] for p in kb) / 4
            kx = sum(p[0] for p in kb) / 4
            kh = abs(kb[2][1] - kb[0][1]) if len(kb) >= 3 else 30

            for vline in lines:
                if vline is kline:
                    continue
                vt = normalize(vline['text'])
                nums = [n for n in extract_all_numbers(vt) if min_val <= n <= max_val]
                if not nums:
                    continue
                vb = vline.get('bbox', [])
                if not vb or len(vb) < 4:
                    continue
                vy = sum(p[1] for p in vb) / 4
                vx = sum(p[0] for p in vb) / 4

                same_row = abs(vy - ky) < kh * 1.2
                below    = 0 < (vy - ky) < kh * 6

                if same_row and vx > kx:
                    val = max(nums) if prefer_largest else nums[-1]
                    candidates.append({'value': val, 'score': 0.9, 'source': kt + ' -> ' + vt})
                elif below:
                    val = max(nums) if prefer_largest else nums[-1]
                    candidates.append({'value': val, 'score': 0.6, 'source': kt + ' -> ' + vt})

    if not candidates:
        return None, 0.0, ''

    candidates.sort(key=lambda c: -c['score'])
    best = candidates[0]
    return best['value'], best['score'], best['source']

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Electricity Bill Analyzer - PaddleOCR')
    parser.add_argument('image', help='Path to bill image')
    args = parser.parse_args()

    print('\n' + '='*60)
    print('ELECTRICITY BILL ANALYZER -- PaddleOCR')
    print('='*60 + '\n')

    lines, full_text = run_ocr(args.image)

    print('\n[OCR TEXT]')
    print('-'*50)
    print(full_text)
    print('-'*50 + '\n')

    amount, a_conf, a_src = find_value(lines, AMOUNT_KW, AMOUNT_SKIP,
                                        min_val=10, max_val=99999, prefer_largest=False)
    units,  u_conf, u_src = find_value(lines, UNITS_KW,  UNITS_SKIP,
                                        min_val=1,  max_val=9999,  prefer_largest=False)
    rate,   r_conf, r_src = find_value(lines, RATE_KW,   RATE_SKIP,
                                        min_val=0.5, max_val=25.0, prefer_largest=False)

    # Fallback: estimate rate from amount/units
    if rate is None and amount and units and units > 0:
        rate = round(amount / units, 2)
        r_conf = 0.4
        r_src  = 'estimated from amount/units'

    print('='*60)
    print('RESULTS')
    print('='*60)
    print(f'  Total Amount  : Rs. {amount or "Not found"}  (conf: {round(a_conf,2)}) [{a_src[:60]}]')
    print(f'  Total Units   : {units or "Not found"} kWh  (conf: {round(u_conf,2)}) [{u_src[:60]}]')
    print(f'  Cost Per Unit : Rs. {rate or "Not found"}  (conf: {round(r_conf,2)}) [{r_src[:60]}]')
    print('='*60 + '\n')

if __name__ == '__main__':
    main()
