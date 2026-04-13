"""
Local runner for Electricity Bill Analyzer.
Usage: python bill/run_local.py <path_to_bill_image>

Uses EasyOCR only (no Tesseract required).
LLM validation is skipped by default — pass --llm to enable it (downloads ~600MB).
"""

import sys
import argparse
import re
import warnings
warnings.filterwarnings('ignore')

import cv2
import numpy as np
from PIL import Image
import easyocr

# ── Image Preprocessing ──────────────────────────────────────────────────────

def preprocess_image(image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    height, width = img.shape[:2]
    if width < 1000 or height < 1000:
        scale = max(1000 / width, 1000 / height)
        img = cv2.resize(img, (int(width * scale), int(height * scale)),
                         interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((1, 1), np.uint8)
    morph = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    coords = np.column_stack(np.where(morph > 0))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if 0.5 < abs(angle) < 10:
            h, w = morph.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            morph = cv2.warpAffine(morph, M, (w, h),
                                   flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    return morph

# ── OCR ──────────────────────────────────────────────────────────────────────

def extract_text_easyocr(image, reader):
    if isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image = Image.fromarray(image)
    img_array = np.array(image)
    results = reader.readtext(img_array, detail=1, paragraph=False,
                              width_ths=0.7, height_ths=0.5, batch_size=8)
    results.sort(key=lambda r: (r[0][0][1], r[0][0][0]))
    return '\n'.join([text for (_, text, conf) in results if conf >= 0.3])

def clean_ocr_text(raw_text):
    useful_lines = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        useful_chars = len(re.findall(r'[0-9A-Za-z₹\.\,\:\-\+\/\(\)%]', line))
        if len(line) == 0:
            continue
        if useful_chars / len(line) >= 0.5:
            line = re.sub(r'[ \t]+', ' ', line)
            if re.fullmatch(r'[\-\.\=\*\_\s]+', line):
                continue
            useful_lines.append(line)
    return '\n'.join(useful_lines)

# ── Extractor ────────────────────────────────────────────────────────────────

class ElectricityBillExtractor:
    def __init__(self):
        self.patterns = {
            'total_amount': [
                r'Net\s*Pay(?:able)?\s*[:\-₹?]*\s*([\d,]+\.?\d*)',
                r'Cur(?:rent)?\s*Demand\s*Pay(?:able)?\s*[:\-₹?]*\s*([\d,]+\.?\d*)',
                r'Bill\s*Amount\s*[\(\d\-\)]*\s*[:\-]?\s*([\d,]+\.?\d*)',
                r'Pard\w*\s*[?₹Rs\.]*\s*([\d,]+\.?\d*)',
                r'Wsab\s+([\d,]+\.?\d*)',
                r'Net\s*Pay\w+\s*[?₹Rs\.]*\s*([\d,]+\.?\d*)',
                r'[₹?]\s*([\d]{2,4}(?:\.\d{2})?)\b',
                r'Demand\s*Pay\w*\s*[₹?]?\s*([\d,]+\.?\d*)',
            ],
            'total_units': [
                r'Consumption\s*\(?\s*Units?\s*\)?\s*[:\-]?\s*(\d+)',
                r'eovd[^\d]*([\d]+)',
                r'Consumpl\w+\s*\(Units\)\s*(\d+)',
                r'Units?\s*[:\-]?\s*(\d{2,4})\b',
                r'\bRdq[:\s]+(\d+)',
                r'(?:Constant|Consiant)\s+\w+\s+(\d{2,4})',
            ],
            'cost_per_unit': [
                r'(?:Energy\s*Charg\w*|Dah\w*\s*af\w*\s*abe\w*)[^\d]*([\d]+\.[\d]+)\s+[\d,]+\.?\d*',
                r'\b\d{2,4}\.?\d*\s+(\d+\.\d+)\s+\d{3,5}\.\d{2}\b',
                r'\b(\d+\.\d+)\s+\d{2,4}\.?\d*\s+\d{3,5}\.\d{2}\b',
            ],
        }

    def clean_number(self, text):
        if text is None:
            return None
        try:
            return float(str(text).replace(',', '').replace(' ', '').strip())
        except:
            return None

    def extract_total_amount(self, text):
        candidates = []
        for pattern in self.patterns['total_amount']:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                raw = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
                val = self.clean_number(raw)
                if val and 100 <= val <= 9999:
                    candidates.append((val, match.start()))
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0][0]
        label_pos = None
        for lp in [r'Net\s*Pay(?:able)?', r'Cur(?:rent)?\s*Demand\s*Pay(?:able)?', r'Bill\s*Amount']:
            m = re.search(lp, text, re.IGNORECASE)
            if m:
                label_pos = m.start()
                break
        if label_pos is not None:
            return min(candidates, key=lambda c: abs(c[1] - label_pos))[0]
        return max(candidates, key=lambda c: c[0])[0]

    def extract_total_units(self, text):
        units = []
        for pattern in self.patterns['total_units']:
            for match in re.findall(pattern, text, re.IGNORECASE):
                val = self.clean_number(match[0] if isinstance(match, tuple) else match)
                if val and 10 <= val <= 2000:
                    units.append(val)
        for m in re.finditer(r'\b(\d{4,5})\b[\s\S]{0,60}?\b(\d{4,5})\b', text):
            diff = abs(int(m.group(1)) - int(m.group(2)))
            if 10 <= diff <= 2000:
                units.append(diff)
        return max(set(units), key=units.count) if units else None

    def extract_cost_per_unit(self, text, total_amount=None, total_units=None):
        costs = []
        for pattern in self.patterns['cost_per_unit']:
            for match in re.findall(pattern, text, re.IGNORECASE):
                val = self.clean_number(match[0] if isinstance(match, tuple) else match)
                if val and 1.0 <= val <= 20.0:
                    costs.append(val)
        if total_amount and total_units and total_units > 0:
            calc = round(total_amount / total_units, 2)
            if 1.0 <= calc <= 20.0:
                costs.append(calc)
        return max(set(costs), key=costs.count) if costs else None

    def extract_all(self, text):
        amount = self.extract_total_amount(text)
        units  = self.extract_total_units(text)
        rate   = self.extract_cost_per_unit(text, amount, units)
        if amount and units and not rate and units > 0:
            rate = round(amount / units, 2)
        if rate and units and not amount:
            amount = round(rate * units, 2)
        return {'total_amount': amount, 'total_units': units, 'cost_per_unit': rate}

# ── Optional LLM ─────────────────────────────────────────────────────────────

def load_llm():
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    import torch
    model_name = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
    print('🔄 Loading TinyLlama...')
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map='auto' if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    gen = pipeline('text-generation', model=model, tokenizer=tokenizer,
                   max_new_tokens=150, temperature=0.1, do_sample=True)
    print('✅ LLM loaded')
    return gen

def llm_validate(gen, raw_text, extracted):
    context = raw_text[:2000]
    prompt = (
        f"<|system|>\nYou are an electricity bill expert. Respond ONLY in the format below.\n"
        f"<|user|>\nOCR:\n{context}\n\n"
        f"Extracted: Amount={extracted.get('total_amount','?')}, "
        f"Units={extracted.get('total_units','?')}, Rate={extracted.get('cost_per_unit','?')}\n"
        f"TOTAL_AMOUNT: [number or NOT_FOUND]\nTOTAL_UNITS: [number or NOT_FOUND]\n"
        f"COST_PER_UNIT: [number or NOT_FOUND]\nCONFIDENCE: [HIGH/MEDIUM/LOW]\n<|assistant|>"
    )
    try:
        resp = gen(prompt)[0]['generated_text'].split('<|assistant|>')[-1].strip()
        result = {}
        for key, pat in [('total_amount','TOTAL_AMOUNT'),('total_units','TOTAL_UNITS'),('cost_per_unit','COST_PER_UNIT')]:
            m = re.search(pat + r':\s*([0-9.,]+|NOT_FOUND)', resp, re.IGNORECASE)
            if m:
                v = m.group(1)
                result[key] = float(v.replace(',','')) if v != 'NOT_FOUND' else None
        m = re.search(r'CONFIDENCE:\s*(HIGH|MEDIUM|LOW)', resp, re.IGNORECASE)
        if m:
            result['confidence'] = m.group(1)
        return result
    except Exception as e:
        print(f'LLM error: {e}')
        return {}

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Electricity Bill Analyzer (local)')
    parser.add_argument('image', help='Path to bill image (JPG/PNG/BMP/TIFF)')
    parser.add_argument('--llm', action='store_true', help='Enable LLM validation (downloads ~600MB)')
    parser.add_argument('--gpu', action='store_true', help='Use GPU for EasyOCR')
    args = parser.parse_args()

    print('\n' + '='*60)
    print('🔌 ELECTRICITY BILL ANALYZER — LOCAL RUNNER')
    print('='*60 + '\n')

    print('📸 Loading image...')
    image = Image.open(args.image)
    print(f'   ✓ {image.size[0]}x{image.size[1]} pixels\n')

    print('🔧 Preprocessing...')
    processed = preprocess_image(image)
    print('   ✓ Done\n')

    print('🔄 Loading EasyOCR (first run downloads models ~100MB)...')
    reader = easyocr.Reader(['en'], gpu=args.gpu)
    print('   ✓ EasyOCR ready\n')

    print('🔍 Running OCR...')
    raw_text = extract_text_easyocr(processed, reader)
    raw_text = clean_ocr_text(raw_text)
    print(f'   ✓ Extracted {len(raw_text)} characters\n')

    print('📝 Raw OCR Text:')
    print('-'*50)
    print(raw_text)
    print('-'*50 + '\n')

    print('🎯 Extracting values...')
    extractor = ElectricityBillExtractor()
    extracted = extractor.extract_all(raw_text)

    validated = {}
    if args.llm:
        gen = load_llm()
        validated = llm_validate(gen, raw_text, extracted)

    # Regex wins; LLM fills gaps only
    final = {
        'total_amount':  extracted.get('total_amount')  if extracted.get('total_amount')  is not None else validated.get('total_amount'),
        'total_units':   extracted.get('total_units')   if extracted.get('total_units')   is not None else validated.get('total_units'),
        'cost_per_unit': extracted.get('cost_per_unit') if extracted.get('cost_per_unit') is not None else validated.get('cost_per_unit'),
        'confidence':    validated.get('confidence', 'MEDIUM (regex only)' if not args.llm else 'MEDIUM'),
    }

    print('\n' + '='*60)
    print('📊 RESULTS')
    print('='*60)
    print(f"  💰 Total Amount  : ₹{final['total_amount'] or 'Not found'}")
    print(f"  ⚡ Total Units   : {final['total_units'] or 'Not found'} kWh")
    print(f"  💵 Cost Per Unit : ₹{final['cost_per_unit'] or 'Not found'}")
    print(f"  🎯 Confidence    : {final['confidence']}")
    print('='*60 + '\n')

if __name__ == '__main__':
    main()
