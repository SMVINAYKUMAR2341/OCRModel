"""
Flask web server for Electricity Bill Analyzer.
Run with:
    "D:\\AITVTU PROJECT\\electricity-bill-ocr\\venv\\Scripts\\python.exe" bill/app.py
Open: http://localhost:5000
"""

import os, re, tempfile, warnings
warnings.filterwarnings('ignore')
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

from flask import Flask, request, jsonify, send_from_directory
import cv2, numpy as np
from PIL import Image

app = Flask(__name__, static_folder='static')

# ── OCR singleton ─────────────────────────────────────────────────────────────
_ocr = None
def get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(lang='en', use_doc_orientation_classify=False,
                         use_doc_unwarping=False, use_textline_orientation=False)
    return _ocr

# ── Helpers ───────────────────────────────────────────────────────────────────
def norm(text):
    return text.lower().strip()

def all_nums(text):
    nums = []
    for m in re.finditer(r'[\d,]+(?:\.\d+)?', re.sub(r'[^\d.,]', ' ', text)):
        try: nums.append(float(m.group().replace(',', '')))
        except: pass
    return nums

def signed_num(text):
    m = re.search(r'(-?\s*[\d,]+(?:\.\d+)?)', text.strip())
    if m:
        try: return float(m.group(1).replace(' ', '').replace(',', ''))
        except: pass
    return None

# ── Keywords ──────────────────────────────────────────────────────────────────
UNITS_KW  = ['consumption','consumplion','conumon','conumption','consump',
              'units consumed','total units','kwh','kw h',
              'units used','billed unit','energy consumed',
              'consumption(units)','consumption(unils)',
              'consumplion(units)','consumplion(unils)',
              'conumon(un','conumption(unit',
              'units adjusted','billed consumption']
UNITS_SKIP = ['meter','reading','previous','present','serial','account','history',
               'entitlement','average','sanctioned']

RATE_KW   = ['rate per unit','cost per unit','energy charge','tariff','per unit',
              'rs/unit','unit rate','charge per unit','energy charges','unit rate',
              'energy rate','amount = "b"','rate']
RATE_SKIP = ['tax','duty','fee','subsidy','surcharge','total','fixed','ppac',
             'slab','adjustment','purchase','kva','deposit','security',
             'minimum','penalty','misc','green','excess','metering']

AMOUNT_SKIP = ['arrear','rebate','discount','subsidy','advance','sub total',
               'subtotal','sub-total','security','interest','penalty']

# Priority tiers — highest first
AMOUNT_TIERS = [
    ['net amount payable', 'net payable', 'nel payable'],
    ['bill amount payable', 'amount payable', 'total amount due', 'amount due'],
    ['payable amount', 'payable by due date', 'payable by due', 'net billed payable'],
    ['bill amount', 'grand total', 'final amount'],
    ['cur.demand payable', 'current demand payable', 'demand payable'],
    ['total charges', 'total amount', 'net amount'],
    ['arrear amount', 'arrmont'],  # PVVNL uses "arrmont" in OCR
]

# ── Spatial helpers ───────────────────────────────────────────────────────────
def bbox_center(bbox):
    if not bbox or len(bbox) < 4: return None, None, 20
    ky = sum(p[1] for p in bbox) / 4
    kx = sum(p[0] for p in bbox) / 4
    kh = max(abs(bbox[2][1] - bbox[0][1]), 20)
    return ky, kx, kh

def spatial_candidates(lines, kline, min_val, max_val):
    kt = norm(kline['text'])
    ky, kx, kh = bbox_center(kline.get('bbox', []))
    if ky is None: return []
    cands = []
    for vline in lines:
        if vline is kline: continue
        vt = norm(vline['text'])
        m = re.search(r'(-?\s*[\d,]+(?:\.\d+)?)', vt)
        if not m: continue
        try: val = float(m.group(1).replace(' ', '').replace(',', ''))
        except: continue
        if not (min_val <= abs(val) <= max_val): continue
        vy, vx, _ = bbox_center(vline.get('bbox', []))
        if vy is None: continue
        if abs(vy - ky) < kh * 1.2 and vx > kx:
            cands.append({'value': val, 'score': 0.9, 'source': kt + ' -> ' + vt})
        elif 0 < (vy - ky) < kh * 6:
            cands.append({'value': val, 'score': 0.6, 'source': kt + ' -> ' + vt})
    return cands

# ── Amount extraction ─────────────────────────────────────────────────────────
def find_amount(lines):
    # Pass 0: same-line scan for high-priority keywords (handles NDMC/PVVNL header boxes)
    for kw_list in AMOUNT_TIERS[:4]:
        for line in lines:
            t = norm(line['text'])
            if not any(kw in t for kw in kw_list): continue
            if any(sk in t for sk in AMOUNT_SKIP): continue
            # grab ALL numbers on the line including negatives
            nums = re.findall(r'-\s*[\d,]+(?:\.\d+)?|[\d,]+(?:\.\d+)?', t)
            for n in reversed(nums):
                try:
                    val = float(n.replace(' ', '').replace(',', ''))
                    if abs(val) >= 10:
                        return val, 0.95, t
                except: pass

    # Pass 0b: check the line AFTER a net payable keyword line
    # Also handles garbled patterns like "Nel Payable 7-295.00" on same line
    lines_list = list(lines)
    for i, line in enumerate(lines_list):
        t = norm(line['text'])
        if not any(kw in t for kw in ['net payable', 'nel payable', 'net amount payable']):
            continue
        if any(sk in t for sk in AMOUNT_SKIP): continue

        # Handle "7-295.00" style — find negative number even if prefixed with garbage digit
        m = re.search(r'\d*-\s*([\d,]+(?:\.\d+)?)', t)
        if m:
            try:
                val = -float(m.group(1).replace(',', ''))
                if abs(val) >= 10:
                    return val, 0.93, t
            except: pass

        # Check next 1-2 lines for a number
        for j in range(1, 3):
            if i + j >= len(lines_list): break
            next_t = norm(lines_list[i + j]['text'])
            m2 = re.search(r'(-?\s*[\d,]+(?:\.\d+)?)', next_t)
            if m2:
                try:
                    val = float(m2.group(1).replace(' ', '').replace(',', ''))
                    if abs(val) >= 10:
                        return val, 0.92, t + ' -> ' + next_t
                except: pass

    # Pass 1: all tiers with spatial fallback
    for kw_list in AMOUNT_TIERS:
        cands = []
        for line in lines:
            t = norm(line['text'])
            if not any(kw in t for kw in kw_list): continue
            if any(sk in t for sk in AMOUNT_SKIP): continue
            # same-line
            m = re.search(r'(-?\s*[\d,]+(?:\.\d+)?)\s*$', t)
            if m:
                try:
                    val = float(m.group(1).replace(' ', '').replace(',', ''))
                    cands.append({'value': val, 'score': 1.0, 'source': t})
                    continue
                except: pass
            # spatial
            cands.extend(spatial_candidates(lines, line, 10, 99999))
        if cands:
            cands.sort(key=lambda c: -c['score'])
            b = cands[0]
            return b['value'], b['score'], b['source']
    return None, 0.0, ''

# ── Generic field extraction ──────────────────────────────────────────────────
def find_value(lines, keywords, skips, min_val, max_val):
    cands = []
    for line in lines:
        t = norm(line['text'])
        if not any(kw in t for kw in keywords): continue
        if any(sk in t for sk in skips): continue
        nums = [n for n in all_nums(t) if min_val <= n <= max_val]
        if nums:
            cands.append({'value': nums[-1], 'score': 1.0, 'source': t})

    if not cands:
        for line in lines:
            t = norm(line['text'])
            if not any(kw in t for kw in keywords): continue
            if any(sk in t for sk in skips): continue
            cands.extend(spatial_candidates(lines, line, min_val, max_val))

    if not cands: return None, 0.0, ''
    cands.sort(key=lambda c: -c['score'])
    b = cands[0]
    return b['value'], b['score'], b['source']

# ── Smart image preprocessing ─────────────────────────────────────────────────

def _preprocess_for_ocr(img):
    """Upscale and enhance contrast. Returns best-rotated version."""
    # Upscale if too small
    h, w = img.shape[:2]
    if w < 1200 or h < 1200:
        scale = max(1200/w, 1200/h)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)

    # Enhance contrast using CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # Sharpen
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img = cv2.filter2D(img, -1, kernel)
    return img


def _score_ocr_text(text):
    """Score OCR text quality — more bill keywords = better rotation."""
    keywords = ['consumption', 'payable', 'units', 'charges', 'amount',
                'bill', 'energy', 'net', 'total', 'tariff', 'meter',
                'subsidy', 'arrear', 'demand', 'rate', 'kwh']
    text_lower = text.lower()
    score = sum(text_lower.count(kw) for kw in keywords)
    # Also reward lines with numbers (more structured = better)
    score += len(re.findall(r'\d+\.\d+', text)) * 2
    return score


def _best_rotation(img, ocr_engine):
    """Try all 4 rotations, return the one with best OCR score."""
    rotations = [
        ('0',   img),
        ('90',  cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ('180', cv2.rotate(img, cv2.ROTATE_180)),
        ('270', cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    best_img   = img
    best_score = -1
    best_lines = []
    best_text  = ''

    for label, rotated in rotations:
        try:
            results = ocr_engine.predict(rotated)
            lines = []
            for result in results:
                for i, text in enumerate(result.get('rec_texts', [])):
                    conf = float(result['rec_scores'][i]) if i < len(result.get('rec_scores', [])) else 0.0
                    bbox = result['dt_polys'][i].tolist() if i < len(result.get('dt_polys', [])) else []
                    lines.append({'text': text, 'confidence': conf, 'bbox': bbox})
            full_text = '\n'.join(l['text'] for l in lines)
            score = _score_ocr_text(full_text)
            if score > best_score:
                best_score = score
                best_img   = rotated
                best_lines = lines
                best_text  = full_text
        except Exception:
            continue

    return best_img, best_lines, best_text


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'Empty filename'}), 400

    suffix = os.path.splitext(f.filename)[1] or '.jpg'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp.name); tmp_path = tmp.name

    try:
        img = cv2.imread(tmp_path)
        if img is None:
            img = cv2.cvtColor(np.array(Image.open(tmp_path).convert('RGB')), cv2.COLOR_RGB2BGR)

        # ── Smart preprocessing: upscale, enhance ────────────────────────────
        img = _preprocess_for_ocr(img)

        # ── Try all 4 rotations, pick best OCR result ─────────────────────────
        _, lines, full_text = _best_rotation(img, get_ocr())

        amount, a_conf, _ = find_amount(lines)
        units,  u_conf, _ = find_value(lines, UNITS_KW,  UNITS_SKIP, 1, 9999)
        rate,   r_conf, _ = find_value(lines, RATE_KW,   RATE_SKIP,  1.0, 20.0)
        # Reject integer rates like 3, 8 — must be a true decimal (e.g. 8.00, 5.80)
        if rate is not None and rate == int(rate):
            rate = None
            r_conf = 0.0

        # Fallback: scan all lines for decimal rates near rate keywords
        if rate is None or rate > 20.0:
            for line in lines:
                t = norm(line['text'])
                if any(kw in t for kw in ['rate','per unit','energy charge','unit rate']):
                    if any(sk in t for sk in RATE_SKIP):
                        continue
                    # Must be a proper decimal (e.g. 8.00, 5.80) not an integer like 3
                    candidates_r = []
                    for n in all_nums(t):
                        s = str(n)
                        if 1.0 <= n <= 20.0 and ('.' in s) and n != int(n):
                            candidates_r.append(n)
                    if candidates_r:
                        rate = min(candidates_r)
                        r_conf = 0.7
                        break
        cur_d,  cd_conf,_ = find_value(lines,
            ['cur.demand payable','current demand payable','demand payable'],
            ['arrear','subsidy'], -99999, 99999)

        # Meter-reading fallback for units if keyword match failed
        if units is None:
            meter_nums = []
            for n in re.findall(r'\b(\d{4,6}(?:\.\d+)?)\b', full_text):
                try:
                    v = float(n)
                    if 1000 <= v <= 999999:
                        meter_nums.append(v)
                except: pass
            for i in range(len(meter_nums)):
                for j in range(i+1, min(i+6, len(meter_nums))):
                    diff = abs(meter_nums[i] - meter_nums[j])
                    if 10 <= diff <= 2000:
                        units = diff; u_conf = 0.5
                        break
                if units: break

        # Cur.Demand Payable: OCR often garbles "₹ 0.00" as "70.00"
        # If the value looks like a garbled zero (e.g. 70.0, 700.0 but bill amount is 0),
        # cross-check: if Bill Amount(1-2) is 0 and cur_d > 0 and cur_d < 100, likely misread
        full_lower = full_text.lower()
        if cur_d and cur_d > 0 and cur_d < 200:
            # Check if "bill amount(1-2)" or "bill ameunt(1-2)" shows 0.00
            if re.search(r'bill\s*am[eo]un[lt]\s*\(1-2\)[^\d]*0\.00', full_lower):
                cur_d = 0.0

        if rate is None and amount and units and units > 0:
            rate = round(amount / units, 2); r_conf = 0.4

        return jsonify({
            'net_payable':   amount,
            'cur_demand':    cur_d,
            'total_units':   units,
            'cost_per_unit': rate,
            'confidence': {
                'net_payable':   round(a_conf, 2),
                'total_units':   round(u_conf, 2),
                'cost_per_unit': round(r_conf, 2),
                'cur_demand':    round(cd_conf, 2),
            },
            'ocr_text': full_text,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)

if __name__ == '__main__':
    print("Starting Electricity Bill Analyzer...")
    print("Open http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
