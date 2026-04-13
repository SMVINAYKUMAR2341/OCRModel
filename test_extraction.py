import os, sys, re
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
sys.path.insert(0, 'bill')

# Simulate the OCR lines from the pasted text
ocr_text = """Jone   e eoa Dad DD /ELECTRICITY BILL
Account Dekails
DVL72100
3776958
1126121
D S MANUUNATH-S-H M HALLI562110
LTI
JKW+0HP
21/06/2023
67.0
74.0
10/03/2026 -10/04/2026
10/04/2026
1126121264100004
13891.000
13819.0
1
Consumption(Units) 72.000
1.000KW
0.0
72.0
0
Fixed Charges (Unil. Rale. Amount) 1.0x1.0 145.0 145.00
de Enargy Charges (Unil. Rate. Anount) 72.0 5.8 417.60
FPPCA Charges (Unil. Rale, Aml) 72.0 0.47 33.84
P & G Surcharge(GOK Portion) (Unil. Rale, Aml) 72.0 0.36 25.92
Tax @ 9.0% 37.58
Sub-Tolal-1 659.94
Gruha Jyothi Subsidy
Fixed Charges (Unil. Rale. Amounl) 1.0x1.0 145.0 145.00
Energy Charges (Unil. Rale. Amount) 72.0 5.8 417.60
FPPCA Charges (Unil. Rale. Aml) 72.0 0.47 33.84
P & G Surcharge(GOK Portion) (Unit. Rale, Aml) 72.0 0.36 25.92
Tax @ 9.0% 37.58
Sub-Tolal-2 659.94
Bill Ameunl(1-2) 0.00
Ex.Load/MD Penally (Unil. Rate, Amt) 0.00 0.00 0.00
PF Penally 0.000
interes! 0.00
Cur.Demand Payable 70.00
Arrear -295.00
Nel Payable 7 -295.00
Due Date 24/04/2026
Last Paid Ameunt 19.0
Last Paid Dale 2025-04-21"""

# Build fake lines (no bbox)
lines = [{'text': t.strip(), 'confidence': 0.9, 'bbox': []} 
         for t in ocr_text.splitlines() if t.strip()]

# Import extraction functions from app
import importlib.util
spec = importlib.util.spec_from_file_location("app", "bill/app.py")
# Can't import app directly due to flask/paddle, so inline the logic

def norm(text): return text.lower().strip()
def all_nums(text):
    nums = []
    for m in re.finditer(r'[\d,]+(?:\.\d+)?', re.sub(r'[^\d.,]', ' ', text)):
        try: nums.append(float(m.group().replace(',', '')))
        except: pass
    return nums

UNITS_KW  = ['consumption','units consumed','total units','kwh','kw h','units used',
              'billed unit','energy consumed','consumption(units)','consumption(unils)',
              'units adjusted','billed consumption']
UNITS_SKIP = ['meter','reading','previous','present','serial','account','history',
               'entitlement','average','sanctioned']

RATE_KW   = ['rate per unit','cost per unit','energy charge','tariff','per unit',
              'rs/unit','unit rate','charge per unit','energy charges','unit rate',
              'energy rate','amount = "b"','rate']
RATE_SKIP = ['tax','duty','fee','subsidy','surcharge','total','fixed','ppac',
             'slab','adjustment','purchase','kva','deposit','security',
             'minimum','penalty','misc','green','excess','metering']

print("=== UNITS TEST ===")
for line in lines:
    t = norm(line['text'])
    kw_match = any(kw in t for kw in UNITS_KW)
    skip_match = any(sk in t for sk in UNITS_SKIP)
    if kw_match:
        nums = [n for n in all_nums(t) if 1 <= n <= 9999]
        print(f"  KW_MATCH: '{t[:60]}' | skip={skip_match} | nums={nums}")

print("\n=== RATE TEST ===")
for line in lines:
    t = norm(line['text'])
    kw_match = any(kw in t for kw in RATE_KW)
    skip_match = any(sk in t for sk in RATE_SKIP)
    if kw_match:
        nums = [n for n in all_nums(t) if 1.0 <= n <= 20.0]
        print(f"  KW_MATCH: '{t[:60]}' | skip={skip_match} | nums={nums}")
