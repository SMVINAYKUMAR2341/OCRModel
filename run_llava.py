"""
Electricity Bill Analyzer -- LLaVA Vision Model (local, fully offline)
Model: llava-hf/llava-v1.6-mistral-7b-hf (float16, GPU+CPU offload)
Cache: D:\\AITVTU PROJECT

Usage:
    python bill/run_llava.py <path_to_bill_image>
"""

import sys
import os
import re
import argparse
import warnings

# Force UTF-8 stdout on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from PIL import Image
import torch

CACHE_DIR = r"D:\AITVTU PROJECT"
MODEL_ID  = "llava-hf/llava-v1.6-mistral-7b-hf"

PROMPT = (
    "[INST] <image>\n"
    "This is an electricity bill. Extract these three values:\n"
    "1. Total Amount / Net Payable (final rupee amount the customer must pay)\n"
    "2. Total Units Consumed (kWh)\n"
    "3. Cost Per Unit / Rate Per Unit (Rs per kWh)\n\n"
    "Reply ONLY in this exact format:\n"
    "TOTAL_AMOUNT: <number or NOT_FOUND>\n"
    "TOTAL_UNITS: <number or NOT_FOUND>\n"
    "COST_PER_UNIT: <number or NOT_FOUND>\n"
    "CONFIDENCE: <HIGH or MEDIUM or LOW>\n"
    "[/INST]"
)


def load_model():
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

    print("[*] Loading processor from cache...")
    processor = LlavaNextProcessor.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_DIR,
        use_fast=True,
    )

    print("[*] Loading model weights (float16, auto device map)...")
    print("    GPU VRAM: 6.4GB  -- layers will spill to CPU RAM as needed")

    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        cache_dir=CACHE_DIR,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("[OK] Model ready\n")
    return processor, model


def extract(image_path, processor, model):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=PROMPT,
        images=image,
        return_tensors="pt",
    )
    # Move inputs to same device as model
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    n = inputs["input_ids"].shape[1]
    return processor.decode(out[0][n:], skip_special_tokens=True).strip()


def parse(response):
    result = {}
    for key, pat in [
        ("total_amount",  r"TOTAL_AMOUNT:\s*([0-9.,]+|NOT_FOUND)"),
        ("total_units",   r"TOTAL_UNITS:\s*([0-9.,]+|NOT_FOUND)"),
        ("cost_per_unit", r"COST_PER_UNIT:\s*([0-9.,]+|NOT_FOUND)"),
    ]:
        m = re.search(pat, response, re.IGNORECASE)
        if m:
            v = m.group(1).strip()
            result[key] = float(v.replace(",", "")) if v != "NOT_FOUND" else None
        else:
            result[key] = None
    m = re.search(r"CONFIDENCE:\s*(HIGH|MEDIUM|LOW)", response, re.IGNORECASE)
    result["confidence"] = m.group(1) if m else "MEDIUM"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to bill image")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("ELECTRICITY BILL ANALYZER -- LLaVA-1.6 VISION")
    print("="*60 + "\n")

    processor, model = load_model()

    print(f"[IMG] {args.image}")
    response = extract(args.image, processor, model)

    print("\n[MODEL OUTPUT]")
    print("-"*40)
    print(response)
    print("-"*40 + "\n")

    r = parse(response)
    print("="*60)
    print("RESULTS")
    print("="*60)
    print(f"  Total Amount  : Rs. {r['total_amount'] or 'Not found'}")
    print(f"  Total Units   : {r['total_units'] or 'Not found'} kWh")
    print(f"  Cost Per Unit : Rs. {r['cost_per_unit'] or 'Not found'}")
    print(f"  Confidence    : {r['confidence']}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
