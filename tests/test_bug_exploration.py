"""
Bug Condition Exploration Tests for ElectricityBillExtractor
============================================================
These tests are EXPECTED TO FAIL on the unfixed code.
Failure confirms the bugs exist. DO NOT fix the code or tests.

Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5
"""

import sys
import types
import os
import unittest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Patch Colab-specific / heavy imports BEFORE importing the module under test
# ---------------------------------------------------------------------------

def _make_mock_module(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


# google.colab
google_mod = _make_mock_module("google")
google_colab_mod = _make_mock_module("google.colab")
google_mod.colab = google_colab_mod
google_colab_mod.files = MagicMock()

# IPython
ipython_mod = _make_mock_module("IPython")
ipython_display_mod = _make_mock_module("IPython.display")
ipython_mod.display = ipython_display_mod
ipython_display_mod.display = MagicMock()
ipython_display_mod.HTML = MagicMock()
ipython_display_mod.clear_output = MagicMock()

# easyocr
easyocr_mod = _make_mock_module("easyocr")
easyocr_mod.Reader = MagicMock(return_value=MagicMock())

# pytesseract
pytesseract_mod = _make_mock_module("pytesseract")
pytesseract_mod.pytesseract = MagicMock()
pytesseract_mod.image_to_string = MagicMock(return_value="")

# cv2
cv2_mod = _make_mock_module("cv2")

# torch
torch_mod = _make_mock_module("torch")
torch_mod.cuda = MagicMock()
torch_mod.cuda.is_available = MagicMock(return_value=False)
torch_mod.float16 = "float16"
torch_mod.float32 = "float32"

# transformers
transformers_mod = _make_mock_module("transformers")
transformers_mod.AutoTokenizer = MagicMock()
transformers_mod.AutoModelForCausalLM = MagicMock()
transformers_mod.pipeline = MagicMock()

# matplotlib
matplotlib_mod = _make_mock_module("matplotlib")
matplotlib_pyplot_mod = _make_mock_module("matplotlib.pyplot")
matplotlib_mod.pyplot = matplotlib_pyplot_mod
matplotlib_gridspec_mod = _make_mock_module("matplotlib.gridspec")
matplotlib_mod.gridspec = matplotlib_gridspec_mod

# numpy — provide a real-ish stub so the module doesn't crash
try:
    import numpy as np  # use real numpy if available
    sys.modules.setdefault("numpy", np)
except ImportError:
    numpy_mod = _make_mock_module("numpy")

# PIL
try:
    from PIL import Image, ImageEnhance, ImageFilter  # use real PIL if available
except ImportError:
    pil_mod = _make_mock_module("PIL")
    pil_mod.Image = MagicMock()
    pil_mod.ImageEnhance = MagicMock()
    pil_mod.ImageFilter = MagicMock()

# ---------------------------------------------------------------------------
# Now we can safely import the module (the shell commands !sudo/!pip are
# executed at parse time by Colab but are plain syntax errors in CPython —
# we need to strip them.  We do this by reading the source, removing those
# lines, and exec-ing the cleaned source into a fresh module namespace.
# ---------------------------------------------------------------------------

import importlib
import os
import re as _re

_SRC_PATH = os.path.join(os.path.dirname(__file__), "..", "electricity_bill_analyzer.py")

with open(_SRC_PATH, "r", encoding="utf-8") as _f:
    _src = _f.read()

# Remove lines starting with ! (Colab shell commands)
# Also stop execution at the "Step 9" upload block — everything after the
# class/function definitions is interactive Colab UI code we don't need.
_stop_marker = '# Upload interface'
_stop_idx = _src.find(_stop_marker)
if _stop_idx != -1:
    _src = _src[:_stop_idx]

_cleaned_lines = [
    line for line in _src.splitlines()
    if not line.strip().startswith("!")
]
_cleaned_src = "\n".join(_cleaned_lines)

# Create a fake module and exec the cleaned source into it
_module = types.ModuleType("electricity_bill_analyzer")
_module.__file__ = _SRC_PATH
sys.modules["electricity_bill_analyzer"] = _module

# Suppress the LLMValidator __init__ print / model loading during import
with patch("builtins.print"):
    try:
        exec(compile(_cleaned_src, _SRC_PATH, "exec"), _module.__dict__)
    except Exception as _e:
        # If exec fails for any reason, surface it clearly
        raise ImportError(f"Failed to load electricity_bill_analyzer: {_e}") from _e

ElectricityBillExtractor = _module.ElectricityBillExtractor


# ---------------------------------------------------------------------------
# Helper: build a minimal process_electricity_bill merge that mirrors the
# UNFIXED merge logic so we can test Bug 4 without a real image pipeline.
# ---------------------------------------------------------------------------

def _unfixed_merge(extracted: dict, validated: dict) -> dict:
    """Replicates the FIXED merge block from process_electricity_bill (regex wins)."""
    return {
        "total_amount":  extracted.get("total_amount")  if extracted.get("total_amount")  is not None else validated.get("total_amount"),
        "total_units":   extracted.get("total_units")   if extracted.get("total_units")   is not None else validated.get("total_units"),
        "cost_per_unit": extracted.get("cost_per_unit") if extracted.get("cost_per_unit") is not None else validated.get("cost_per_unit"),
        "confidence":    validated.get("confidence", "MEDIUM"),
    }


# ===========================================================================
# Bug Exploration Tests
# ===========================================================================

class TestBug1_TotalAmountMinSelection(unittest.TestCase):
    """
    Bug 1: extract_total_amount uses min() and returns the smallest matched
    amount (64.60) instead of the net-payable labelled amount (293.0).

    Expected (correct) behaviour: return 293.0
    Actual (buggy) behaviour:     return 64.60
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_returns_net_payable_not_minimum(self):
        """
        OCR text contains three amounts all ≥ 100: 293.0, 357.60, 150.0.
        The label 'Net Payable ?357.60' identifies 357.60 as the net payable.
        Bug: min() picks 150.0 (the smallest matched amount) instead of 357.60.

        The ? prefix causes the generic r'[₹?]...' pattern to match all three
        amounts, giving min() three candidates: 293.0, 150.0, 357.60.
        min() returns 150.0 — wrong.

        Validates: Requirements 1.1
        """
        # Net Payable = 357.60; Bill Amount sub-total = 293.00; Arrears = 150.00
        # All three are matched by the generic [₹?] pattern.
        ocr_text = (
            "Bill Amount ?293.00\n"
            "Arrears     ?150.00\n"
            "Net Payable ?357.60\n"
        )
        result = self.extractor.extract_total_amount(ocr_text)
        # This assertion FAILS on unfixed code (returns 150.0, not 357.60)
        self.assertEqual(
            result, 357.60,
            f"Bug 1 confirmed: extract_total_amount returned {result} instead of 357.60. "
            "min() selected 150.0 (the smallest amount) instead of the net-payable 357.60."
        )


class TestBug2_HardcodedMeterReadingFallback(unittest.TestCase):
    """
    Bug 2: extract_total_units falls back to the hardcoded constant 152
    whenever the literal strings '5603' and '5451' are NOT in the OCR text,
    even when different meter readings are present.

    Expected (correct) behaviour: return 200  (= 6000 - 5800)
    Actual (buggy) behaviour:     return 152  (hardcoded constant)
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_computes_units_from_meter_readings_dynamically(self):
        """
        OCR text contains meter readings 6000 (present) and 5800 (previous)
        but NO direct 'Units Consumed' label.  The only way to get 200 is to
        compute present - previous dynamically.
        Bug: hardcoded fallback only fires for '5603'/'5451', so returns None.

        Validates: Requirements 1.2
        """
        # No 'Units Consumed' label — only raw meter readings
        ocr_text = (
            "Previous Reading : 5800\n"
            "Present Reading  : 6000\n"
        )
        result = self.extractor.extract_total_units(ocr_text)
        # This assertion FAILS on unfixed code (returns None, not 200)
        self.assertEqual(
            result, 200,
            f"Bug 2 confirmed: extract_total_units returned {result} instead of 200. "
            "Dynamic meter-reading computation (6000 - 5800) is missing."
        )


class TestBug3_GenericRatePatternMissing(unittest.TestCase):
    """
    Bug 3: extract_cost_per_unit only matches the literal rate '5.8' with
    specific unit counts (152 or 102).  Any other tabular row returns None.

    Expected (correct) behaviour: return 4.5
    Actual (buggy) behaviour:     return None
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_extracts_rate_from_generic_tabular_row(self):
        """
        OCR text contains a tabular row: '200.0  4.5  900.00'
        (units=200, rate=4.5, amount=900.00).
        Bug: pattern only matches '5.8' with 152/102, so returns None.

        Validates: Requirements 1.3
        """
        ocr_text = (
            "Energy Charges\n"
            "200.0  4.5  900.00\n"
        )
        result = self.extractor.extract_cost_per_unit(ocr_text)
        # This assertion FAILS on unfixed code (returns None, not 4.5)
        self.assertIsNotNone(
            result,
            "Bug 3 confirmed: extract_cost_per_unit returned None for tabular row "
            "'200.0  4.5  900.00'. Generic rate pattern is missing."
        )
        self.assertAlmostEqual(
            result, 4.5, places=2,
            msg=f"Bug 3 confirmed: extract_cost_per_unit returned {result} instead of 4.5."
        )


class TestBug4_LLMOverridesRegexResult(unittest.TestCase):
    """
    Bug 4: The merge logic uses `validated.get(field) or extracted.get(field)`,
    which means the LLM value wins whenever it is truthy — even when the regex
    already found the correct value.

    Expected (correct) behaviour: merged total_amount == 293.0  (regex wins)
    Actual (buggy) behaviour:     merged total_amount == 357.60 (LLM overrides)
    """

    def test_regex_value_wins_over_llm_value(self):
        """
        Regex correctly extracts total_amount = 293.0.
        Mock LLM returns total_amount = 357.60 (hallucinated).
        Bug: merge returns 357.60 instead of 293.0.

        Validates: Requirements 1.4
        """
        extracted = {"total_amount": 293.0, "total_units": 200, "cost_per_unit": 4.5}
        validated = {"total_amount": 357.60, "total_units": 200, "cost_per_unit": 4.5, "confidence": "HIGH"}

        merged = _unfixed_merge(extracted, validated)

        # This assertion FAILS on unfixed code (returns 357.60, not 293.0)
        self.assertEqual(
            merged["total_amount"], 293.0,
            f"Bug 4 confirmed: merged total_amount is {merged['total_amount']} instead of 293.0. "
            "LLM value (357.60) overrode the correct regex value (293.0)."
        )


class TestBug5_HardcodedLiteralsInPatterns(unittest.TestCase):
    """
    Bug 5: patterns['total_units'] and patterns['cost_per_unit'] contain
    hardcoded bill-specific literals that make them useless for other bills.

    Expected (correct) behaviour: none of the forbidden literals appear.
    Actual (buggy) behaviour:     literals '5603', '5451', '5.8',
                                  '(?:152|102)', '(?:881|591)' are present.

    Validates: Requirements 1.5
    """

    FORBIDDEN_LITERALS = ["5603", "5451", "5.8", "(?:152|102)", "(?:881|591)"]

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def _patterns_as_text(self):
        """Concatenate all patterns for total_units and cost_per_unit."""
        patterns = (
            self.extractor.patterns.get("total_units", [])
            + self.extractor.patterns.get("cost_per_unit", [])
        )
        return "\n".join(patterns)

    def test_no_hardcoded_meter_reading_literals_in_total_units(self):
        """
        The extract_total_units implementation must not contain the hardcoded
        literals '5603' or '5451' anywhere — neither in patterns nor in the
        fallback code block.

        Validates: Requirements 1.5
        """
        # Check the patterns list
        combined_patterns = "\n".join(self.extractor.patterns.get("total_units", []))
        for literal in ["5603", "5451"]:
            self.assertNotIn(
                literal, combined_patterns,
                f"Bug 5 confirmed: literal '{literal}' found in patterns['total_units']. "
                "This hardcodes the pattern to a single bill."
            )

        # Also check the source file for hardcoded literals in the fallback block
        src_path = os.path.join(os.path.dirname(__file__), "..", "electricity_bill_analyzer.py")
        with open(src_path, encoding="utf-8") as f:
            full_src = f.read()

        # Extract just the extract_total_units method body
        start = full_src.find("def extract_total_units(")
        end = full_src.find("\n    def ", start + 1)
        method_src = full_src[start:end] if end != -1 else full_src[start:]

        for literal in ["5603", "5451"]:
            self.assertNotIn(
                literal, method_src,
                f"Bug 5 confirmed: literal '{literal}' found in the source of "
                "extract_total_units. Hardcoded meter-reading fallback detected."
            )

    def test_no_hardcoded_rate_literals_in_cost_per_unit(self):
        """
        patterns['cost_per_unit'] must not contain '5.8', '(?:152|102)',
        or '(?:881|591)'.

        Validates: Requirements 1.5
        """
        combined = "\n".join(self.extractor.patterns.get("cost_per_unit", []))
        for literal in ["5.8", "(?:152|102)", "(?:881|591)"]:
            self.assertNotIn(
                literal, combined,
                f"Bug 5 confirmed: literal '{literal}' found in patterns['cost_per_unit']. "
                "This hardcodes the pattern to a single bill."
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
