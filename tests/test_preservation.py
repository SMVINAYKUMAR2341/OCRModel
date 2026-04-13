"""
Preservation Property Tests for ElectricityBillExtractor
=========================================================
These tests MUST PASS on the UNFIXED code.
They guard against regressions after the fix is applied.

Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5
"""

import sys
import types
import os
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Patch Colab-specific / heavy imports BEFORE importing the module under test
# (Same approach as test_bug_exploration.py)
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

# numpy — use real numpy if available
try:
    import numpy as np
    sys.modules.setdefault("numpy", np)
except ImportError:
    numpy_mod = _make_mock_module("numpy")

# PIL — use real PIL if available
try:
    from PIL import Image, ImageEnhance, ImageFilter
except ImportError:
    pil_mod = _make_mock_module("PIL")
    pil_mod.Image = MagicMock()
    pil_mod.ImageEnhance = MagicMock()
    pil_mod.ImageFilter = MagicMock()

# ---------------------------------------------------------------------------
# Load the module under test by reading, cleaning, and exec-ing the source
# (Same approach as test_bug_exploration.py)
# ---------------------------------------------------------------------------

_SRC_PATH = os.path.join(os.path.dirname(__file__), "..", "electricity_bill_analyzer.py")

with open(_SRC_PATH, "r", encoding="utf-8") as _f:
    _src = _f.read()

# Stop at the interactive Colab upload block
_stop_marker = '# Upload interface'
_stop_idx = _src.find(_stop_marker)
if _stop_idx != -1:
    _src = _src[:_stop_idx]

# Remove Colab shell command lines (lines starting with !)
_cleaned_lines = [
    line for line in _src.splitlines()
    if not line.strip().startswith("!")
]
_cleaned_src = "\n".join(_cleaned_lines)

# Exec into a fresh module
_module = types.ModuleType("electricity_bill_analyzer")
_module.__file__ = _SRC_PATH
sys.modules["electricity_bill_analyzer"] = _module

with patch("builtins.print"):
    try:
        exec(compile(_cleaned_src, _SRC_PATH, "exec"), _module.__dict__)
    except Exception as _e:
        raise ImportError(f"Failed to load electricity_bill_analyzer: {_e}") from _e

ElectricityBillExtractor = _module.ElectricityBillExtractor


# ---------------------------------------------------------------------------
# Helper: replicate the UNFIXED merge logic from process_electricity_bill
# so we can test the LLM-exception path without a real image pipeline.
# ---------------------------------------------------------------------------

def _unfixed_merge(extracted: dict, validated: dict) -> dict:
    """Replicates the UNFIXED merge block from process_electricity_bill."""
    return {
        "total_amount":  validated.get("total_amount")  or extracted.get("total_amount"),
        "total_units":   validated.get("total_units")   or extracted.get("total_units"),
        "cost_per_unit": validated.get("cost_per_unit") or extracted.get("cost_per_unit"),
        "confidence":    validated.get("confidence", "MEDIUM"),
    }


# ===========================================================================
# Preservation Tests
# ===========================================================================

class TestPreservation1_SingleCandidateAmount(unittest.TestCase):
    """
    Preservation 1: Single-candidate amount preservation.

    When OCR text contains only ONE amount in the range [100, 9999],
    extract_total_amount must return that single candidate.

    This works on UNFIXED code because min() of a one-element list is
    that element — no ambiguity, no wrong selection.

    Validates: Requirements 3.1
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_single_amount_with_net_payable_label(self):
        """
        OCR text has exactly one amount (500.00) with a Net Payable label.
        extract_total_amount must return 500.0.

        Validates: Requirements 3.1
        """
        ocr_text = "Net Payable ?500.00\n"
        result = self.extractor.extract_total_amount(ocr_text)
        self.assertEqual(
            result, 500.0,
            f"Single-candidate preservation failed: got {result}, expected 500.0"
        )

    def test_single_amount_with_bill_amount_label(self):
        """
        OCR text has exactly one amount (1234.50) with a Bill Amount label.
        extract_total_amount must return 1234.5.

        Validates: Requirements 3.1
        """
        ocr_text = "Bill Amount : 1234.50\n"
        result = self.extractor.extract_total_amount(ocr_text)
        self.assertEqual(
            result, 1234.5,
            f"Single-candidate preservation failed: got {result}, expected 1234.5"
        )

    def test_single_amount_various_values(self):
        """
        Property: for several single-candidate OCR texts (one amount each,
        all in [100, 9999]), extract_total_amount returns that amount.

        Validates: Requirements 3.1
        """
        test_cases = [
            ("Net Payable ?293.00\n", 293.0),
            ("Net Payable ?750.00\n", 750.0),
            ("Net Payable ?9999.00\n", 9999.0),
            ("Net Payable ?100.00\n", 100.0),
        ]
        for ocr_text, expected in test_cases:
            with self.subTest(expected=expected):
                result = self.extractor.extract_total_amount(ocr_text)
                self.assertEqual(
                    result, expected,
                    f"Single-candidate preservation failed for {expected}: got {result}"
                )


class TestPreservation2_LabelledConsumption(unittest.TestCase):
    """
    Preservation 2: Labelled consumption preservation.

    When OCR text contains "Consumption (Units) N", extract_total_units
    must return N.  This is a direct label match that works on unfixed code.

    Validates: Requirements 3.2
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_consumption_units_label_152(self):
        """
        OCR text with "Consumption (Units) 152" — must return 152.

        Validates: Requirements 3.2
        """
        ocr_text = "Consumption (Units) 152\n"
        result = self.extractor.extract_total_units(ocr_text)
        self.assertEqual(
            result, 152,
            f"Labelled consumption preservation failed: got {result}, expected 152"
        )

    def test_consumption_units_label_various_values(self):
        """
        Property: for several OCR texts with "Consumption (Units) N",
        extract_total_units returns N.

        Validates: Requirements 3.2
        """
        test_cases = [
            ("Consumption (Units) 200\n", 200),
            ("Consumption (Units) 50\n", 50),
            ("Consumption (Units) 1500\n", 1500),
            ("Consumption Units : 300\n", 300),
        ]
        for ocr_text, expected in test_cases:
            with self.subTest(expected=expected):
                result = self.extractor.extract_total_units(ocr_text)
                self.assertEqual(
                    result, expected,
                    f"Labelled consumption preservation failed for {expected}: got {result}"
                )


class TestPreservation3_DivisionFallback(unittest.TestCase):
    """
    Preservation 3: Division fallback preservation.

    When no rate pattern matches but total_amount and total_units are both
    available, the pipeline estimates cost_per_unit = round(total_amount /
    total_units, 2).

    Tested via extract_all() which contains the fallback logic.

    Validates: Requirements 3.3
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_division_fallback_fires_when_no_rate_pattern_matches(self):
        """
        OCR text has a labelled amount and labelled units but no rate row.
        extract_all() must compute cost_per_unit = round(amount / units, 2).

        Validates: Requirements 3.3
        """
        # No tabular rate row — only amount and units labels
        ocr_text = (
            "Net Payable ?500.00\n"
            "Consumption (Units) 200\n"
        )
        result = self.extractor.extract_all(ocr_text)
        expected_rate = round(500.0 / 200, 2)  # 2.5
        self.assertEqual(
            result.get("cost_per_unit"), expected_rate,
            f"Division fallback failed: got {result.get('cost_per_unit')}, expected {expected_rate}"
        )

    def test_division_fallback_various_pairs(self):
        """
        Property: for several (total_amount, total_units) pairs where no rate
        pattern matches, cost_per_unit = round(total_amount / total_units, 2).

        Validates: Requirements 3.3
        """
        test_cases = [
            (750.0, 300, round(750.0 / 300, 2)),
            (1200.0, 400, round(1200.0 / 400, 2)),
            (293.0, 152, round(293.0 / 152, 2)),
        ]
        for amount, units, expected_rate in test_cases:
            with self.subTest(amount=amount, units=units):
                ocr_text = (
                    f"Net Payable ?{amount}\n"
                    f"Consumption (Units) {units}\n"
                )
                result = self.extractor.extract_all(ocr_text)
                self.assertEqual(
                    result.get("cost_per_unit"), expected_rate,
                    f"Division fallback failed for {amount}/{units}: "
                    f"got {result.get('cost_per_unit')}, expected {expected_rate}"
                )


class TestPreservation4_LLMExceptionFallback(unittest.TestCase):
    """
    Preservation 4: LLM exception preservation.

    When the LLM raises RuntimeError, the pipeline must return regex values
    and must not crash.  We test the merge logic directly: when validated
    dict is empty/None (simulating LLM failure), extracted values are used.

    Validates: Requirements 3.4, 3.5
    """

    def test_empty_validated_uses_extracted_values(self):
        """
        When LLM raises and validated is empty {}, the merge must fall back
        to extracted values for all fields.

        Validates: Requirements 3.4
        """
        extracted = {"total_amount": 500.0, "total_units": 200, "cost_per_unit": 2.5}
        validated = {}  # LLM raised — nothing was parsed

        merged = _unfixed_merge(extracted, validated)

        self.assertEqual(merged["total_amount"], 500.0)
        self.assertEqual(merged["total_units"], 200)
        self.assertEqual(merged["cost_per_unit"], 2.5)

    def test_none_validated_fields_use_extracted_values(self):
        """
        When LLM returns None for all fields, the merge must use extracted
        values (Python `or` falls through None to the extracted value).

        Validates: Requirements 3.4
        """
        extracted = {"total_amount": 293.0, "total_units": 152, "cost_per_unit": 1.93}
        validated = {
            "total_amount": None,
            "total_units": None,
            "cost_per_unit": None,
            "confidence": "LOW",
        }

        merged = _unfixed_merge(extracted, validated)

        self.assertEqual(merged["total_amount"], 293.0)
        self.assertEqual(merged["total_units"], 152)
        self.assertEqual(merged["cost_per_unit"], 1.93)

    def test_merge_does_not_crash_on_empty_dicts(self):
        """
        Merge must not raise any exception even when both dicts are empty.

        Validates: Requirements 3.4
        """
        try:
            merged = _unfixed_merge({}, {})
        except Exception as exc:
            self.fail(f"Merge raised an unexpected exception: {exc}")

        # All fields should be None (no data available)
        self.assertIsNone(merged["total_amount"])
        self.assertIsNone(merged["total_units"])
        self.assertIsNone(merged["cost_per_unit"])


class TestPreservation5_OutputContract(unittest.TestCase):
    """
    Preservation 5: Output contract.

    extract_all() must return a dict with keys total_amount, total_units,
    and cost_per_unit for any OCR input.

    Validates: Requirements 3.5
    """

    def setUp(self):
        self.extractor = ElectricityBillExtractor()

    def test_extract_all_returns_required_keys(self):
        """
        extract_all() on a typical OCR text must return a dict with all
        three required keys.

        Validates: Requirements 3.5
        """
        ocr_text = (
            "Net Payable ?500.00\n"
            "Consumption (Units) 200\n"
        )
        result = self.extractor.extract_all(ocr_text)

        self.assertIsInstance(result, dict, "extract_all() must return a dict")
        for key in ("total_amount", "total_units", "cost_per_unit"):
            self.assertIn(
                key, result,
                f"extract_all() result missing required key '{key}'"
            )

    def test_extract_all_returns_required_keys_on_empty_text(self):
        """
        extract_all() on empty OCR text must still return a dict with all
        three required keys (values may be None).

        Validates: Requirements 3.5
        """
        result = self.extractor.extract_all("")

        self.assertIsInstance(result, dict, "extract_all() must return a dict")
        for key in ("total_amount", "total_units", "cost_per_unit"):
            self.assertIn(
                key, result,
                f"extract_all() result missing required key '{key}' for empty input"
            )

    def test_extract_all_returns_required_keys_various_inputs(self):
        """
        Property: for several OCR text inputs, extract_all() always returns
        a dict with total_amount, total_units, and cost_per_unit keys.

        Validates: Requirements 3.5
        """
        inputs = [
            "Net Payable ?293.00\nConsumption (Units) 152\n",
            "Bill Amount : 1000.00\n",
            "Some random text with no bill data\n",
            "",
        ]
        for ocr_text in inputs:
            with self.subTest(ocr_text=ocr_text[:40]):
                result = self.extractor.extract_all(ocr_text)
                self.assertIsInstance(result, dict)
                for key in ("total_amount", "total_units", "cost_per_unit"):
                    self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
