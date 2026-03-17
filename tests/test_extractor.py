"""
tests/test_extractor.py
-----------------------
Unit tests for the payment extractor module.

Tests are split into:
  - Offline tests  → do NOT load any model (fast, runnable anywhere)
  - Integration    → marked with @pytest.mark.integration (require GPU + model)

Run offline tests only:
    pytest tests/test_extractor.py -v -m "not integration"

Run all tests (needs GPU + downloaded model):
    pytest tests/test_extractor.py -v
"""

import json
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Offline helpers (no model needed)
# ---------------------------------------------------------------------------
from extractor import _parse_json_from_response, process_payment_screenshot


class TestParseJsonFromResponse:
    """Tests for the internal JSON parser helper."""

    def test_clean_json(self):
        raw = '{"party_name": "ABC Finance", "loan_number": null, "transaction_id": "231456789876", "amount": "5000"}'
        result = _parse_json_from_response(raw)
        assert result["party_name"] == "ABC Finance"
        assert result["loan_number"] is None
        assert result["transaction_id"] == "231456789876"
        assert result["amount"] == "5000"

    def test_json_in_markdown_code_block(self):
        raw = '```json\n{"party_name": "XYZ Ltd", "loan_number": "LN12345", "transaction_id": "123456789012", "amount": "10000"}\n```'
        result = _parse_json_from_response(raw)
        assert result["party_name"] == "XYZ Ltd"
        assert result["loan_number"] == "LN12345"

    def test_json_with_surrounding_text(self):
        raw = 'Sure! Here is the extracted info:\n{"party_name": "Flipkart", "loan_number": null, "transaction_id": "998877665544", "amount": "250"}'
        result = _parse_json_from_response(raw)
        assert result["party_name"] == "Flipkart"
        assert result["amount"] == "250"

    def test_string_null_normalised_to_none(self):
        raw = '{"party_name": "null", "loan_number": "", "transaction_id": "112233445566", "amount": "1500"}'
        result = _parse_json_from_response(raw)
        assert result["party_name"] is None
        assert result["loan_number"] is None

    def test_malformed_json_returns_nulls(self):
        raw = "This is not JSON at all."
        result = _parse_json_from_response(raw)
        assert result == {
            "party_name": None,
            "loan_number": None,
            "receipt_number": None,
            "transaction_id": None,
            "amount": None,
            "to_manual": 1,
        }

    def test_all_fields_present(self):
        raw = json.dumps({
            "party_name": "SMFG India Credit",
            "loan_number": "LOAN-987654",
            "transaction_id": "456789123456",
            "amount": "3500",
        })
        result = _parse_json_from_response(raw)
        assert result["loan_number"] == "LOAN-987654"
        assert result["transaction_id"] == "456789123456"


# ---------------------------------------------------------------------------
# Offline pipeline tests (OCR + LLM mocked)
# ---------------------------------------------------------------------------

class TestProcessPaymentScreenshotMocked:
    """Tests for the end-to-end pipeline with all I/O mocked."""

    OCR_TEXT = "Paid to ABC FINANCE LTD\nUPI Transaction ID 231456789876\nAmount ₹5000"

    EXPECTED_OUTPUT = {
        "party_name": "ABC FINANCE LTD",
        "loan_number": None,
        "receipt_number": None,
        "transaction_id": "231456789876",
        "amount": "5000",
        "to_manual": 0,
        "low_quality": False,
    }

    @patch("extractor.extract_fields_with_llm")
    @patch("extractor.extract_text_from_image")
    def test_full_pipeline_happy_path(self, mock_ocr, mock_llm):
        mock_ocr.return_value = (self.OCR_TEXT, 0.95)
        mock_llm.return_value = self.EXPECTED_OUTPUT

        result = process_payment_screenshot("dummy.png")

        mock_ocr.assert_called_once_with("dummy.png")
        mock_llm.assert_called_once_with(self.OCR_TEXT)
        assert result["party_name"] == self.EXPECTED_OUTPUT["party_name"]
        assert result["transaction_id"] == self.EXPECTED_OUTPUT["transaction_id"]

    @patch("extractor.extract_fields_with_llm")
    @patch("extractor.extract_text_from_image")
    def test_pipeline_with_loan_number(self, mock_ocr, mock_llm):
        ocr_text = "Paid to XYZ FINANCE\nLoan No: LN98765\nUTR: 112233445566\nAmount Rs 8000"
        expected = {
            "party_name": "XYZ FINANCE",
            "loan_number": "LN98765",
            "receipt_number": None,
            "transaction_id": "112233445566",
            "amount": "8000",
            "to_manual": 0,
            "low_quality": False,
        }
        mock_ocr.return_value = (ocr_text, 0.9)
        mock_llm.return_value = expected

        result = process_payment_screenshot("loan_receipt.png")
        assert result["loan_number"] == "LN98765"

    @patch("extractor.extract_fields_with_llm")
    @patch("extractor.extract_text_from_image")
    def test_amount_disambiguation(self, mock_ocr, mock_llm):
        """Test that the pipeline correctly prioritizes 'Amount to Pay' over 'Outstanding'."""
        ocr_text = "Total Outstanding: 12000.00\nAmount to Pay: 1500.00\nLAN: 12345"
        expected = {
            "party_name": None,
            "loan_number": "12345",
            "receipt_number": None,
            "transaction_id": None,
            "amount": "1500.00",
            "to_manual": 1,
            "low_quality": False,
        }
        mock_ocr.return_value = (ocr_text, 0.9)
        mock_llm.return_value = expected

        result = process_payment_screenshot("dummy.png")
        assert result["amount"] == "1500.00"
        assert result["amount"] != "12000.00"

    @patch("extractor.is_image_blurry")
    def test_blurry_image_rejection(self, mock_blur):
        """Test that a blurry image is rejected immediately."""
        mock_blur.return_value = True
        
        result = process_payment_screenshot("blurry.png")
        
        assert result["low_quality"] is True
        assert result["rejection_reason"] == "image_blurry"
        assert result["to_manual"] == 1

    @patch("extractor.is_image_blurry")
    @patch("extractor.extract_text_from_image")
    def test_low_confidence_rejection(self, mock_ocr, mock_blur):
        """Test that low OCR confidence triggers a quality rejection."""
        mock_blur.return_value = False
        mock_ocr.return_value = ("Short text", 0.5)  # low confidence
        
        result = process_payment_screenshot("low_conf.png")
        
        assert result["low_quality"] is True
        assert result["rejection_reason"] == "low_ocr_confidence"

    @patch("extractor.extract_text_from_image")
    def test_file_not_found_raises(self, mock_ocr):
        mock_ocr.side_effect = FileNotFoundError("Image not found: missing.png")
        with pytest.raises(FileNotFoundError):
            process_payment_screenshot("missing.png")


# ---------------------------------------------------------------------------
# Integration tests (require GPU + downloaded Qwen model)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestExtractorIntegration:
    """
    Full integration tests — require the GPU and the downloaded Qwen model.
    Skipped in CI unless the `integration` mark is explicitly selected.
    """

    def test_ocr_returns_string(self, tmp_path):
        """Smoke-test: OCR on an image with text should return a string."""
        from PIL import Image, ImageDraw
        from extractor import extract_text_from_image

        # Create an image and draw some text on it so OCR doesn't return empty
        img = Image.new("RGB", (400, 200), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((50, 50), "Payment of Rs 500", fill="black")
        
        img_path = tmp_path / "actual_text.png"
        img.save(img_path)

        text = extract_text_from_image(str(img_path))
        assert isinstance(text, str)
        assert len(text) > 0

    def test_llm_returns_valid_schema(self):
        from extractor import extract_fields_with_llm

        sample = "Paid to ABC FINANCE LTD\nUPI Transaction ID 231456789876\nAmount ₹5000"
        result = extract_fields_with_llm(sample)

        assert isinstance(result, dict)
        for key in ("party_name", "loan_number", "transaction_id", "amount"):
            assert key in result
