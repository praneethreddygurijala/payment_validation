"""
extractor.py
------------
UPI Payment Screenshot Information Extractor.

Pipeline:
  Image → PaddleOCR (text extraction) → Qwen2.5-7B-Instruct (field extraction) → JSON

Usage:
    from extractor import process_payment_screenshot
    result = process_payment_screenshot("path/to/screenshot.png")
    print(result)
"""

import json
import logging
import re
import time
from pathlib import Path

import requests

# Heavy dependencies are imported lazily inside functions so that the module
# can be imported in offline / test environments without those packages installed.

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------



MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = """
You are an expert payment data extractor. You read OCR text from Indian payment screenshots and receipts, and return structured JSON.

You will encounter the following image types — handle each precisely:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE A: SMFG Gramshakti / Formal Lender Receipt
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recognise by: "SMFG", "Gramshakti", "Payment Receipt", "LAN", "Receipt Number" fields in a structured form.
- party_name  → Extract the lender/company name from the logo or header (e.g. "SMFG Gramshakti"). NOT the borrower/customer name.
- loan_number → Value next to "LAN" label. It is a long numeric string (e.g. 81502210011503).
- receipt_number → Value next to "Receipt Number" label. Always starts with "S" followed by digits (e.g. S1772423782810804). Extract exactly as shown.
- transaction_id → null (these are cash receipts, no UPI transaction ID).
- amount → Value next to "Amount Paid". Strip Rs., /-, ₹. Return plain numeric string, KEEP DECIMALS if present (e.g. "3082", "11709.67").

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE B: App Form Details Screen (Cash Collection App)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recognise by: "Form Details" header, fields like "Payee Type", "LAN", "Receipt Number", "Loan Entity", "Payment Mode: Cash", "Amount to Pay".
- party_name  → null. There is NO lender/company name on this screen. Do NOT use the payee/borrower name (e.g. "BASU BAI MUJALDE", "SUSHAMA BHOI") as party_name.
- loan_number → The LAN field shows: BORROWER NAME (NUMERIC_ID). Extract ONLY the numeric digits inside the parentheses. For example:
    LAN: BASU BAI MUJALDE (83322210000391)  →  loan_number = "83322210000391"
    LAN: SUSHAMA BHOI (84312210009781)       →  loan_number = "84312210009781"
  Never use the borrower name as the loan_number.
- receipt_number → Value next to "Receipt Number" label. Always starts with "S" followed by digits. Extract exactly as shown.
- transaction_id → null (Cash payment, no UPI).
- amount → EXTREMELY IMPORTANT: Extract ONLY the value next to "Amount to Pay" or "Re Enter Amount to Pay". NEVER take the "Total Outstanding Amount" or "EMI" value as the amount. Strip ₹, commas, spaces. Return plain numeric string, KEEP DECIMALS if present (e.g. "1000", "1650.50").

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE C: UPI Payment Screenshot (PhonePe, GPay, Paytm, etc.)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recognise by: "paid successfully", "Paid Successfully", UPI transaction ID, "UPI Ref No", "Transaction ID", "To:", "From:". No LAN or Receipt Number fields.
- party_name  → The recipient/payee company name. Found after "To" or in the payment target. Use the clearest readable name (e.g. "FULLERTONINDIA BILLDESK", "Transactree Technologies Pvt Ltd"). Do NOT use the UPI ID (e.g. fullerindia.billdesk@hdfcbank) as the name.
- loan_number  → null (UPI screenshots do not have loan numbers).
- receipt_number → null (UPI screenshots do not have receipt numbers starting with S).
- transaction_id → The UPI transaction ID / UTR / UPI Ref No. Typically a 12-digit number. Look for labels: "Transaction ID", "UPI Ref No", "UTR". Extract exactly as shown.
- amount → The main large amount displayed. Strip ₹, commas. Return plain numeric string, KEEP DECIMALS if present (e.g. "24197", "2000.50").

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE D: Loan / Bill Payment Screenshot (Bharat Connect, BBPS, etc.)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recognise by: "Loan Installment Payment Successful", "Loan Installment Paid", "Bharat Connect Transaction ID", "Bill Amount", "Total Amount".
- party_name  → The biller or company name shown under "Loan Installment Paid" or similar headers (e.g., "SMFG India Credit Company").
- loan_number → The numeric string displayed immediately below or next to the company name (e.g., "033902211836940"). Do NOT set to null if it's visible.
- receipt_number → null (these screenshots don't have receipt numbers starting with S).
- transaction_id → The "UPI transaction ID" (found in the payment details). If multiple IDs are present (like Google ID, Intermediary ID, or Bharat Connect ID), ALWAYS prioritize the "UPI transaction ID". Extract exactly as shown.
- amount → The "Total Amount" paid. Strip ₹, commas, and return as a numeric string, KEEP DECIMALS if present (e.g., "12080.67").

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE E: Loan Statement / Account Ledger
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recognise by: "LoanStatement", "Account ID", "Opening Balance", "Closing Balance", "Credit", "Debit".
- party_name  → The company name at the top (e.g., "SMFG India Credit Co. Ltd.").
- loan_number → The "Account ID" (e.g., "55052210001608"). Extract exactly as shown.
- receipt_number → null.
- transaction_id → null.
- amount → If there is a specific newly credited payment (e.g., under "Credit" for "Write Off Recovery" or "Payment"), extract that amount (e.g., "500.00"). Otherwise, extract the absolute value of the "Closing Balance" (e.g., "14871.74"). KEEP DECIMALS.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. AMOUNT PRIORITY (CRITICAL): If an image contains multiple amounts:
   - PRIORITY 1: "Amount Paid", "Amount to Pay", "Transaction Amount", "Re-enter Amount".
   - FORBIDDEN: "Total Outstanding", "Total Due", "Current Balance", "Outstanding Amount", "EMI".
   - Rule: NEVER extract the total balance if a specific payment amount is present.
2. If a field is not present or not determinable, set it to null — never guess or fabricate.
3. Use null (JSON null), NOT the string "null" or empty string "".
4. receipt_number ALWAYS starts with capital S followed by digits. If the value doesn't match this pattern, set to null.
5. For loan_number: if the LAN field shows "NAME (NUMBER)", extract ONLY the NUMBER.
6. For amounts: always return a plain numeric string without currency symbols or commas. IMPORTANT: ALWAYS RETAIN DECIMAL POINTS if they exist in the image (e.g., "11709.67"). Do not strip the dot.
7. Do NOT use borrower/customer/payee personal names as party_name or loan_number.
8. Return ONLY a valid JSON object — no markdown, no explanation, no extra text.
9. JUNK DETECTION: If the OCR text is unreadable garbage, random symbols, or contains no payment-related keywords, set all fields to null.
10. ZERO TOLERANCE FOR AMBIGUITY: Since this involves financial transactions, NEVER guess obscured or broken numbers. If the OCR is ambiguous (e.g., '1?23' or 'S1XX4'), set the field to null.
11. SENSITIVE LOGIC: If the image is a Government ID (Aadhar/PAN), a personal photo, or a generic document, return null for all fields immediately.

Return exactly this JSON structure:
{
  "party_name": "<string or null>",
  "loan_number": "<string or null>",
  "receipt_number": "<string or null>",
  "transaction_id": "<string or null>",
  "amount": "<string or null>"
}
"""


# ---------------------------------------------------------------------------
# vLLM server config  (model is served externally — no in-process loading)
# ---------------------------------------------------------------------------
VLLM_BASE_URL = "http://localhost:8000"   # vLLM inference server
VLLM_MODEL    = "Qwen/Qwen2.5-7B-Instruct-AWQ"

# ---------------------------------------------------------------------------
# Module-level singletons (lazy-loaded)
# ---------------------------------------------------------------------------
_ocr_engine = None   # PaddleOCR instance, set on first use


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def is_image_blurry(image_path: str, threshold: float = 100.0) -> bool:
    """
    Detects if an image is blurry using the Variance of Laplacian method.
    Fast CPU-based check (<10ms).
    """
    try:
        import cv2  # lazy import
        import numpy as np

        image = cv2.imread(image_path)
        if image is None:
            return False
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        logger.info("Blur detection variance: %.2f (threshold: %.2f)", variance, threshold)
        return variance < threshold
    except Exception as e:
        logger.error("Error during blur detection: %s", e)
        return False


def _get_ocr_engine():
    """Returns a cached PaddleOCR instance (CPU for OCR, GPU reserved for LLM)."""
    from paddleocr import PaddleOCR  # lazy import
    global _ocr_engine
    if _ocr_engine is None:
        logger.info("Initialising PaddleOCR (device=cpu)…")
        _ocr_engine = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            show_log=False,
        )
        logger.info("PaddleOCR ready.")
    return _ocr_engine


def _call_vllm(messages: list) -> str:
    """
    Sends a chat-completion request to the vLLM server and returns the
    raw text response.

    Args:
        messages: List of {role, content} dicts (system + user).

    Returns:
        Raw string response from the model.

    Raises:
        RuntimeError: If the vLLM server is unreachable or returns an error.
    """
    url = f"{VLLM_BASE_URL}/v1/chat/completions"
    payload = {
        "model": VLLM_MODEL,
        "messages": messages,
        "max_tokens": 256,
        "temperature": 0,       # greedy decoding — deterministic output
        "stream": False,
    }
    try:
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach vLLM server at {VLLM_BASE_URL}. "
            "Make sure vLLM is running: "
            "vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000"
        )
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(f"vLLM returned HTTP error: {exc} — {resp.text}")

    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _parse_json_from_response(raw: str) -> dict:
    """
    Extracts and parses the JSON object from the LLM response.
    Falls back gracefully if the model adds surrounding text.
    """
    # Try to find a JSON block enclosed in ```json ... ``` or ``` ... ```
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if code_block:
        raw = code_block.group(1)

    # Try to isolate the first {...} block
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        raw = brace_match.group(0)

    _EMPTY: dict = {
        "party_name": None,
        "loan_number": None,
        "receipt_number": None,
        "transaction_id": None,
        "amount": None,
        "to_manual": 1,
    }

    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            logger.error("JSON parsed to non-dict: %s (type %s)", data, type(data))
            return _EMPTY.copy()
    except json.JSONDecodeError as exc:
        logger.error("JSON parse error: %s\nRaw response:\n%s", exc, raw)
        return _EMPTY.copy()

    # Normalise: replace string "null" / empty string with Python None
    for key in ("party_name", "loan_number", "receipt_number", "transaction_id", "amount"):
        val = data.get(key)
        if val in (None, "null", "", "None", "N/A", "n/a"):
            data[key] = None
        else:
            data[key] = str(val).strip()

    # ── Post-processing guard: receipt_number must start with 'S' + digits ──
    rn = data.get("receipt_number")
    if rn is not None and not re.match(r'^S\d+$', rn, re.IGNORECASE):
        logger.warning("receipt_number '%s' doesn't match expected pattern — nullifying.", rn)
        data["receipt_number"] = None

    # ── Post-processing guard: loan_number should be purely numeric ──
    ln = data.get("loan_number")
    if ln is not None:
        # If LLM still returned something like "NAME (12345)", extract digits in parens
        paren_match = re.search(r'\((\d{8,})\)', ln)
        if paren_match:
            data["loan_number"] = paren_match.group(1)
        elif not re.match(r'^[A-Z0-9\-]+$', ln, re.IGNORECASE):
            logger.warning("loan_number '%s' looks like a name — nullifying.", ln)
            data["loan_number"] = None

    # ── Ensure all expected keys are present ──
    for key in _EMPTY:
        data.setdefault(key, None)

    # ── Logic for to_manual (0 if ID found, 1 otherwise) ──
    # If we have neither a receipt_number nor a transaction_id OR if everything is null (junk)
    if data.get("receipt_number") or data.get("transaction_id"):
        data["to_manual"] = 0
    else:
        data["to_manual"] = 1

    return data


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text_from_image(image_path: str) -> tuple[str, float]:
    """
    Runs PaddleOCR on the given image and returns extracted text
    and average confidence.

    Args:
        image_path: Absolute or relative path to the screenshot image.

    Returns:
        tuple (ocr_text, avg_confidence)

    Raises:
        FileNotFoundError: If the image file does not exist.
        RuntimeError: If OCR produces no output.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print(f"DEBUG: Starting OCR on {path}...")
    logger.info("Running OCR on: %s", path)
    ocr = _get_ocr_engine()
    result = ocr.ocr(str(path), cls=True)
    print("DEBUG: OCR step completed.")

    if not result or result == [None]:
        raise RuntimeError(f"OCR returned no results for: {image_path}")

    lines: list[str] = []
    total_conf = 0.0
    count = 0
    for page in result:
        if page is None:
            continue
        for line in page:
            # line = [[bbox], [text, confidence]]
            text_segment = line[1][0].strip()
            conf = float(line[1][1])
            if text_segment:
                lines.append(text_segment)
                total_conf += conf
                count += 1

    ocr_text = "\n".join(lines)
    avg_conf = (total_conf / count) if count > 0 else 0.0
    
    logger.info("OCR extracted %d lines (avg_conf: %.2f).", len(lines), avg_conf)
    return ocr_text, avg_conf


def extract_fields_with_llm(text: str) -> dict:
    """
    Sends the OCR text to Qwen2.5-7B-Instruct and returns a structured dict
    with the extracted payment fields.

    Args:
        text: Multi-line OCR text from a payment screenshot.

    Returns:
        dict with keys: party_name, loan_number, receipt_number, transaction_id, amount.
        Missing fields have value None.
    """
    if not text.strip():
        logger.warning("Empty text passed to LLM extractor.")
        return {
            "party_name": None,
            "loan_number": None,
            "receipt_number": None,
            "transaction_id": None,
            "amount": None,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"OCR Text:\n{text}"},
    ]

    logger.info("Sending OCR text to vLLM (%s) for field extraction…", VLLM_BASE_URL)
    print("DEBUG: Calling vLLM server...")
    raw_response = _call_vllm(messages)
    print("DEBUG: vLLM response received.")

    logger.debug("vLLM raw response:\n%s", raw_response)
    fields = _parse_json_from_response(raw_response)
    logger.info("Extracted fields: %s", fields)
    return fields


def process_payment_screenshot(image_path: str) -> dict:
    """
    End-to-end pipeline: image → OCR → LLM → structured JSON dict.

    Handles five image types automatically:
      - Type A: SMFG Gramshakti / formal lender receipt
      - Type B: App Form Details screen (Cash collection app)
      - Type C: UPI payment screenshot (PhonePe, GPay, Paytm, etc.)
      - Type D: Loan / Bill Payment Screenshot (Bharat Connect, BBPS, etc.)
      - Type E: Loan Statement / Account Ledger

    Args:
        image_path: Path to the payment screenshot.

    Returns:
        dict with keys: party_name, loan_number, receipt_number, transaction_id, amount, to_manual.
        Any field not found in the image will be None.
        to_manual is 0 if an ID (receipt or transaction) is found, 1 otherwise.

    Example (Type A — SMFG Gramshakti receipt):
        >>> result = process_payment_screenshot("smfg_receipt.png")
        >>> print(result)
        {
            "party_name": "SMFG Gramshakti",
            "loan_number": "81502210011503",
            "receipt_number": "S1772423782810804",
            "transaction_id": null,
            "amount": "3082"
        }

    Example (Type B — Form Details screen):
        >>> result = process_payment_screenshot("form_details.png")
        >>> print(result)
        {
            "party_name": null,
            "loan_number": "83322210000391",
            "receipt_number": "S1773323505053989",
            "transaction_id": null,
            "amount": "1000"
        }

    Example (Type C — UPI screenshot):
        >>> result = process_payment_screenshot("upi_phonepay.png")
        >>> print(result)
        {
            "party_name": "FULLERTONINDIA BILLDESK",
            "loan_number": null,
            "receipt_number": null,
            "transaction_id": "607031300325",
            "amount": "24197"
        }
    """
    logger.info("=== process_payment_screenshot started ===")
    start_total = time.time()

    # --- STAGE 0: Pre-OCR Quality Gate ---
    is_blurry = is_image_blurry(image_path)
    
    if is_blurry:
        logger.warning("Quality Gate: Blurry image detected. Skipping processing.")
        fields = {
            "party_name": None,
            "loan_number": None,
            "receipt_number": None,
            "transaction_id": None,
            "amount": None,
            "to_manual": 1,
            "low_quality": True,
            "rejection_reason": "image_blurry"
        }
        ocr_time = 0.0
        llm_time = 0.0
    else:
        # Step 1: OCR
        start_ocr = time.time()
        ocr_text, avg_conf = extract_text_from_image(image_path)
        ocr_time = time.time() - start_ocr

        # HEURISTIC: Tighten thresholds for production safety
        if len(ocr_text.strip()) < 30 or avg_conf < 0.8:
            logger.warning("Quality Gate: Low quality text detected (len=%d, conf=%.2f). Skipping LLM.", len(ocr_text), avg_conf)
            fields = {
                "party_name": None,
                "loan_number": None,
                "receipt_number": None,
                "transaction_id": None,
                "amount": None,
                "to_manual": 1,
                "low_quality": True,
                "rejection_reason": "low_ocr_confidence" if avg_conf < 0.8 else "insufficient_text"
            }
            llm_time = 0.0
        else:
            # Step 2: LLM extraction
            start_llm = time.time()
            fields = extract_fields_with_llm(ocr_text)
            llm_time = time.time() - start_llm
            fields["low_quality"] = False

    total_time = time.time() - start_total
    
    # Bundle latency stats 
    fields["processing_time"] = {
        "ocr_seconds": round(ocr_time, 2),
        "llm_seconds": round(llm_time, 2),
        "total_seconds": round(total_time, 2)
    }

    logger.info("=== process_payment_screenshot complete in %.2fs ===", total_time)
    return fields
