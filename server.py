"""
server.py
---------
Production FastAPI server for UPI Payment Screenshot Extraction.
Model is loaded ONCE on startup and stays hot in VRAM.
"""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

# Import our extraction module. OCR is lazy-loaded; LLM is served by vLLM externally.
from extractor import _get_ocr_engine, process_payment_screenshot

# --- API Key Setup ---
# Set your API key via environment variable, e.g.:
# export API_KEY="my-super-secret-key"
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)

def get_api_key(api_key_header: str = Security(api_key_header)):
    expected_api_key = os.environ.get("API_KEY", "default-dev-key")
    if api_key_header != expected_api_key:
        raise HTTPException(status_code=403, detail="Could not validate credentials")
    return api_key_header

# --- Server Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    On startup, warm up PaddleOCR so it's ready for the first request.
    The LLM (Qwen2.5-7B) is served by vLLM externally — already hot in VRAM.
    """
    print("🚀 Starting up: Loading PaddleOCR...")
    _get_ocr_engine()
    print("✅ PaddleOCR ready! vLLM is serving the LLM externally on port 8000.")
    yield


app = FastAPI(
    title="UPI Extraction API",
    description="Extracts structured fields from UPI payment screenshots using OCR and LLM.",
    lifespan=lifespan,
)


@app.post("/extract")
async def extract_payment_info(
    file: UploadFile = File(...),
    api_key: str = Depends(get_api_key)
):
    """
    Accepts an uploaded image file, saves it to a temporary path,
    runs the hot extraction pipeline, and returns the JSON result.
    Requires X-API-Key header.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    # Save uploaded file to a temporary location
    try:
        print(f"DEBUG: Received request for file: {file.filename}")
        suffix = Path(file.filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        print(f"DEBUG: File saved to temp path: {tmp_path}")
    except Exception as e:
        print(f"DEBUG: Failed to save file: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    try:
        # Run the blazing fast hot-loaded pipeline
        print("DEBUG: Executing process_payment_screenshot...")
        result = process_payment_screenshot(tmp_path)
        print("DEBUG: process_payment_screenshot returned successfully.")
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    
    finally:
        # Clean up the temp file
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn
    # Bind to 0.0.0.0 so we can reach it from outside
    # Run with 1 worker because the 15GB model can only be loaded once per GPU
    uvicorn.run("server:app", host="0.0.0.0", port=8080, workers=1)
