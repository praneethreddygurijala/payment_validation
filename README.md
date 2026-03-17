# 💳 UPI Payment Extraction System

A production-ready, high-performance API for extracting structured data from payment receipts. This system utilizes a hybrid model architecture combining **PaddleOCR** for visual perception and **Qwen2.5-7B** for intelligent data extraction.

---

## 🚀 Key Features

- **Automated Quality Gate**: Integrated pre-OCR blur detection and confidence scoring to ensure data reliability.
- **Multiformat Support**: Intelligent extraction for SME receipts, UPI screenshots (PhonePe, GPay, Paytm), and Loan Statements.
- **GPU Optimized**: Leveraging **NVIDIA Tesla T4** via **vLLM** for blazing-fast inference and continuous batching.
- **Production Safety**: Strict financial disambiguation rules to prioritize actual payment amounts over balances.

## 📖 Documentation

For a deep dive into the system architecture, reliability features, and production safety gates, please refer to:
👉 **[TECHNICAL_SPECIFICATIONS.md](./TECHNICAL_SPECIFICATIONS.md)**

## 🛠 Project Structure

```text
payment_validation/
├── extractor.py          # Core Hybrid Pipeline
├── server.py             # FastAPI REST Interface
├── deploy.sh             # Automated EC2 Deployment
├── requirements.txt      # Dependency Management
├── TECHNICAL_SPECIFICATIONS.md 
└── tests/                # Automated Test Suite
```

## ⚡ Quick Start

### 1. Start the API Server
```bash
python3 server.py --host 0.0.0.0 --port 8080
```

### 2. Test via Documentation (Swagger UI)
Visit: `http://localhost:8080/docs`

### 3. Test via Curl
```bash
curl -X 'POST' \
  'http://localhost:8080/extract' \
  -H 'X-API-Key: default-dev-key' \
  -F 'file=@receipt.png'
```

## ✅ Quality & Testing

The system includes a robust test suite covering JSON parsing, amount disambiguation, and quality gate logic. 

```bash
# Run verified offline tests
python3 -m pytest tests/ -v -m "not integration"
```

---
*Developed for production-scale financial data extraction.*
