# Sentiment-Analysis

Sentiment analysis project powered by Hugging Face `pipeline` (Indonesian RoBERTa) and served through a FastAPI application. The same core functions can also be executed in an offline batch mode to enrich CSV datasets with sentiment labels and metrics.

## Table of Contents
1. Introduction  
2. Features  
3. Requirements  
4. Installation  
5. Usage  
6. API Endpoints  
7. License  

## 1. Introduction
Sentiment analysis is a natural language processing task that determines the polarity of text. This repository focuses on Indonesian chat-conversation data, applying a fine-tuned RoBERTa model with custom cleaning and contrast handling to improve accuracy.

## 2. Features
- Hugging Face `w11wo/indonesian-roberta-base-sentiment-classifier` with automatic CPU/GPU selection.
- FastAPI service complete with OpenAPI/Swagger UI at `/docs` and `/redoc`.
- Dedicated `/sentiment/upload-csv` endpoint for quick experimentation with CSV files.
- Batch CSV pipeline (`main.py`) that logs rich metrics (class distribution, score statistics, confusion matrix).
- Robust text pre-processing including entity stripping, hashtag cleanup, and explicit contrast handling.
- Structured logging to both console and timestamped files under `logs/`.

## 3. Requirements
- Python 3.9+
- pip / virtualenv (recommended)
- PyTorch
- Hugging Face Transformers
- FastAPI & Uvicorn
- Pandas & NumPy
- python-dotenv (loads `.env` for environment-specific overrides)

All runtime dependencies are pinned inside `requirements.txt`.

## 4. Installation
```bash
git clone https://github.com/intinyagroup/sentiment-analysis.git
cd sentiment-analysis
python -m venv .venv && source .venv/bin/activate  # optional but recommended
make install  # installs requirements.txt
```

If you prefer not to use `make`, run `pip install -r requirements.txt` manually.

## 5. Usage

### 5.1 Batch CSV pipeline
1. Place your dataset as `conversations.csv` (or update `main.py` constants).
2. Run the batch processor:
   ```bash
   make batch
   # or: python main.py
   ```
3. Outputs:
   - `conversations_with_sentiment.csv` containing `text`, `cleaned`, `scored_clause`, `label`, `score`.
   - `metrics.json` (or `<output>_metrics.json`) with label distribution, score statistics, and confusion matrix.

Tips:
- Custom paths can be provided by editing the constants near the bottom of `main.py` or by wrapping `analyze_csv` inside your own script.
- Logs are written to `logs/sentiment_analysis_<timestamp>.log` for traceability.

### 5.2 FastAPI service
1. Start the API (auto-reloads in dev mode):
   ```bash
   make api
   # alias: make run
   # manual: uvicorn api:app --reload
   ```
2. Visit `http://127.0.0.1:5000/docs` for the Swagger UI or `http://127.0.0.1:5000/redoc` for the ReDoc view.
3. Use the `/sentiment`, `/sentiment/batch`, or `/sentiment/upload-csv` endpoints to score text.

Environment variables:
- `API_BASE_URL` (optional) can be defined in `.env` for logging or downstream integrations.

### 5.3 Convenience Make targets
- `make install` – install project dependencies.
- `make batch` – run the CSV enrichment pipeline (`python main.py`).
- `make api` / `make run` – launch FastAPI via Uvicorn (`api:app`).
- `make gradio` – start the experimental Gradio UI (`src/app/app.py`).

## 6. API Endpoints
- `GET /health` – simple health check to confirm the service is up.
- `POST /sentiment` – single-text sentiment inference:
  ```json
  {
    "text": "saya suka produk ini tetapi harganya mahal"
  }
  ```
  Response includes original text, cleaned text, clause analyzed, label, and confidence score.
- `POST /sentiment/batch` – batch inference for multiple strings:
  ```json
  {
    "texts": ["pertanyaan 1", "pertanyaan 2"]
  }
  ```
  Returns a list with the same schema as the single-text endpoint.
- `POST /sentiment/upload-csv` – upload a CSV containing a `question` column; returns JSON by default or CSV if `return_format=csv`.

### Extra Admin Endpoints

- `POST /scrape` – trigger the scraper to pull paginated conversations from the upstream API and save pages under the `conversations/` folder. Query params: `api_token` (optional), `page_size` (default 100), `output_dir` (default `conversations`). Returns number of rows saved and merged CSV path.

- `POST /train/upload` – upload a labeled CSV (must be CSV; example file saved as `labeled_conversations.csv`) and start fine-tuning in the background. Query params: `epochs`, `batch_size`, `lr`. Training runs in a background thread and writes the fine-tuned model into `model_out`.

*The `/predict` endpoint is removed — use `/sentiment` for single-text predictions and `/sentiment/batch` or `/sentiment/upload-csv` for batch predictions. These endpoints use the `model_out` model when available and fall back to the contrast-aware pipeline.*

Examples (curl):

Upload labeled CSV and start training:

```bash
curl -X POST "http://127.0.0.1:5000/train/upload" -F "file=@/path/to/labeled_conversations.csv"
```

Single-text prediction example:

```bash
curl -X POST "http://127.0.0.1:5000/sentiment" -H "Content-Type: application/json" -d '{"text":"saya suka produk ini"}'
```

Trigger scraping:

```bash
curl -X POST "http://127.0.0.1:5000/scrape?page_size=100"
```

## 7. License
Add your preferred license text or link here.
