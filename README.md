# Sentiment Analysis

Indonesian sentiment analysis powered by a Hugging Face `pipeline` (Indonesian RoBERTa) and served via FastAPI. The same core functions can also run offline in batch mode to enrich CSV datasets with sentiment labels and metrics.

## Highlights

- FastAPI endpoints for single and batch sentiment inference
- `predict.py` includes full cleaning, contrast-clause extraction, and postprocessing
- `/train/upload` supports `wait=true` to return evaluation metrics after training
- Metrics include label distribution, score statistics, and classification metrics (accuracy, per-label precision/recall/F1, confusion matrix)
- Structured logging configured in `api.py` and `predict.py`

## Prerequisites

- Python 3.9+

## Installation

```bash
git clone https://github.com/intinyagroup/sentiment-analysis.git
cd sentiment-analysis
python -m venv .venv && source .venv/bin/activate  # optional but recommended
make install  # installs requirements.txt
```

### Model + Data

- Download model: `model.safetensors`  
  https://drive.google.com/file/d/1Me3nQm8EezHeqvii-OufE1G4B7e_xpY3/view?usp=drive_link

  Put the model in: `model_out/`

- Labeled training data (optional): `labeled_conversations.csv`  
  https://drive.google.com/file/d/1QaRokLQU2yk_KIAcvHMpq9Tikvd0DhHM/view?usp=drive_link

## Running the API

1. Start the server (development):

```bash
uvicorn api:app --host 0.0.0.0 --port 5000 --reload
```

2. Open Swagger UI:

- http://127.0.0.1:5000/docs

## Key Endpoints

- `GET /health` — simple health check
- `POST /sentiment` — single text prediction (returns `text`, `cleaned`, `scored_clause`, `label`, `score`)
- `POST /sentiment/batch` — predict a list of texts
- `POST /sentiment/upload-csv` — upload CSV with a `question` column; returns JSON or CSV
- `POST /train/upload` — upload labeled CSV and start training

### `/train/upload` Query Params

- `epochs` (int)
- `batch_size` (int)
- `lr` (float)
- `wait` (bool): if `true`, trains synchronously and returns evaluation metrics when done
- `save_metrics` (bool): if `true`, saves `metrics.json` after evaluation

## Training and Metrics

When `wait=true`, the endpoint:

1. Runs training
2. Reloads the trained model from `model_out`
3. Predicts on the uploaded labeled CSV
4. Returns `metrics` in the response

Metrics include:

- `label_distribution` (counts + percentages)
- `score_statistics` (mean, std, min/max, median, quartiles)
- `score_by_label` (score stats per canonical label)
- `classification` (accuracy, macro/micro F1, per-label precision/recall/F1, confusion matrix)

## Notes

- Labels are normalized before metrics computation  
  (e.g., `neut`, `netral`, `neutral` → `neutral`)
- Model artifacts are stored/loaded from `model_out/`
- Logging is emitted to console; `api.py` registers a request-logging middleware

## CLI Usage

Predict a single text from the command line:

```bash
python predict.py --model_dir model_out --text "saya suka produk ini"
```

## Developer Tips

- If you edit the model or tokenizer, restart the server, or use `/train/upload?wait=true` which reloads `model_out` after training
- To add/adjust preprocessing rules, update `predict.py` (e.g., `full_clean`, `pick_post_contrast_clause`)
