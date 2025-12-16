import io
import json
import os
import sys
import threading
import subprocess
from typing import List, Optional

import logging
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, Response, Query, Request

import predict as predict_mod
from evaluate import evaluate_metrics
from schema import SentimentRequest, SentimentBatchRequest, SentimentResult
from scraping import fetch_and_save_conversations_pages, merge_pages_drop_null_question
from transformers import AutoModelForSequenceClassification, AutoTokenizer


logger = logging.getLogger("sentiment_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


app = FastAPI(
    title="Deteksi Sentimen Chatbot Intinya API",
    description="API untuk analisis sentimen Bahasa Indonesia menggunakan model terlatih.",
    version="2.0.0",
)


@app.on_event("startup")
def load_model_on_startup():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    app.state.device = device
    try:
        model_dir = "model_out"
        if os.path.isdir(model_dir):
            app.state.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            app.state.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            app.state.model.to(device)
            logger.info("Loaded model from %s", model_dir)
        else:
            app.state.model = None
            app.state.tokenizer = None
            logger.info("No local model found at %s", model_dir)
    except Exception as e:
        logger.error("Failed to load model at startup: %s", str(e))
        app.state.model = None
        app.state.tokenizer = None


@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info("Incoming request: %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
        logger.info("Completed %s %s -> %s", request.method, request.url.path, response.status_code)
        return response
    except Exception as e:
        logger.exception("Request handling error: %s %s: %s", request.method, request.url.path, str(e))
        raise


@app.post(
    "/scrape",
    tags=["Admin"],
    summary="Scrape conversations from upstream API",
    description="Trigger scraping of paginated conversations and merge into a single CSV.",
)
def scrape(api_token: Optional[str] = Query(None), page_size: int = Query(100), output_dir: str = Query("conversations")):
    try:
        total = fetch_and_save_conversations_pages(output_dir=output_dir, page_size=page_size, api_token=api_token)
        merged = merge_pages_drop_null_question(input_dir=output_dir, output_csv="conversations_merged_nonnull.csv")
        return {"status": "ok", "rows_saved": total, "merged": merged}
    except Exception as e:
        logger.error("Scrape error: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Scrape failed: {str(e)}")


def _ensure_model_loaded():
    if getattr(app.state, "model", None) and getattr(app.state, "tokenizer", None):
        return
    model_dir = "model_out"
    if os.path.isdir(model_dir):
        try:
            app.state.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            app.state.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            app.state.model.to(app.state.device)
            logger.info("Lazy-loaded model from %s", model_dir)
        except Exception as e:
            logger.error("Failed to lazy-load model: %s", str(e))
            raise
    else:
        raise RuntimeError("No model loaded and no local model_out found")


def _predict_using_loaded_model(text: str) -> dict:
    try:
        _ensure_model_loaded()
    except Exception as e:
        logger.error("Model not available: %s", str(e))
        raise HTTPException(status_code=503, detail="Model not available")

    mdl = app.state.model
    tok = app.state.tokenizer
    device = app.state.device

    try:
        pred_label, confidence = predict_mod.predict_single(text, mdl, tok, device)
        return {
            "text": text,
            "cleaned": text,
            "scored_clause": text,
            "label": pred_label.lower(),
            "score": round(float(confidence), 3),
        }
    except Exception as e:
        logger.error("Model-backed prediction failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/train/upload",
    tags=["Admin"],
    summary="Upload labeled CSV and start training",
    description="Upload a labeled CSV (with `question` and `label`) and start model fine-tuning in background.",
)
async def upload_and_train(
    file: UploadFile = File(...),
    epochs: int = Query(3),
    batch_size: int = Query(16),
    lr: float = Query(2e-5),
    wait: bool = Query(True, description="If true, run training synchronously and return metrics when done"),
    save_metrics: bool = Query(False, description="Save evaluation metrics to metrics.json after training"),
):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File harus berformat CSV.")

    save_path = "labeled_conversations.csv"
    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    def _run_training_and_eval():
        cmd = [
            sys.executable,
            "train.py",
            "--input",
            save_path,
            "--output_dir",
            "model_out",
            "--epochs",
            str(epochs),
            "--batch_size",
            str(batch_size),
            "--lr",
            str(lr),
        ]
        try:
            logger.info("Starting training process: %s", cmd)
            subprocess.run(cmd, check=False)
            # try to reload model after training
            try:
                app.state.model = AutoModelForSequenceClassification.from_pretrained("model_out")
                app.state.tokenizer = AutoTokenizer.from_pretrained("model_out")
                app.state.model.to(app.state.device)
                logger.info("Reloaded trained model from model_out")

                # After model reload, run predictions on uploaded labeled CSV to compute metrics
                try:
                    df = pd.read_csv(save_path)
                    texts = df.get("question", pd.Series(dtype=str)).fillna("").astype(str).tolist()

                    # detect gold label column in uploaded CSV
                    gold_col_candidates = [
                        "label",
                        "label_true",
                        "true_label",
                        "gold_label",
                        "gold",
                        "reference",
                        "label_ref",
                        "ground_truth",
                        "y_true",
                        "target",
                    ]
                    gold_col = None
                    for c in gold_col_candidates:
                        if c in df.columns:
                            gold_col = c
                            break

                    golds = None
                    if gold_col:
                        golds = df[gold_col].fillna("").astype(str).tolist()

                    results = []
                    mdl = app.state.model
                    tok = app.state.tokenizer
                    dev = app.state.device
                    for i, t in enumerate(texts):
                        # compute cleaned/clause for richer metrics
                        cleaned = predict_mod.full_clean(t)
                        clause, _ = predict_mod.pick_post_contrast_clause(cleaned)
                        lbl, conf = predict_mod.predict_single(t, mdl, tok, dev)
                        row = {
                            "text": t,
                            "cleaned": cleaned,
                            "scored_clause": clause,
                            "label": lbl,
                            "score": round(float(conf), 3),
                        }
                        if golds is not None:
                            row["label_true"] = golds[i]
                        results.append(row)

                    result_df = pd.DataFrame(results)
                    metrics = evaluate_metrics(result_df)
                    if save_metrics:
                        metrics_path = "metrics.json"
                        with open(metrics_path, "w", encoding="utf-8") as f:
                            json.dump(metrics, f, indent=2, ensure_ascii=False)
                        logger.info("Saved metrics to: %s", metrics_path)
                except Exception as e:
                    logger.error("Failed to compute metrics after training: %s", str(e))
                    metrics = None
                return metrics
            except Exception as e:
                logger.error("Failed to reload trained model: %s", str(e))
        except Exception as e:
            logger.error("Training thread error: %s", str(e))

    if wait:
        # Run training synchronously and return metrics when done
        metrics_out = _run_training_and_eval()
        return {"status": "completed", "file": save_path, "metrics": metrics_out}
    else:
        thread = threading.Thread(target=_run_training_and_eval, daemon=True)
        thread.start()
        return {"status": "started", "file": save_path, "note": "Training runs in background; metrics will be saved to metrics.json when ready."}

def quick_predict(payload: SentimentRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong.")

    res = _predict_using_loaded_model(text)
    return {"text": res.get("text", text), "label": res.get("label"), "score": res.get("score")}


@app.get("/health", tags=["Health"], summary="Health check")
def health_check():
    return {"status": "ok"}


@app.post(
    "/sentiment",
    response_model=SentimentResult,
    tags=["Sentiment"],
    summary="Analisis sentimen untuk satu teks",
    description="Kirim satu teks dan dapatkan label beserta skor kepercayaan.",
)
def analyze_sentiment(payload: SentimentRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong.")
    return _predict_using_loaded_model(text)


@app.post(
    "/sentiment/batch",
    response_model=List[SentimentResult],
    tags=["Sentiment"],
    summary="Analisis sentimen batch",
    description="Kirim list teks (misal kolom `question`) dan dapatkan hasil per teks.",
)
def analyze_sentiment_batch(payload: SentimentBatchRequest):
    if not payload.texts:
        raise HTTPException(status_code=400, detail="List teks harus berisi minimal satu item.")
    results = []
    for t in payload.texts:
        results.append(_predict_using_loaded_model(t))
    return results


@app.post(
    "/sentiment/upload-csv",
    tags=["Sentiment"],
    summary="Upload CSV dan analisis sentimen untuk kolom 'question'",
    description="Upload file CSV, analisis sentimen untuk setiap baris di kolom 'question', dan kembalikan hasil sebagai JSON atau CSV.",
    responses={
        200: {
            "description": "Hasil analisis sentimen",
            "content": {
                "application/json": {},
                "text/csv": {},
            },
        },
    },
)
async def analyze_sentiment_csv(
    file: UploadFile = File(..., description="File CSV dengan kolom 'question'"),
    return_format: str = Query("json", description="Format hasil: 'json' atau 'csv'"),
    include_metrics: bool = Query(False, description="Sertakan ringkasan metrics di respons JSON"),
    save_metrics: bool = Query(False, description="Simpan metrics ke file metrics.json di server"),
):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File harus berformat CSV.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        if 'question' not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="Kolom 'question' tidak ditemukan dalam CSV. Pastikan file memiliki kolom 'question'."
            )

        texts = df['question'].astype(str).fillna("")

        results = []
        for text in texts:
            res = _predict_using_loaded_model(text)
            results.append({
                "text": res["text"],
                "cleaned": res["cleaned"],
                "scored_clause": res["scored_clause"],
                "label": res["label"],
                "score": res["score"],
            })

        metrics = None
        if include_metrics or save_metrics:
            try:
                result_df = pd.DataFrame(results)
                metrics = evaluate_metrics(result_df)
                if save_metrics:
                    metrics_path = "metrics.json"
                    with open(metrics_path, "w", encoding="utf-8") as f:
                        json.dump(metrics, f, indent=2, ensure_ascii=False)
                    logger.info("Saved metrics to: %s", metrics_path)
            except Exception as e:
                logger.error("Error computing metrics: %s", str(e))
                metrics = None

        if return_format.lower() == "csv":
            result_df = pd.DataFrame(results)
            output = io.StringIO()
            result_df.to_csv(output, index=False, encoding="utf-8-sig")
            csv_string = output.getvalue()
            return Response(
                content=csv_string,
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename=sentiment_results.csv"}
            )
        else:
            if include_metrics and metrics is not None:
                return {"results": results, "metrics": metrics}
            return results

    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="File CSV kosong atau tidak valid.")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error processing CSV: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Error memproses file: {str(e)}")
