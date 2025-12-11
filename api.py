import io
import json
import os

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Response, Query
from typing import List

from main import sentiment_with_contrast, logger
from evaluate import evaluate_metrics
from schema import SentimentRequest, SentimentBatchRequest, SentimentResult


app = FastAPI(
    title="Deteksi Sentimen Chatbot Intinya API",
    description="API untuk analisis sentimen Bahasa Indonesia dengan penanganan kontras.",
    version="2.0.0",
)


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
    return sentiment_with_contrast(text)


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
    return [sentiment_with_contrast(t) for t in payload.texts]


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
    """
    Upload CSV file dan analisis sentimen untuk kolom 'question'.
    
    Args:
        file: File CSV yang akan diupload
        return_format: Format hasil ('json' atau 'csv'). Default: 'json'
    
    Returns:
        JSON array atau CSV file dengan hasil analisis sentimen
    """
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
            res = sentiment_with_contrast(text)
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
    except Exception as e:
        logger.error("Error processing CSV: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Error memproses file: {str(e)}")

