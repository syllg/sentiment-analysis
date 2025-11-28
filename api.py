import io

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Response, Query
from typing import List

from main import sentiment_with_contrast, logger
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
        # Baca CSV dari file upload
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Cek apakah kolom 'question' ada
        if 'question' not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="Kolom 'question' tidak ditemukan dalam CSV. Pastikan file memiliki kolom 'question'."
            )
        
        # Ambil teks dari kolom 'question'
        texts = df['question'].astype(str).fillna("")
        
        # Analisis sentimen untuk setiap teks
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
        
        # Return sesuai format yang diminta
        if return_format.lower() == "csv":
            # Buat DataFrame dari hasil
            result_df = pd.DataFrame(results)
            
            # Convert ke CSV string
            output = io.StringIO()
            result_df.to_csv(output, index=False, encoding="utf-8-sig")
            csv_string = output.getvalue()
            
            return Response(
                content=csv_string,
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename=sentiment_results.csv"}
            )
        else:
            # Return JSON
            return results
            
    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="File CSV kosong atau tidak valid.")
    except Exception as e:
        logger.error("Error processing CSV: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Error memproses file: {str(e)}")

