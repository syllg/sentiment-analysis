import json
import logging
import os
import re
import string
import pandas as pd
import torch
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from evaluate import evaluate_metrics

def setup_logging(log_dir: str = "logs"):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler()]
    )
    logger = logging.getLogger(__name__)
    logger.info("Logging initialized")
    return logger

logger = setup_logging()

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))
API_BASE_URL = os.getenv("API_BASE_URL", "")
logger.info("API Base URL: %s", API_BASE_URL or "<http://localhost:5000/>")


# ====== ENV: MATIKAN TF & FLAX ======
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"


def _select_device() -> int:
    """Return CUDA device index if available, otherwise CPU (-1)."""
    if torch.cuda.is_available():
        device_index = 0
        logger.info("Using GPU: %s", torch.cuda.get_device_name(device_index))
        return device_index

    logger.warning("CUDA not available, using CPU")
    return -1

DEVICE = _select_device()
PRIMARY_MODEL_ID = "taufiqdp/indonesian-sentiment"
FALLBACK_MODEL_ID = "crypter70/IndoBERT-Sentiment-Analysis"

logger.info("Loading model (primary): %s", PRIMARY_MODEL_ID)
logger.info("Device: %s", "GPU" if DEVICE >= 0 else "CPU")

_torch_device = torch.device(f"cuda:{DEVICE}") if DEVICE >= 0 else torch.device("cpu")


def _load_bert_model(model_id: str):
    logger.info("Trying to load BERT model: %s", model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        mdl = AutoModelForSequenceClassification.from_pretrained(model_id, use_safetensors=True)
    except Exception as e:
        logger.warning("Failed to load with safetensors: %s", str(e))
        mdl = AutoModelForSequenceClassification.from_pretrained(model_id)
    mdl.to(_torch_device)
    mdl.eval()
    logger.info("Model %s loaded successfully", model_id)
    return tok, mdl


try:
    MODEL_ID = PRIMARY_MODEL_ID
    _tok, _mdl = _load_bert_model(PRIMARY_MODEL_ID)
except Exception as e_primary:
    logger.warning("Failed loading primary model '%s': %s", PRIMARY_MODEL_ID, str(e_primary))
    logger.info("Falling back to model: %s", FALLBACK_MODEL_ID)
    try:
        MODEL_ID = FALLBACK_MODEL_ID
        _tok, _mdl = _load_bert_model(FALLBACK_MODEL_ID)
    except Exception as e_fallback:
        logger.error("Error loading fallback model '%s': %s", FALLBACK_MODEL_ID, str(e_fallback))
        raise

CONFIDENCE_THRESHOLD = 0.88
logger.info("Confidence threshold: %.2f", CONFIDENCE_THRESHOLD)

#CLEANING
def strip_all_entities(text: str) -> str:
    if text:
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        text = re.sub(r'@[A-Za-z0-9_]+', '', text)
        text = re.sub(r'#[A-Za-z0-9_]+', '', text)
        text = re.sub(r'RT[\s]+', '', text)
        text = re.sub(r'https?:\/\/\S+', '', text)
        text = re.sub(r'[^A-Za-z0-9 ]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
    else:
        text = ''
    return text


SLANG_MAP = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "ndak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "banget": "sangat",
    "jg": "juga",
    "aja": "saja",
    "doang": "saja",
    "cuma": "hanya",
    "cuman": "hanya",
    "kok": "",
    "nih": "",
    "sih": "",
    "lah": "",
    "yak": "",
    "woi": ""
}


def normalize_slang(text: str) -> str:
    tokens = text.split()
    norm = []
    for t in tokens:
        w = SLANG_MAP.get(t, t)
        if w:
            norm.append(w)
    return " ".join(norm)


def clean_hashtags(tweet: str) -> str:
    trailing_removed = " ".join(
        word.strip()
        for word in re.split(r'#(?!(?:hashtag)\b)[\w-]+(?=(?:\s+#[\w-]+)*\s*$)', tweet)
    )
    return " ".join(word.strip() for word in re.split(r'#|_', trailing_removed))


def filter_chars(text: str) -> str:
    """Buang kata yang mengandung karakter khusus tertentu."""
    return " ".join(word for word in text.split() if "$" not in word and "&" not in word)


def remove_mult_spaces(text: str) -> str:
    return re.sub(r"\s\s+", " ", text).strip()


def tokenize(text: str):
    return re.findall(r"\b[a-z]+\b", text)


NEGATION_WORDS = {"tidak", "bukan", "tak", "gak", "ga", "nggak", "enggak", "ndak"}


def handle_negation_tokens(tokens):
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        t = tokens[i]
        if t in NEGATION_WORDS and i + 1 < n:
            nxt = tokens[i + 1]
            out.append(f"{t}_{nxt}")
            i += 2
        else:
            out.append(t)
            i += 1
    return out


_stemmer = StemmerFactory().create_stemmer()
_stop_remover = StopWordRemoverFactory().create_stop_word_remover()
_extra_stop = {"kak", "sih", "nih", "yak", "banget", "bgt", "lah", "dong", "deh"}


def remove_stopwords(text: str) -> str:
    base = _stop_remover.remove(text)
    toks = tokenize(base)
    toks = [t for t in toks if t not in _extra_stop]
    return " ".join(toks)


def stem_text(text: str) -> str:
    return _stemmer.stem(text)


COMPLAINT_KEYWORDS = {
    "tutup", "ga buka", "nggak buka", "kok tutup", "pelayanan", "service",
    "lama", "lelet", "antri", "antre", "jelek", "buruk", "parah",
    "kacau", "kecewa", "kapok", "gak jelas", "nggak jelas", "error", "gagal"
}

INSULT_WORDS = {
    "bego", "bodoh", "goblok", "tolol", "anjing", "kontol", "babi", "bangsat",
}

BRAND_WORDS = {
    "selfietime", "selfie time", "pt inti", "inti nya", "inti",
}

QUESTION = {
    "siapa", "apa", "kenapa", "mengapa", "bagaimana", "gimana", "kapan", "dimana", "di mana", "kalo", "kalau"
}

WEAK_NEUTRAL_EXACT = {"", "woi"}

GREETING_EXACT = {
    "selamat pagi",
    "selamat siang",
    "selamat sore",
    "selamat malam",
    "pagi",
    "siang",
    "sore",
    "malam",
    "halo",
    "hai",
    "hi",
    "assalamualaikum",
    "assalamu'alaikum",
}


def postprocess_label(original_text: str, cleaned: str, label: str, score: float) -> str:
    """
    Post-process label dari model:
    - Sapaan sederhana → neutral
    - Makian → negative
    - Complaint + brand → negative
    - Pertanyaan umum tanpa brand → neutral
    - Ekspresi capek/lelah tanpa brand → neutral
    """
    # pakai hasil cleaning pipeline
    txt = (cleaned or original_text or "").strip().lower()

    # 1) Sapaan murni → neutral
    if txt in GREETING_EXACT:
        return "neutral"

    # 2) Sapaan + sedikit embel2 → neutral (contoh: "selamat sore kak")
    toks = txt.split()
    for g in GREETING_EXACT:
        if txt.startswith(g + " ") and len(toks) <= 4:
            return "neutral"

    # 3) Hard negative: kata makian → negative
    if any(w in txt for w in INSULT_WORDS):
        return "negative"

    # 4) Hard complaint: ada complaint + brand → negative
    if any(w in txt for w in COMPLAINT_KEYWORDS) and any(b in txt for b in BRAND_WORDS):
        return "negative"

    # 5) Kasus super pendek / kosong → neutral
    if txt in WEAK_NEUTRAL_EXACT:
        return "neutral"

    # 6) Kalimat tanya umum tanpa brand → neutral
    contains_q = any(q in txt for q in QUESTION)
    is_question = (original_text or "").strip().endswith("?")
    if (contains_q or is_question) and not any(b in txt for b in BRAND_WORDS):
        return "neutral"

    # 7) Ekspresi capek/lelah tapi bukan komplain ke brand → neutral
    if any(w in txt for w in ["capek", "lelah"]) and not any(b in txt for b in BRAND_WORDS):
        return "neutral"

    # 8) Default: pakai label dari model
    return label


def full_clean(text: str) -> str:
    """Pipeline cleaning penuh sebelum analisis kontras & sentimen."""
    t = strip_all_entities(text)
    t = normalize_slang(t)
    t = clean_hashtags(t)
    t = filter_chars(t)
    t = remove_mult_spaces(t)
    return t


def preprocess_text(text: str) -> Dict:
    cleaned = full_clean(text)
    toks = tokenize(cleaned)
    toks = handle_negation_tokens(toks)
    text_neg = " ".join(toks)
    no_stop = remove_stopwords(text_neg)
    stemmed = stem_text(no_stop)
    return {
        "cleaned": cleaned,
        "tokens": toks,
        "no_stop": tokenize(no_stop),
        "stemmed": stemmed,
        "stemmed_tokens": tokenize(stemmed),
    }


#CONTRAST HANDLING
CONTRAST_PAT = re.compile(
    r"\b(hanya saja|sayangnya|tetapi|namun|walaupun|walau|meskipun|meski|padahal|tapi|cuman|cuma)\b",
    flags=re.IGNORECASE
)


def pick_post_contrast_clause(text: str):
    """
    Ambil klausa setelah penghubung kontras.

    Return:
        tuple[str, str]: klausa yang dipakai untuk penilaian dan kata penghubung.
    """
    spans = [(m.start(), m.end(), m.group(0)) for m in CONTRAST_PAT.finditer(text)]
    if not spans:
        return text.strip(), ""
    # pakai trigger paling kanan
    _, end, token = spans[-1]
    post = text[end:].strip(" ,.;:!?\n\t")
    return (post if post else text).strip(), token.lower()


def sentiment_with_contrast(text: str):
    # 1) cleaning 
    cleaned = full_clean(text)
    logger.debug("Cleaned text: %s", cleaned[:100] if len(cleaned) > 100 else cleaned)
    # 2) ambil klausa setelah kontras (jika ada) dari teks yang sudah dibersihkan
    clause, contrast_token = pick_post_contrast_clause(cleaned)
    if contrast_token:
        logger.debug(
            "Found contrast token '%s', using clause: %s",
            contrast_token,
            clause[:100] if len(clause) > 100 else clause,
        )
    # 3) jalankan model pada klausa terpilih
    try:
        inputs = _tok(clause, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
        inputs = {k: v.to(_torch_device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = _mdl(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            score_val, pred_id = torch.max(probs, dim=-1)
            score = float(score_val.item())
            id2label = getattr(_mdl.config, "id2label", {})
            raw_label = id2label.get(pred_id.item(), f"label_{pred_id.item()}")
            raw_label_l = str(raw_label).strip().lower()
            if raw_label_l in {"label_0", "positif", "positive", "pos"}:
                label = "positive"
            elif raw_label_l in {"label_1", "netral", "neutral", "neu"}:
                label = "neutral"
            elif raw_label_l in {"label_2", "negatif", "negative", "neg"}:
                label = "negative"
            else:
                label = raw_label_l or "neutral"
            if label in {"positive", "negative"} and score < CONFIDENCE_THRESHOLD:
                label = "neutral"
    except Exception as e:
        logger.error("Error in sentiment classification: %s", str(e))
        label = "neutral"
        score = 0.0

    return {
        "text": text,
        "cleaned": cleaned,
        "scored_clause": clause,
        "label": postprocess_label(text, cleaned, label, score),
        "score": round(score, 3),
    }


#BATCH CSV PIPELINE
def analyze_csv(
    input_path: str,
    output_path: str,
    text_col: str = "text",
    ground_truth_path: Optional[str] = None,
    ground_truth_col: Optional[str] = None,
    metrics_output_path: Optional[str] = None,
):
    """
    Baca CSV -> jalankan sentiment_with_contrast per baris -> simpan CSV baru.

    Output columns:
      - text
      - cleaned
      - scored_clause
      - label
      - score

    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
        text_col: Column name containing text to analyze
        ground_truth_path: Optional path to CSV with ground truth labels
        ground_truth_col: Column name in ground truth CSV (e.g., 'complaint_type')
        metrics_output_path: Optional path to save metrics JSON file
    """
    logger.info("=" * 80)
    logger.info("STARTING CSV ANALYSIS")
    logger.info("Input file: %s", input_path)
    logger.info("Output file: %s", output_path)
    logger.info("Text column: %s", text_col)
    logger.info("=" * 80)

    try:
        df = pd.read_csv(input_path)
        logger.info("Loaded CSV with %d rows and %d columns", len(df), len(df.columns))
        logger.info("Columns: %s", list(df.columns))
    except Exception as e:
        logger.error("Error reading input CSV: %s", str(e))
        raise

    # kalau kolom 'text' nggak ada, ambil kolom object pertama
    if text_col not in df.columns:
        candidate = next((c for c in df.columns if df[c].dtype == object), None)
        if candidate is None:
            error_msg = (
                f"Tidak menemukan kolom teks. Pastikan ada kolom '{text_col}' "
                f"atau set text_col ke nama kolom yang berisi teks."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        logger.info("Kolom '%s' tidak ada, pakai kolom '%s' sebagai teks.", text_col, candidate)
        text_col = candidate

    texts = df[text_col].astype(str).fillna("")
    logger.info("Processing %d texts...", len(texts))

    out_rows = []
    for idx, t in enumerate(texts):
        try:
            res = sentiment_with_contrast(t)
            out_rows.append({
                "text": res["text"],
                "cleaned": res["cleaned"],
                "scored_clause": res["scored_clause"],
                "label": res["label"],
                "score": res["score"],
            })
            if (idx + 1) % 10 == 0:
                logger.info("Processed %d/%d texts", idx + 1, len(texts))
        except Exception as e:
            logger.error("Error processing text at index %d: %s", idx, str(e))
            logger.error("Text: %s", t[:100] if len(t) > 100 else t)
            # Add error row
            out_rows.append({
                "text": t,
                "cleaned": "",
                "scored_clause": "",
                "label": "error",
                "score": 0.0,
            })

    out_df = pd.DataFrame(out_rows)

    # TF-IDF keywords
    try:
        tfidf_keywords = []
        if len(out_df) > 0:
            vec = TfidfVectorizer(token_pattern=r"\b[a-z]+\b")
            X = vec.fit_transform(out_df["cleaned"].astype(str).tolist())
            terms = vec.get_feature_names_out()
            for i in range(X.shape[0]):
                row = X[i]
                if row.nnz == 0:
                    tfidf_keywords.append("")
                    continue
                indices = row.indices
                data = row.data
                top_idx = data.argsort()[::-1][:5]
                top_terms = [terms[indices[j]] for j in top_idx]
                tfidf_keywords.append("; ".join(top_terms))
        else:
            tfidf_keywords = []
        out_df["tfidf_keywords"] = tfidf_keywords
    except Exception as e:
        logger.warning("TF-IDF computation failed: %s", str(e))

    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Saved sentiment results to: %s", output_path)
    logger.info("Results: %d rows written", len(out_df))

    # Evaluate metrics
    ground_truth_df = None
    if ground_truth_path and os.path.exists(ground_truth_path):
        try:
            ground_truth_df = pd.read_csv(ground_truth_path)
            logger.info("Loaded ground truth from: %s", ground_truth_path)
        except Exception as e:
            logger.warning("Could not load ground truth file: %s", str(e))

    metrics = evaluate_metrics(
        out_df,
        ground_truth_col=ground_truth_col,
        ground_truth_df=ground_truth_df
    )

    # Save metrics to file
    if metrics_output_path:
        with open(metrics_output_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info("Saved metrics to: %s", metrics_output_path)
    else:
        # Save to default location
        metrics_file = output_path.replace('.csv', '_metrics.json')
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info("Saved metrics to: %s", metrics_file)

    logger.info("=" * 80)
    logger.info("CSV ANALYSIS COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    INPUT_CSV = "conversations.csv"
    OUTPUT_CSV = "conversations_with_sentiment.csv"
    METRICS_JSON = "metrics.json"

    analyze_csv(
        INPUT_CSV,
        OUTPUT_CSV,
        text_col="question",
        ground_truth_path=INPUT_CSV,
        ground_truth_col="complaint_type",
        metrics_output_path=METRICS_JSON
    )
