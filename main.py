import json
import logging
import os
import re
import string
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from dotenv import load_dotenv
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


# ========= LOGGING SETUP =========
def setup_logging(log_dir: str = "logs"):
    """Setup logging with both console and file handlers."""
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir_path / f"sentiment_analysis_{timestamp}.log"
    
    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Logging initialized")
    logger.info("Log file: %s", log_file)
    logger.info("=" * 80)
    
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


# ====== MODEL ======
DEVICE = _select_device()
MODEL_ID = "w11wo/indonesian-roberta-base-sentiment-classifier"
logger.info("Loading model: %s", MODEL_ID)
logger.info("Device: %s", "GPU" if DEVICE >= 0 else "CPU")
try:
    clf = pipeline("sentiment-analysis", model=MODEL_ID, device=DEVICE)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error("Error loading model: %s", str(e))
    raise
CONFIDENCE_THRESHOLD = 0.88
logger.info("Confidence threshold: %.2f", CONFIDENCE_THRESHOLD)


# ========= CLEANING FUNCTIONS =========

def strip_all_entities(text: str) -> str:
    # remove \n dan \r dan lowercase
    text = text.replace('\r', '').replace('\n', ' ').lower()
    # remove links and mentions
    text = re.sub(r"(?:\@|https?\://)\S+", "", text)
    # remove non utf8/ascii characters
    text = re.sub(r'[^\x00-\x7f]', r'', text)
    banned_list = string.punctuation + 'Ã'+'±'+'ã'+'¼'+'â'+'»'+'§'
    table = str.maketrans('', '', banned_list)
    text = text.translate(table)
    return text

def clean_hashtags(tweet: str) -> str:
    """Hapus hashtag di akhir kalimat serta simbol '#' / '_' di tengah kalimat."""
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

def full_clean(text: str) -> str:
    """Pipeline cleaning penuh sebelum analisis kontras & sentimen."""
    t = strip_all_entities(text)
    t = clean_hashtags(t)
    t = filter_chars(t)
    t = remove_mult_spaces(t)
    return t

# ========= CONTRAST HANDLING =========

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
    # 1) cleaning dulu
    cleaned = full_clean(text)
    logger.debug("Cleaned text: %s", cleaned[:100] if len(cleaned) > 100 else cleaned)

    # 2) ambil klausa setelah kontras (jika ada) dari teks yang sudah dibersihkan
    clause, contrast_token = pick_post_contrast_clause(cleaned)
    if contrast_token:
        logger.debug("Found contrast token '%s', using clause: %s", contrast_token, clause[:100] if len(clause) > 100 else clause)

    # 3) jalankan model pada klausa terpilih
    try:
        res = clf(clause)[0]
        label = res["label"].lower()
        score = float(res["score"])
        if label in {"positive", "negative"} and score < CONFIDENCE_THRESHOLD:
            logger.debug("Score %.3f below threshold %.3f, changing label from %s to neutral", 
                        score, CONFIDENCE_THRESHOLD, label)
            label = "neutral"
    except Exception as e:
        logger.error("Error in sentiment classification: %s", str(e))
        label = "neutral"
        score = 0.0

    return {
        "text": text,                # original
        "cleaned": cleaned,          # setelah cleaning
        "scored_clause": clause,     # bagian setelah kontras
        "label": label,
        "score": round(score, 3),
    }

# ========= BATCH CSV PIPELINE =========

def evaluate_metrics(
    results_df: pd.DataFrame,
    ground_truth_col: Optional[str] = None,
    ground_truth_df: Optional[pd.DataFrame] = None
) -> Dict:
    """
    Evaluate metrics for sentiment analysis results.
    
    Args:
        results_df: DataFrame with sentiment results (must have 'label' and 'score' columns)
        ground_truth_col: Column name in ground_truth_df containing ground truth labels
        ground_truth_df: DataFrame with ground truth labels (optional)
    
    Returns:
        Dictionary containing evaluation metrics
    """
    logger.info("EVALUATING METRICS")
    
    metrics = {}
    
    # Basic distribution metrics
    total_samples = len(results_df)
    logger.info("Total samples: %d", total_samples)
    
    # Label distribution
    label_counts = results_df['label'].value_counts().to_dict()
    label_percentages = {label: (count / total_samples * 100) for label, count in label_counts.items()}
    
    metrics['label_distribution'] = {
        'counts': label_counts,
        'percentages': label_percentages
    }
    
    logger.info("Label Distribution:")
    for label, count in sorted(label_counts.items()):
        logger.info("  %s: %d (%.2f%%)", label, count, label_percentages[label])
    
    # Score statistics
    score_stats = results_df['score'].describe().to_dict()
    metrics['score_statistics'] = {
        'mean': float(score_stats.get('mean', 0)),
        'std': float(score_stats.get('std', 0)),
        'min': float(score_stats.get('min', 0)),
        'max': float(score_stats.get('max', 0)),
        'median': float(results_df['score'].median()),
        'q25': float(results_df['score'].quantile(0.25)),
        'q75': float(results_df['score'].quantile(0.75))
    }
    
    logger.info("Score Statistics:")
    logger.info("  Mean: %.3f", metrics['score_statistics']['mean'])
    logger.info("  Std:  %.3f", metrics['score_statistics']['std'])
    logger.info("  Min:  %.3f", metrics['score_statistics']['min'])
    logger.info("  Max:  %.3f", metrics['score_statistics']['max'])
    logger.info("  Median: %.3f", metrics['score_statistics']['median'])
    
    # Score distribution by label
    score_by_label = {}
    for label in results_df['label'].unique():
        label_scores = results_df[results_df['label'] == label]['score']
        score_by_label[label] = {
            'mean': float(label_scores.mean()),
            'std': float(label_scores.std()),
            'min': float(label_scores.min()),
            'max': float(label_scores.max())
        }
        logger.info("Score for '%s' label: mean=%.3f, std=%.3f", 
                   label, score_by_label[label]['mean'], score_by_label[label]['std'])
    
    metrics['score_by_label'] = score_by_label
    
    # Classification metrics if ground truth is available
    if ground_truth_df is not None and ground_truth_col is not None:
        logger.info("=" * 80)
        logger.info("COMPUTING CLASSIFICATION METRICS WITH GROUND TRUTH")
        logger.info("=" * 80)
        
        # Map complaint_type to sentiment labels
        def map_complaint_to_sentiment(complaint_type: str) -> str:
            if pd.isna(complaint_type) or complaint_type == '':
                return None
            complaint_type = str(complaint_type).upper()
            if 'HARD_COMPLAINT' in complaint_type:
                return 'negative'
            elif 'SOFT_COMPLAINT' in complaint_type:
                return 'neutral'  # or could be 'positive' depending on context
            return None
        
        # Merge results with ground truth
        # Try to find a text column in ground truth (e.g., 'question', 'text')
        text_cols_in_gt = [col for col in ground_truth_df.columns if col.lower() in ['question', 'text', 'input']]
        
        if 'text' in results_df.columns and text_cols_in_gt and ground_truth_col in ground_truth_df.columns:
            # Match by text column
            text_col_gt = text_cols_in_gt[0]
            logger.info("Merging on text columns: '%s' (results) <-> '%s' (ground truth)", 'text', text_col_gt)
            merged = results_df.merge(
                ground_truth_df,
                left_on='text',
                right_on=text_col_gt,
                how='inner',
                suffixes=('_pred', '_true')
            )
            # Map complaint_type to sentiment
            merged['ground_truth'] = merged[ground_truth_col].apply(map_complaint_to_sentiment)
        else:
            # Assume same order if indices match
            if len(results_df) == len(ground_truth_df):
                logger.info("Merging by index (assuming same order)")
                merged = results_df.copy()
                merged['ground_truth'] = ground_truth_df[ground_truth_col].apply(map_complaint_to_sentiment)
            else:
                logger.warning("Cannot merge ground truth: mismatched lengths or missing columns")
                logger.warning("Results columns: %s", list(results_df.columns))
                logger.warning("Ground truth columns: %s", list(ground_truth_df.columns))
                return metrics
        
        # Filter out None values
        valid_mask = merged['ground_truth'].notna()
        merged_valid = merged[valid_mask]
        
        if len(merged_valid) > 0:
            y_true = merged_valid['ground_truth'].tolist()
            y_pred = merged_valid['label'].tolist()
            
            # Get unique labels
            all_labels = sorted(set(y_true + y_pred))
            
            # Compute metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=all_labels, average=None, zero_division=0
            )
            
            # Per-class metrics
            per_class_metrics = {}
            for i, label in enumerate(all_labels):
                per_class_metrics[label] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support[i])
                }
            
            # Macro and weighted averages
            macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=all_labels, average='macro', zero_division=0
            )
            weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=all_labels, average='weighted', zero_division=0
            )
            
            metrics['classification_metrics'] = {
                'accuracy': float(accuracy),
                'per_class': per_class_metrics,
                'macro': {
                    'precision': float(macro_precision),
                    'recall': float(macro_recall),
                    'f1': float(macro_f1)
                },
                'weighted': {
                    'precision': float(weighted_precision),
                    'recall': float(weighted_recall),
                    'f1': float(weighted_f1)
                },
                'samples_with_ground_truth': len(merged_valid),
                'total_samples': len(merged)
            }
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred, labels=all_labels)
            metrics['confusion_matrix'] = {
                'labels': all_labels,
                'matrix': cm.tolist()
            }
            
            logger.info("Accuracy: %.4f", accuracy)
            logger.info("Macro F1: %.4f", macro_f1)
            logger.info("Weighted F1: %.4f", weighted_f1)
            logger.info("\nPer-class metrics:")
            for label in all_labels:
                logger.info("  %s: P=%.3f, R=%.3f, F1=%.3f, Support=%d",
                           label,
                           per_class_metrics[label]['precision'],
                           per_class_metrics[label]['recall'],
                           per_class_metrics[label]['f1'],
                           per_class_metrics[label]['support'])
            
            logger.info("\nConfusion Matrix:")
            logger.info("Labels: %s", all_labels)
            for i, row in enumerate(cm):
                logger.info("  %s: %s", all_labels[i], row.tolist())
        else:
            logger.warning("No valid ground truth labels found after mapping")
    
    logger.info("=" * 80)
    logger.info("METRICS EVALUATION COMPLETE")
    logger.info("=" * 80)
    
    return metrics


def analyze_csv(input_path: str,
                output_path: str,
                text_col: str = "text",
                ground_truth_path: Optional[str] = None,
                ground_truth_col: Optional[str] = None,
                metrics_output_path: Optional[str] = None):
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
    
    # Read input CSV
    try:
        df = pd.read_csv(input_path)
        logger.info("Loaded CSV with %d rows and %d columns", len(df), len(df.columns))
        logger.info("Columns: %s", list(df.columns))
    except Exception as e:
        logger.error("Error reading input CSV: %s", str(e))
        raise

    # kalau kolom 'text' nggak ada, coba ambil kolom object pertama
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

    # Process each text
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
    INPUT_CSV  = "conversations.csv"          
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
