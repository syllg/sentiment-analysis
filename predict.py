import argparse
import re
import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import logging


# Cleaning / preprocessing pipeline (adapted from main.py)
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
    "kacau", "kecewa", "kapok", "gak jelas", "nggak jelas", "error", "gagal","judes","buruk",
    "jutek", "ribet", "repot", "susah", "sulit", "ngaret", "delay", "macet", "lemot", "ngadat", "gangguan",
    "komplain", "complain", "komplainnya", "komplainin", "protes", "adu", "aduin",
    "ngomel", "marah", "emosi", "nangis", "sedih", "menangis", "nangis", "ngeluh", "keluhan","cuek"}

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
    txt = (cleaned or original_text or "").strip().lower()
    if txt in GREETING_EXACT:
        return "neutral"
    toks = txt.split()
    for g in GREETING_EXACT:
        if txt.startswith(g + " ") and len(toks) <= 4:
            return "neutral"
    if any(w in txt for w in INSULT_WORDS):
        return "negative"
    if any(w in txt for w in COMPLAINT_KEYWORDS) and any(b in txt for b in BRAND_WORDS):
        return "negative"
    if txt in WEAK_NEUTRAL_EXACT:
        return "neutral"
    contains_q = any(q in txt for q in QUESTION)
    is_question = (original_text or "").strip().endswith("?")
    if (contains_q or is_question) and not any(b in txt for b in BRAND_WORDS):
        return "neutral"
    if any(w in txt for w in ["capek", "lelah"]) and not any(b in txt for b in BRAND_WORDS):
        return "neutral"
    return label


CONTRAST_PAT = re.compile(
    r"\b(hanya saja|sayangnya|tetapi|namun|walaupun|walau|meskipun|meski|padahal|tapi|cuman|cuma)\b",
    flags=re.IGNORECASE
)


def pick_post_contrast_clause(text: str):
    spans = [(m.start(), m.end(), m.group(0)) for m in CONTRAST_PAT.finditer(text)]
    if not spans:
        return text.strip(), ""
    _, end, token = spans[-1]
    post = text[end:].strip(" ,.;:!?\n\t")
    return (post if post else text).strip(), token.lower()


def full_clean(text: str) -> str:
    t = strip_all_entities(text)
    t = normalize_slang(t)
    t = clean_hashtags(t)
    t = filter_chars(t)
    t = remove_mult_spaces(t)
    return t


# Logger for predict module
logger = logging.getLogger("predict")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}


def predict_single(text: str, model, tokenizer, device):
    """Predict sentiment for a single text."""
    # cleaning & contrast-aware clause selection
    cleaned = full_clean(text)
    clause, _ = pick_post_contrast_clause(cleaned)
    logger.debug("predict_single input: %s", text)
    logger.debug("cleaned: %s; clause: %s", cleaned, clause)

    enc = tokenizer(
        clause,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    
    with torch.no_grad():
        outputs = model(**enc)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred_id = torch.argmax(probs, dim=1).item()
        pred_label = ID2LABEL[pred_id]
        confidence = probs[0, pred_id].item()
    
    # postprocess label using heuristics
    label_lower = pred_label.lower()
    final_label = postprocess_label(text, cleaned, label_lower, float(confidence))
    logger.info("predicted: %s (conf=%.4f) for text=%s", final_label, float(confidence), (text[:120] + '...') if len(text) > 120 else text)
    return final_label, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="model_out", help="Path to fine-tuned model directory")
    parser.add_argument("--input", help="Input CSV file (optional); if not provided, read from stdin")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV with predictions")
    parser.add_argument("--text", help="Single text to predict (optional)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Load model and tokenizer
    logger.info("Loading model from %s...", args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    # Single text prediction
    if args.text:
        label, conf = predict_single(args.text, model, tokenizer, device)
        logger.info("Text: %s", args.text)
        logger.info("Prediction: %s (confidence: %.4f)", label, conf)
        return

    # CSV prediction
    if args.input:
        df = pd.read_csv(args.input)
        texts = df["question"].fillna("").astype(str).tolist()
        
        predictions = []
        confidences = []
        
        for i, text in enumerate(texts):
            label, conf = predict_single(text, model, tokenizer, device)
            predictions.append(label)
            confidences.append(conf)
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(texts)}")
        
        out = df.copy()
        out["predicted_label"] = predictions
        out["confidence"] = confidences
        out.to_csv(args.output, index=False)
        print(f"Saved predictions to {args.output}")
        return

    # Interactive mode
    print("Interactive prediction mode. Type 'exit' to quit.")
    while True:
        text = input("Enter text: ").strip()
        if text.lower() == "exit":
            break
        if text:
            label, conf = predict_single(text, model, tokenizer, device)
            print(f"  → {label} (confidence: {conf:.4f})\n")


if __name__ == "__main__":
    main()
