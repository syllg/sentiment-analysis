import logging
import math
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# Normalize label variants to canonical classes
LABEL_CANONICAL = {
    "neg": "negative",
    "nega": "negative",
    "negative": "negative",
    "negatif": "negative",
    "negatif": "negative",
    "n": "negative",
    "0": "negative",

    "neu": "neutral",
    "neut": "neutral",
    "neutral": "neutral",
    "netral": "neutral",
    "ntrl": "neutral",
    "1": "neutral",

    "pos": "positive",
    "posi": "positive",
    "positive": "positive",
    "positif": "positive",
    "2": "positive",
}


def normalize_label(raw: str) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    # direct map
    if s in LABEL_CANONICAL:
        return LABEL_CANONICAL[s]
    # try to remove punctuation/whitespace and remap
    s2 = re.sub(r"[^a-z0-9]", "", s)
    if s2 in LABEL_CANONICAL:
        return LABEL_CANONICAL[s2]
    return s


def evaluate_metrics(
    results_df: pd.DataFrame,
    ground_truth_col: Optional[str] = None,
    ground_truth_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    Evaluate metrics for sentiment analysis results.

    Args:
        results_df: DataFrame with sentiment results (must have 'label' and 'score' columns)
        ground_truth_col: (unused) kept for API compatibility
        ground_truth_df: (unused) kept for API compatibility

    Returns:
        Dictionary containing evaluation metrics
    """
    logger.info("EVALUATING METRICS")

    metrics: Dict = {}

    total_samples = len(results_df)
    logger.info("Total samples: %d", total_samples)

    # normalize predicted labels to canonical classes for reporting
    if total_samples > 0:
        results_df = results_df.copy()
        results_df["label_norm"] = results_df["label"].astype(str).apply(normalize_label)
        label_counts = results_df["label_norm"].value_counts().to_dict()
        label_percentages = {
            label: (count / total_samples * 100) if total_samples > 0 else 0.0
            for label, count in label_counts.items()
        }
    else:
        label_counts = {}
        label_percentages = {}

    metrics["label_distribution"] = {
        "counts": label_counts,
        "percentages": label_percentages,
    }

    def _safe(v: float) -> float:
        try:
            x = float(v)
        except Exception:
            return 0.0
        if math.isnan(x) or math.isinf(x):
            return 0.0
        return x

    if total_samples > 0:
        score_stats = results_df["score"].describe().to_dict()
        metrics["score_statistics"] = {
            "mean": _safe(score_stats.get("mean", 0)),
            "std": _safe(score_stats.get("std", 0)),
            "min": _safe(score_stats.get("min", 0)),
            "max": _safe(score_stats.get("max", 0)),
            "median": _safe(results_df["score"].median()),
            "q25": _safe(results_df["score"].quantile(0.25)),
            "q75": _safe(results_df["score"].quantile(0.75)),
        }
    else:
        metrics["score_statistics"] = {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
        }

    score_by_label: Dict = {}
    if total_samples > 0:
        for label in results_df["label_norm"].unique():
            label_scores = results_df[results_df["label_norm"] == label]["score"]
            score_by_label[label] = {
                "mean": _safe(label_scores.mean()),
                "std": _safe(label_scores.std()),
                "min": _safe(label_scores.min()),
                "max": _safe(label_scores.max()),
            }
    metrics["score_by_label"] = score_by_label
    # Classification metrics (if ground truth available)
    # Determine ground-truth labels source
    true_series = None
    candidate_names = [ground_truth_col] if ground_truth_col else []
    candidate_names += [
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

    for name in candidate_names:
        if name and name in results_df.columns:
            true_series = results_df[name].astype(str)
            break

    if true_series is None and ground_truth_df is not None:
        # try to extract label column from provided ground_truth_df if same length
        if len(ground_truth_df) == len(results_df):
            for name in candidate_names + ["label"]:
                if name and name in ground_truth_df.columns:
                    true_series = ground_truth_df[name].astype(str)
                    break

    if true_series is not None:
        # align and compute metrics using normalized labels
        pred_series = results_df.get("label_norm") if "label_norm" in results_df.columns else results_df["label"].astype(str).apply(normalize_label)
        # normalize ground truth as well
        true_vals = [normalize_label(x) for x in list(true_series)]
        pred_vals = [normalize_label(x) for x in list(pred_series)]
        n = len(pred_vals)
        labels = sorted(list(set(true_vals) | set(pred_vals)))

        # confusion matrix
        cm = {t: {p: 0 for p in labels} for t in labels}
        for t, p in zip(true_vals, pred_vals):
            cm[t][p] = cm[t].get(p, 0) + 1

        per_label = {}
        total_TP = total_FP = total_FN = 0
        for label in labels:
            TP = cm[label].get(label, 0)
            FP = sum(cm[other].get(label, 0) for other in labels if other != label)
            FN = sum(cm[label].get(other, 0) for other in labels if other != label)
            total_TP += TP
            total_FP += FP
            total_FN += FN
            prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            support = TP + FN
            per_label[label] = {
                "precision": _safe(prec),
                "recall": _safe(rec),
                "f1": _safe(f1),
                "support": int(support),
            }

        accuracy = (total_TP / n) if n > 0 else 0.0
        micro_prec = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0.0
        micro_rec = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0
        micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else 0.0
        macro_f1 = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0

        metrics["classification"] = {
            "accuracy": _safe(accuracy),
            "macro_f1": _safe(macro_f1),
            "micro_f1": _safe(micro_f1),
            "per_label": per_label,
            "confusion_matrix": cm,
        }

    return metrics
