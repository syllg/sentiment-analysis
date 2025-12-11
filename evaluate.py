import logging
import math
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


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

    label_counts = results_df["label"].value_counts().to_dict() if total_samples > 0 else {}
    label_percentages = {
        label: (count / total_samples * 100) if total_samples > 0 else 0.0
        for label, count in label_counts.items()
    }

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
        for label in results_df["label"].unique():
            label_scores = results_df[results_df["label"] == label]["score"]
            score_by_label[label] = {
                "mean": _safe(label_scores.mean()),
                "std": _safe(label_scores.std()),
                "min": _safe(label_scores.min()),
                "max": _safe(label_scores.max()),
            }
    metrics["score_by_label"] = score_by_label
    return metrics
