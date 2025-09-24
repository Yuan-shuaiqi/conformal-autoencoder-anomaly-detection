import numpy as np
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
from typing import Dict, Tuple


class MetricsCalculator:
    """Calculate and manage performance metrics for anomaly detection."""

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                          scores: np.ndarray = None) -> Dict[str, float]:

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'false_alarm_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp
        }

        # Add AUROC if scores provided
        if scores is not None and len(np.unique(y_true)) > 1:
            metrics['auroc'] = roc_auc_score(y_true, scores)

        return metrics

    @staticmethod
    def calculate_summary_statistics(metrics_list: list) -> Dict[str, Tuple[float, float]]:

        import pandas as pd

        metrics_df = pd.DataFrame(metrics_list)
        summary = {}

        for metric in metrics_df.columns:
            summary[metric] = (
                metrics_df[metric].mean(),
                metrics_df[metric].std()
            )

        return summary

    @staticmethod
    def print_metrics(metrics: Dict[str, float], prefix: str = "") -> None:

        print(f"{prefix}=== Performance Metrics ===")
        print(f"{prefix}Accuracy:         {metrics.get('accuracy', 0):.4f}")
        print(f"{prefix}Precision:        {metrics.get('precision', 0):.4f}")
        print(f"{prefix}Recall:           {metrics.get('recall', 0):.4f}")
        print(f"{prefix}F1-Score:         {metrics.get('f1_score', 0):.4f}")
        print(f"{prefix}False Alarm Rate: {metrics.get('false_alarm_rate', 0):.4f}")
        if 'auroc' in metrics:
            print(f"{prefix}AUROC:           {metrics['auroc']:.4f}")