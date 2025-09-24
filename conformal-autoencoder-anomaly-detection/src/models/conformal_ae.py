import numpy as np
from typing import Optional, Tuple, Dict


class ConformalAutoencoder:

    def __init__(self, autoencoder, significance_level: float = 0.05):

        self.autoencoder = autoencoder
        self.significance_level = significance_level
        self.calibration_scores = None
        self.threshold = None

    def calibrate(self, X_calibration: np.ndarray) -> None:

        # Compute reconstruction errors on calibration set
        self.calibration_scores = self.autoencoder.compute_reconstruction_error(X_calibration)

        # Compute initial threshold
        self.threshold = self._compute_threshold(self.calibration_scores)

        print(f"Calibration complete. Initial threshold: {self.threshold:.4f}")

    def _compute_threshold(self, scores: np.ndarray) -> float:

        N = len(scores)
        quantile_value = np.clip(
            np.ceil((N + 1) * (1 - self.significance_level)) / N,
            0, 1
        )
        threshold = np.quantile(scores, quantile_value, method='higher')
        return threshold

    def _quantile_adjustment(self, r_hat: float, alpha: float) -> float:

        C = (2 * alpha - np.floor(alpha)) * (np.floor(alpha) + 1) / (
                np.ceil(1 - alpha) * ((1 - 2 * alpha) + 1 + np.floor(alpha))
        )
        adjusted_quantile = np.where(
            r_hat < (1 - alpha),
            C * (r_hat - (1 - alpha)),
            r_hat - (1 - alpha)
        )
        return adjusted_quantile

    def tqa_b_quantile_adjustment(
            self,
            mse_calibration: np.ndarray,
            beta: float = 0.8,
            rho: float = 0.8,
            verbose: bool = False
    ) -> float:

        N = len(mse_calibration)
        residuals = mse_calibration

        # Apply exponential weighting
        weights = beta ** np.arange(len(residuals))[::-1]
        weighted_residuals = np.cumsum(weights * residuals) / np.arange(1, len(residuals) + 1, dtype=np.float64)

        # Estimate rank for last residual
        sorted_residuals = np.sort(weighted_residuals)
        last_element = weighted_residuals[-1]
        rank_last_element = np.where(sorted_residuals == last_element)[0][0]
        quantile_of_last_residual = np.float64(rank_last_element / len(weighted_residuals))

        if verbose:
            print(f"quantile_of_last_residual: {quantile_of_last_residual}")

        # Apply quantile adjustment
        quantile_adjusted = self._quantile_adjustment(
            quantile_of_last_residual,
            self.significance_level
        )
        quantile_adjusted = quantile_adjusted * rho

        # Compute adjusted threshold
        quantile_value = np.clip(
            np.ceil((N + 1) * (1 - self.significance_level + quantile_adjusted)) / N,
            0, 1
        )

        if verbose:
            print(f"quantile_value: {quantile_value}")

        adjusted_threshold = np.quantile(mse_calibration, quantile_value, method='higher')

        return adjusted_threshold

    def predict_with_adaptive_threshold(
            self,
            X_test: np.ndarray,
            update_calibration: bool = True,
            inflation: float = 0.01,
            verbose: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        # Compute reconstruction errors
        scores = self.autoencoder.compute_reconstruction_error(X_test)

        # Initialize with calibration scores
        mse_calibration = self.calibration_scores.copy()
        initial_mse_calibration = mse_calibration.copy()

        # Store dynamic thresholds
        dynamic_thresholds = []

        # Process each test sample
        for i in range(len(scores)):
            if update_calibration:
                # Check if current sample should update calibration set
                update_threshold = np.percentile(initial_mse_calibration, 100) * (1 + inflation)

                if scores[i] < update_threshold:
                    # Update calibration set (sliding window)
                    mse_calibration = mse_calibration[1:]
                    mse_calibration = np.concatenate([mse_calibration, [scores[i]]])

            # Compute adaptive threshold
            adjusted_threshold = self.tqa_b_quantile_adjustment(mse_calibration, verbose=verbose and i == 0)
            dynamic_thresholds.append(adjusted_threshold)

        dynamic_thresholds = np.array(dynamic_thresholds)

        # Make predictions
        predictions = scores > dynamic_thresholds

        return predictions.astype(int), scores, dynamic_thresholds

    def compute_p_value(self, test_score: float) -> float:

        if self.calibration_scores is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        count_geq = np.sum(self.calibration_scores >= test_score)
        p_value = (count_geq + 1) / (len(self.calibration_scores) + 1)
        return p_value

    def evaluate(
            self,
            y_true: np.ndarray,
            y_pred: np.ndarray,
            scores: Optional[np.ndarray] = None
    ) -> Dict[str, float]:

        from sklearn.metrics import (
            confusion_matrix, accuracy_score, precision_score,
            recall_score, f1_score, roc_auc_score
        )

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'false_alarm_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp
        }

        # Add AUROC if scores provided
        if scores is not None and len(np.unique(y_true)) > 1:
            metrics['auroc'] = roc_auc_score(y_true, scores)

        return metrics