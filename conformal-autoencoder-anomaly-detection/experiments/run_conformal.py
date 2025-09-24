import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.autoencoder import CNNLSTMAutoencoder
from src.models.conformal_ae import ConformalAutoencoder
from src.preprocessing.data_processor import DataProcessor
from src.evaluation.metrics import MetricsCalculator


def get_predefined_start_indices(test_round: int) -> dict:
    """Get predefined start indices for each fault type."""
    # Predefined indices from your original code
    indices = {
        'hits_2': [38, 10, 20, 46, 17, 6, 3, 7, 25, 50, 8, 26, 13, 42, 27, 38, 38, 36, 16, 5],
        'bad_conection': [15795, 14423, 6396, 3005, 10627, 15787, 7989, 7629, 6331, 6736,
                          13067, 9762, 206, 1059, 13931, 5530, 11649, 5855, 4389, 15708],
        'blocked_1': [0] * 20,
        'blocked_2': [0] * 20,
        'DoS_attack': [860, 1123, 747, 562, 600, 508, 702, 1275, 379, 391, 929, 960, 1038,
                       524, 1254, 648, 1136, 1248, 279, 659],
        'high_blocked': [1294, 2919, 2904, 1899, 2363, 775, 2449, 1016, 492, 1698, 3104,
                         3810, 1881, 1183, 2237, 317, 1636, 2432, 2931, 2811],
        'hits_1': [106, 130, 48, 54, 13, 34, 43, 39, 40, 32, 47, 100, 41, 70, 128, 50, 112,
                   146, 97, 146],
        'hits_3': [7, 21, 26, 2, 49, 13, 33, 20, 28, 4, 22, 46, 12, 50, 26, 41, 16, 1, 5, 25],
        'plastic_bag': [11284, 769, 25658, 3556, 11016, 35920, 37065, 23247, 2568, 3561,
                        11837, 13773, 22403, 22299, 6776, 663, 26736, 21556, 23509, 34754],
        'poly_2': [121, 343, 510, 646, 564, 1025, 995, 337, 1152, 230, 804, 642, 484, 577,
                   627, 1256, 1, 729, 751, 146],
        'poly_7': [466, 805, 699, 20, 897, 1021, 269, 878, 647, 1017, 98, 1028, 230, 681,
                   972, 441, 641, 246, 143, 863],
        'second_blocked': [13526, 2433, 9167, 11080, 9555, 11653, 13103, 9268, 9687, 6184,
                           2731, 7385, 6892, 14892, 5864, 12851, 14555, 4931, 8800, 1734],
        'spoofing': [37194, 5311, 189, 14502, 23483, 13417, 11534, 21271, 5258, 22662,
                     10965, 33270, 1678, 2693, 9474, 17675, 854, 32970, 27848, 18227],
        'wet_sensor': [0] * 20
    }

    return {label: indices[label][test_round] for label in indices}


def run_repeated_tests(
        data_path: str,
        model_path: str,
        num_tests: int = 20,
        significance_level: float = 0.05,
        inflation: float = 0.01,
        output_dir: str = 'results/metrics'
) -> pd.DataFrame:
   
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"Loading model from {model_path}")
    autoencoder = CNNLSTMAutoencoder(window_size=50, n_features=None)
    autoencoder.load_model(model_path)

    # Initialize data processor and metrics calculator
    processor = DataProcessor(window_size=50)
    metrics_calculator = MetricsCalculator()

    # Storage for results
    all_metrics = []

    # Run repeated tests
    for test_round in range(num_tests):
        print(f"\n=== Test Round {test_round + 1}/{num_tests} ===")

        # Get predefined start indices
        start_indices = get_predefined_start_indices(test_round)

        # Initial preprocessing to get scaler
        initial_data = processor.preprocess_data(data_path)

        # Preprocess data with specific start indices
        data = processor.preprocess_data(
            data_path,
            sampling_start_indices=start_indices,
            scaler=initial_data['scaler']
        )

        # Update autoencoder's n_features if needed
        if autoencoder.n_features is None:
            autoencoder.n_features = data['n_features']

        # Initialize conformal predictor
        conformal_ae = ConformalAutoencoder(
            autoencoder,
            significance_level=significance_level
        )

        # Calibrate
        conformal_ae.calibrate(data['X_calibration_normal'])

        # Predict with adaptive threshold
        y_pred, scores, thresholds = conformal_ae.predict_with_adaptive_threshold(
            data['X_test'],
            update_calibration=True,
            inflation=inflation,
            verbose=(test_round == 0)  # Only verbose for first round
        )

        # Calculate metrics
        metrics = metrics_calculator.calculate_metrics(data['y_true'], y_pred, scores)
        metrics['test_round'] = test_round
        all_metrics.append(metrics)

        # Print current metrics
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  FAR:       {metrics['false_alarm_rate']:.4f}")
        if 'auroc' in metrics:
            print(f"  AUROC:     {metrics['auroc']:.4f}")

    # Save results
    results_df = pd.DataFrame(all_metrics)
    results_path = os.path.join(output_dir, 'conformal_ae_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Calculate and print summary statistics
    summary = metrics_calculator.calculate_summary_statistics(all_metrics)
    print("\n=== Summary Statistics ===")
    for metric, (mean_val, std_val) in summary.items():
        if metric != 'test_round':
            print(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")

    # Save summary statistics
    summary_df = pd.DataFrame([{f'{k}_mean': v[0], f'{k}_std': v[1]}
                               for k, v in summary.items() if k != 'test_round'])
    summary_path = os.path.join(output_dir, 'conformal_ae_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path}")

    return results_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Conformal Prediction Experiments')
    parser.add_argument('--data-path', type=str, default='data/data.csv',
                        help='Path to data file')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained autoencoder model')
    parser.add_argument('--num-tests', type=int, default=20,
                        help='Number of test repetitions')
    parser.add_argument('--significance-level', type=float, default=0.05,
                        help='Significance level (alpha)')
    parser.add_argument('--inflation', type=float, default=0.01,
                        help='Inflation factor for calibration updates')
    parser.add_argument('--output-dir', type=str, default='results/metrics',
                        help='Output directory for results')

    args = parser.parse_args()

    results = run_repeated_tests(
        data_path=args.data_path,
        model_path=args.model,
        num_tests=args.num_tests,
        significance_level=args.significance_level,
        inflation=args.inflation,
        output_dir=args.output_dir
    )