import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.autoencoder import CNNLSTMAutoencoder
from src.models.conformal_ae import ConformalAutoencoder
from src.preprocessing.data_processor import DataProcessor
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.visualization import PlotGenerator


def generate_single_test_results(
        data_path: str,
        model_path: str,
        inflation: float = 0.01,
        output_dir: str = 'results/figures'
) -> dict:

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"Loading model from {model_path}")
    autoencoder = CNNLSTMAutoencoder(window_size=50, n_features=None)
    autoencoder.load_model(model_path)

    # Initialize components
    processor = DataProcessor(window_size=50)
    metrics_calculator = MetricsCalculator()
    plot_generator = PlotGenerator()

    # Set all start indices to 0 for visualization
    fault_labels = ['hits_2', 'bad_conection', 'blocked_1', 'blocked_2', 'DoS_attack',
                    'high_blocked', 'hits_1', 'hits_3', 'plastic_bag', 'poly_2', 'poly_7',
                    'second_blocked', 'spoofing', 'wet_sensor']
    sampling_start_indices = {label: 0 for label in fault_labels}

    # Preprocess data
    print("Preprocessing data...")
    initial_data = processor.preprocess_data(data_path)
    data = processor.preprocess_data(
        data_path,
        sampling_start_indices=sampling_start_indices,
        scaler=initial_data['scaler'],
        max_fault_samples=100  # Use fewer samples for visualization
    )

    # Update autoencoder's n_features
    if autoencoder.n_features is None:
        autoencoder.n_features = data['n_features']

    # Initialize conformal predictor
    conformal_ae = ConformalAutoencoder(autoencoder, significance_level=0.05)

    # Calibrate
    print("Calibrating conformal predictor...")
    conformal_ae.calibrate(data['X_calibration_normal'])

    # Predict with adaptive threshold
    print("Making predictions...")
    y_pred, scores, thresholds = conformal_ae.predict_with_adaptive_threshold(
        data['X_test'],
        update_calibration=True,
        inflation=inflation,
        verbose=True
    )

    # Generate confusion matrix
    print("\nGenerating confusion matrix...")
    cm_path = os.path.join(output_dir, 'confusion_matrix.pdf')
    metrics = plot_generator.plot_confusion_matrix(
        data['y_true'],
        y_pred,
        save_path=cm_path
    )

    # Print metrics
    metrics_calculator.print_metrics(metrics)

    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(output_dir, 'single_test_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to {metrics_path}")

    return metrics


def generate_comparison_plots(
        results_path: str = 'results/metrics/conformal_ae_results.csv',
        output_dir: str = 'results/figures'
) -> None:

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load results
    if not os.path.exists(results_path):
        print(f"Results file not found: {results_path}")
        print("Please run experiments first using run_conformal.py")
        return

    results_df = pd.read_csv(results_path)
    plot_generator = PlotGenerator()

    # Generate FAR comparison plot
    print("Generating FAR comparison plot...")

    # Example data for different methods (you can load this from actual results)
    far_data = {
        'PCA': 0.0757,
        'CP + PCA': 0.0096,
        'k-NN': 0.0591,
        'CP + k-NN': 0.0112,
        'OC-SVM': 0.0489,
        'CP + OC-SVM': 0.0193,
        'IF': 0.0494,
        'CP + IF': 0.0334,
        'CNN-LSTM': 0.0503,
        'CP + CNN-LSTM': 0.0070,
        'AE': 0.0513,
        'CP + AE': results_df['false_alarm_rate'].mean()
    }

    far_plot_path = os.path.join(output_dir, 'far_comparison.png')
    plot_generator.plot_far_comparison(far_data, save_path=far_plot_path)
    print(f"FAR comparison plot saved to {far_plot_path}")

    print("\nAll results generated successfully!")


def main(args):
    """Main function to generate all results."""

    # Set random seed
    np.random.seed(args.seed)

    if args.mode == 'single':
        # Generate single test results with visualization
        generate_single_test_results(
            data_path=args.data_path,
            model_path=args.model,
            inflation=args.inflation,
            output_dir=args.output_dir
        )

    elif args.mode == 'comparison':
        # Generate comparison plots from existing results
        generate_comparison_plots(
            results_path=args.results_path,
            output_dir=args.output_dir
        )

    elif args.mode == 'all':
        # Generate both single test and comparison plots
        print("=== Generating Single Test Results ===")
        generate_single_test_results(
            data_path=args.data_path,
            model_path=args.model,
            inflation=args.inflation,
            output_dir=args.output_dir
        )

        print("\n=== Generating Comparison Plots ===")
        generate_comparison_plots(
            results_path=args.results_path,
            output_dir=args.output_dir
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Results and Visualizations')
    parser.add_argument('--mode', type=str, choices=['single', 'comparison', 'all'],
                        default='all', help='Generation mode')
    parser.add_argument('--data-path', type=str, default='data/data.csv',
                        help='Path to data file')
    parser.add_argument('--model', type=str, default='results/models/autoencoder.h5',
                        help='Path to trained model')
    parser.add_argument('--results-path', type=str,
                        default='results/metrics/conformal_ae_results.csv',
                        help='Path to results CSV for comparison plots')
    parser.add_argument('--inflation', type=float, default=0.01,
                        help='Inflation parameter')
    parser.add_argument('--output-dir', type=str, default='results/figures',
                        help='Output directory for figures')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()
    main(args)