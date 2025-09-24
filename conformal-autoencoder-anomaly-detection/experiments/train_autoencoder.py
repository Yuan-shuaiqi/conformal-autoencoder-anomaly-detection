import os
import sys
import argparse
import yaml
import numpy as np
import pickle
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.autoencoder import CNNLSTMAutoencoder
from src.preprocessing.data_processor import DataProcessor
from src.utils.config import ConfigManager


def main(args):
    """Main training function."""

    # Load configuration
    config_manager = ConfigManager(args.config) if args.config else ConfigManager()

    # Set random seed for reproducibility
    np.random.seed(args.seed)

    # Initialize data processor
    print("Loading and preprocessing data...")
    processor = DataProcessor(window_size=config_manager.get('data.window_size', 50))

    # Preprocess data
    data = processor.preprocess_data(
        args.data_path,
        train_ratio=config_manager.get('data.train_ratio', 0.6),
        calibration_ratio=config_manager.get('data.calibration_ratio', 0.3)
    )

    print(f"Training data shape: {data['X_train_normal'].shape}")
    print(f"Calibration data shape: {data['X_calibration_normal'].shape}")

    # Initialize autoencoder
    print("Building autoencoder model...")
    autoencoder = CNNLSTMAutoencoder(
        window_size=processor.window_size,
        n_features=data['n_features'],
        config=config_manager.get_model_config()
    )

    # Build model
    autoencoder.build_model()
    print(autoencoder.model.summary())

    # Train model
    print("Training model...")
    history = autoencoder.fit(
        X_train=data['X_train_normal'],
        X_val=data['X_calibration_normal']
    )

    # Save model
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, args.model_name)
    autoencoder.save_model(model_path)

    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.npy')
    np.save(history_path, history.history)
    print(f"Training history saved to {history_path}")

    # Evaluate on calibration set
    print("\nEvaluating on calibration set...")
    cal_errors = autoencoder.compute_reconstruction_error(data['X_calibration_normal'])
    print(f"Calibration MSE: {np.mean(cal_errors):.4f} ± {np.std(cal_errors):.4f}")

    # Save preprocessor for later use
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(processor, f)
    print(f"Preprocessor saved to {preprocessor_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train CNN-LSTM Autoencoder')
    parser.add_argument('--data-path', type=str, default='data/data.csv',
                        help='Path to data file')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='results/models',
                        help='Output directory for model')
    parser.add_argument('--model-name', type=str, default='autoencoder.h5',
                        help='Model filename')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()
    main(args)