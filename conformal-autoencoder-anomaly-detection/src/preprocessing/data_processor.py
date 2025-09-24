import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, Optional, Tuple, List


class DataProcessor:
    """Data preprocessing for time series anomaly detection."""

    def __init__(self, window_size: int = 50):
  
        self.window_size = window_size
        self.scaler = None
        self.feature_names = None

    def create_time_windows(self, data: np.ndarray) -> np.ndarray:
        """
        Create sliding windows from time series data.

        """
        if len(data) < self.window_size:
            raise ValueError(f"Data length ({len(data)}) is less than window size ({self.window_size})")

        windows = []
        for i in range(len(data) - self.window_size + 1):
            windows.append(data[i:i + self.window_size])
        return np.array(windows)

    def preprocess_data(
            self,
            file_path: str,
            sampling_start_indices: Optional[Dict[str, int]] = None,
            scaler: Optional[MinMaxScaler] = None,
            train_ratio: float = 0.6,
            calibration_ratio: float = 0.3,
            max_fault_samples: int = 500
    ) -> Dict:

        # Load data
        data = pd.read_csv(file_path)

        # Separate normal and fault data
        normal_data = data[data['Label'] == 'normal'].drop(columns=['Timestamps', 'Label'])
        fault_data = data[data['Label'] != 'normal']

        # Determine columns to scale
        cols_to_scale = normal_data.columns.tolist()

        # Initialize or use provided scaler
        if scaler is None:
            self.scaler = MinMaxScaler()
            normalized_normal_data = self.scaler.fit_transform(normal_data[cols_to_scale])
            self.scaler.feature_names_in_ = cols_to_scale
            self.feature_names = cols_to_scale
        else:
            self.scaler = scaler
            normalized_normal_data = self.scaler.transform(normal_data[self.scaler.feature_names_in_])

        # Process fault data
        fault_data_scaled = fault_data.copy()
        fault_data_scaled[self.scaler.feature_names_in_] = self.scaler.transform(
            fault_data[self.scaler.feature_names_in_]
        )

        # Create windows for normal data
        X_normal_full = self.create_time_windows(normalized_normal_data)

        # Process fault data by class
        fault_labels = fault_data['Label'].unique()
        X_fault_list = []
        fault_sizes = {}

        if sampling_start_indices is None:
            sampling_start_indices = {label: 0 for label in fault_labels}

        for label in fault_labels:
            fault_class_data = fault_data_scaled[fault_data_scaled['Label'] == label][
                self.scaler.feature_names_in_].values

            if len(fault_class_data) <= self.window_size:
                continue

            windows = self.create_time_windows(fault_class_data)
            num_samples = len(windows)

            start_index = sampling_start_indices.get(label, 0)

            if num_samples <= max_fault_samples:
                sampled_windows = windows
            else:
                if start_index + max_fault_samples > num_samples:
                    start_index = max(0, num_samples - max_fault_samples)
                sampled_windows = windows[start_index:start_index + max_fault_samples]

            X_fault_list.append(sampled_windows)
            fault_sizes[label] = len(sampled_windows)

        # Combine fault windows
        if len(X_fault_list) > 0:
            X_test_fault = np.concatenate(X_fault_list, axis=0)
        else:
            X_test_fault = np.array([])

        # Split normal data
        total_normal_samples = len(X_normal_full)
        train_index = int(total_normal_samples * train_ratio)
        calibration_index = int(total_normal_samples * (train_ratio + calibration_ratio))

        X_train_normal = X_normal_full[:train_index]
        X_calibration_normal = X_normal_full[train_index:calibration_index]
        X_test_normal = X_normal_full[calibration_index:]

        # Combine test data
        if X_test_fault.size > 0:
            X_test = np.concatenate([X_test_normal, X_test_fault], axis=0)
            y_true = np.concatenate([
                np.zeros(len(X_test_normal), dtype=int),
                np.ones(len(X_test_fault), dtype=int)
            ])
        else:
            X_test = X_test_normal
            y_true = np.zeros(len(X_test_normal), dtype=int)

        return {
            'X_train_normal': X_train_normal,
            'X_calibration_normal': X_calibration_normal,
            'X_test_normal': X_test_normal,
            'X_test_fault': X_test_fault,
            'X_test': X_test,
            'y_true': y_true,
            'fault_sizes': fault_sizes,
            'scaler': self.scaler,
            'n_features': X_train_normal.shape[2]
        }