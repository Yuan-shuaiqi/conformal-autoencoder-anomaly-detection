import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, LSTM, Conv1D, Conv1DTranspose,
    BatchNormalization, Dropout, Activation
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from typing import Dict, Optional, Tuple


class CNNLSTMAutoencoder:
    """CNN-LSTM Autoencoder for time series anomaly detection."""

    def __init__(self, window_size: int, n_features: int, config: Optional[Dict] = None):

        self.window_size = window_size
        self.n_features = n_features
        self.config = config or self._default_config()
        self.model = None
        self.history = None

    def _default_config(self) -> Dict:
        """Default model configuration."""
        return {
            'conv_filters': [64, 32],
            'lstm_units': [32, 16],
            'dropout_rate': 0.3,
            'learning_rate': 0.001,
            'batch_size': 128,
            'epochs': 50
        }

    def build_model(self) -> Model:
        """Build the CNN-LSTM autoencoder architecture."""
        input_layer = Input(shape=(self.window_size, self.n_features))

        # Encoder
        x = input_layer

        # Convolutional layers
        x = Conv1D(64, kernel_size=3, padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(self.config['dropout_rate'])(x)

        x = Conv1D(32, kernel_size=3, padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(self.config['dropout_rate'])(x)

        # LSTM layers
        x = LSTM(32, return_sequences=True)(x)

        # Latent representation
        latent = LSTM(16, return_sequences=True)(x)

        # Decoder
        x = LSTM(32, return_sequences=True)(latent)

        # Transposed convolutional layers
        x = Conv1DTranspose(32, kernel_size=3, padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(self.config['dropout_rate'])(x)

        x = Conv1DTranspose(64, kernel_size=3, padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(self.config['dropout_rate'])(x)

        # Output layer
        output_layer = Conv1DTranspose(
            filters=self.n_features,
            kernel_size=3,
            activation='sigmoid',
            padding='same'
        )(x)

        # Create model
        self.model = Model(inputs=input_layer, outputs=output_layer)

        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=self.config['learning_rate']),
            loss='mse'
        )

        return self.model

    def fit(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None,
            callbacks: Optional[list] = None):

        if self.model is None:
            self.build_model()

        # Default callbacks
        if callbacks is None:
            callbacks = [
                EarlyStopping(
                    monitor='val_loss' if X_val is not None else 'loss',
                    patience=10,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor='val_loss' if X_val is not None else 'loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]

        # Train model
        validation_data = (X_val, X_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train, X_train,
            batch_size=self.config['batch_size'],
            epochs=self.config['epochs'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:

        return self.model.predict(X)

    def compute_reconstruction_error(self, X: np.ndarray) -> np.ndarray:

        X_reconstructed = self.predict(X)
        errors = np.mean(np.square(X - X_reconstructed), axis=(1, 2))
        return errors

    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")