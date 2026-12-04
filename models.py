"""Baseline models for license plate box regression (no CNNs yet)."""
import cv2
import numpy as np
from sklearn.linear_model import Ridge


def mean_box_baseline(y_train):
    """Trivial baseline: the average training box, shape (4,), relative coords."""
    return y_train.mean(axis=0)


def predict_mean_box(mean_box, n):
    """Repeat the mean box n times -> (n, 4) predictions."""
    return np.tile(mean_box, (n, 1))


def to_gray_flat(X, size=32):
    """Convert (N, H, W, 3) RGB images in 0..1 to (N, size*size) grayscale vectors."""
    out = []
    for img in X:
        g = cv2.cvtColor((img * 255).astype('uint8'), cv2.COLOR_RGB2GRAY)
        out.append(cv2.resize(g, (size, size)).flatten() / 255.0)
    return np.array(out, dtype='float32')


def ridge_baseline(G_train, y_train, alpha=10.0, seed=42):
    """Fit Ridge regression on flattened grayscale pixels and return the model."""
    model = Ridge(alpha=alpha, random_state=seed)
    model.fit(G_train, y_train)
    return model


def build_mlp_baseline(input_dim=32 * 32, units=64, lr=1e-3):
    """Single-hidden-layer MLP: Dense(units, relu) -> Dense(4, sigmoid), MSE loss.

    With the defaults it has 1024*64+64 + 64*4+4 = 65,860 parameters.
    TensorFlow is imported here so the rest of the module works without it.
    """
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(units, activation='relu'),
        tf.keras.layers.Dense(4, activation='sigmoid'),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='mse')
    return model
