"""Small helpers shared by the whole project."""
import os
import random

import numpy as np
import yaml


def load_config(path="configs/base.yaml"):
    """Read a YAML config file and return it as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    """Fix the random seeds so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass  # tensorflow not installed: python and numpy seeds are still set
