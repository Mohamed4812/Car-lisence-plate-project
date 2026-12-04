"""Run from the repo root:  python -m pytest tests/   (or python tests/test_evaluate.py)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.evaluate import iou


def test_perfect_overlap():
    assert abs(iou((10, 10, 50, 50), (10, 10, 50, 50)) - 1.0) < 1e-6


def test_no_overlap():
    assert iou((10, 10, 30, 30), (50, 50, 70, 70)) == 0.0


def test_partial_overlap():
    assert abs(iou((10, 10, 50, 50), (20, 20, 60, 60)) - 0.391) < 1e-3


def test_batch():
    a = np.array([[0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.3, 0.3], [0.1, 0.1, 0.5, 0.5]])
    b = np.array([[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9], [0.2, 0.2, 0.6, 0.6]])
    r = iou(a, b)
    assert np.allclose(r, [1.0, 0.0, 0.391], atol=1e-3)


if __name__ == '__main__':
    test_perfect_overlap(); test_no_overlap(); test_partial_overlap(); test_batch()
    print("All IoU tests passed")
