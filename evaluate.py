"""Evaluation metrics for bounding-box regression (license plate detection)."""
import numpy as np


def iou(a, b):
    """Intersection over Union between boxes in [xmin, ymin, xmax, ymax] format.

    Accepts either two single boxes (shape (4,)) and returns a float, or two
    arrays of boxes (shape (N, 4)) and returns an array of N IoU values.
    Works for pixel or relative coordinates as long as both inputs match.
    """
    a = np.asarray(a, dtype='float64')
    b = np.asarray(b, dtype='float64')
    single = a.ndim == 1 and b.ndim == 1
    a, b = np.atleast_2d(a), np.atleast_2d(b)

    ix1 = np.maximum(a[:, 0], b[:, 0])
    iy1 = np.maximum(a[:, 1], b[:, 1])
    ix2 = np.minimum(a[:, 2], b[:, 2])
    iy2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)

    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a + area_b - inter

    result = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
    return float(result[0]) if single else result


def evaluate_boxes(y_true, y_pred, split_df):
    """Compute all box metrics for one split.

    Args:
        y_true: (N, 4) true boxes, relative coordinates (0..1).
        y_pred: (N, 4) predicted boxes, relative coordinates. Clipped to 0..1.
        split_df: DataFrame of the same split with 'width' and 'height' columns,
            used to convert errors back to original pixels.

    Returns:
        dict with mean_iou, iou_ge_0.5 (share of boxes with IoU >= 0.5),
        mae_px and rmse_px (errors in original image pixels).
    """
    y_pred = np.clip(y_pred, 0, 1)
    ious = iou(y_true, y_pred)
    scale = split_df[['width', 'height', 'width', 'height']].values
    err_px = (y_true - y_pred) * scale
    return {
        'mean_iou': float(ious.mean()),
        'iou_ge_0.5': float((ious >= 0.5).mean()),
        'mae_px': float(np.abs(err_px).mean()),
        'rmse_px': float(np.sqrt((err_px ** 2).mean())),
    }
