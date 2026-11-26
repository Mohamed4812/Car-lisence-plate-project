"""Training helpers. For now: the experiment log."""
import json
import os
from datetime import date

import pandas as pd

LOG_PATH = os.path.join("experiments", "experiment_log.csv")

LOG_COLUMNS = ['run_id', 'date', 'author', 'model', 'hyperparameters', 'seed',
               'train_time_s', 'n_params', 'train_mean_iou', 'val_mean_iou',
               'train_mae_px', 'val_mae_px']


def log_run(model, hyperparameters, train_m, val_m, train_time, n_params,
            author, seed=42, log_path=LOG_PATH):
    """Append one run to the experiment CSV and return its run_id.

    train_m / val_m are dicts from evaluate_boxes (keys: mean_iou, mae_px).
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
    else:
        log = pd.DataFrame(columns=LOG_COLUMNS)
    row = {
        'run_id': 'R%03d' % (len(log) + 1), 'date': str(date.today()), 'author': author,
        'model': model, 'hyperparameters': json.dumps(hyperparameters), 'seed': seed,
        'train_time_s': round(train_time, 2), 'n_params': n_params,
        'train_mean_iou': round(train_m['mean_iou'], 4), 'val_mean_iou': round(val_m['mean_iou'], 4),
        'train_mae_px': round(train_m['mae_px'], 2), 'val_mae_px': round(val_m['mae_px'], 2),
    }
    new_row = pd.DataFrame([row])
    log = new_row if log.empty else pd.concat([log, new_row], ignore_index=True)
    log.to_csv(log_path, index=False)
    return row['run_id']
