from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV


def build_calibrator(model, method: str, x_val, y_val):
    if method == "none":
        return None
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError(f"Unsupported calibration method: {method}")
    calibrator = CalibratedClassifierCV(model, method=method, cv="prefit")
    calibrator.fit(x_val, y_val)
    return calibrator


def apply_calibration(proba: np.ndarray, calibrator: Any, method: str) -> np.ndarray:
    if method == "none" or calibrator is None:
        return proba
    # CalibratedClassifierCV wraps full pipeline; for V1 default none we pass through.
    return proba
