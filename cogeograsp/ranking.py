"""Ranking across proposals (Section 4.3)."""

import numpy as np


def _standardise(values):
    values = np.asarray(values, dtype=np.float64)
    std = values.std()
    return (values - values.mean()) / std if std > 0 else np.zeros_like(values)


def fuse_scores(detector_scores, selected_q, weight=0.7):
    """Combine the standardised detector and critic scores within one frame."""
    return (1 - weight) * _standardise(detector_scores) + weight * _standardise(selected_q)
