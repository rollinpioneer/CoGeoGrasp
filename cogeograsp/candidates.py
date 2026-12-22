"""Candidate pose expansion (Section 4.1)."""

import numpy as np


def expand_candidates(rotation_scores, depth_scores, num_rotations=3, num_depths=2):
    """Pair the highest-scoring rotation and depth classes of each proposal.

    This version is for detectors that score rotation and depth separately.
    Returns two [M, K] arrays with K = num_rotations * num_depths. Column 0
    holds the pose decoded by the detector.
    """
    rotation_scores = np.asarray(rotation_scores)
    depth_scores = np.asarray(depth_scores)
    if len(rotation_scores) != len(depth_scores):
        raise ValueError("Rotation and depth scores must cover the same proposals")
    if not 1 <= num_rotations <= rotation_scores.shape[1]:
        raise ValueError("num_rotations is out of range")
    if not 1 <= num_depths <= depth_scores.shape[1]:
        raise ValueError("num_depths is out of range")
    rotations = np.argsort(-rotation_scores, axis=1, kind="stable")[:, :num_rotations]
    depths = np.argsort(-depth_scores, axis=1, kind="stable")[:, :num_depths]
    return np.repeat(rotations, num_depths, axis=1), np.tile(depths, (1, num_rotations))
