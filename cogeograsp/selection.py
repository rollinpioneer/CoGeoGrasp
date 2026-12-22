"""Pose selection within a proposal (Section 4.3)."""

import numpy as np


def select_poses(q, margin=0.05):
    """Return the selected candidate index for each proposal.

    q is an [M, K] array of ensemble scores, with the decoded pose in column 0.
    The decoded pose is replaced only if the predicted gain exceeds the margin.
    """
    q = np.asarray(q)
    best = q.argmax(axis=1)
    gain = q[np.arange(len(q)), best] - q[:, 0]
    return np.where(gain > margin, best, 0)
