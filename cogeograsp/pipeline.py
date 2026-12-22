"""Inference order of CoGeoGrasp (Algorithm 1)."""

import numpy as np

from .candidates import expand_candidates
from .ranking import fuse_scores
from .selection import select_poses
from .types import RankedGrasps


def reselect(proposals, score_candidates, config):
    """Re-select one pose per proposal and rank the results.

    score_candidates(proposals, rotations, depths) returns the [M, K] ensemble
    scores. In the full method it runs the contact-geometry probe and the pose
    critics. Collision detection and non-maximum suppression follow this step
    and use the detector's own code.
    """
    rotations, depths = expand_candidates(
        proposals.rotation_scores,
        proposals.depth_scores,
        config["num_rotations"],
        config["num_depths"],
    )
    q = np.asarray(score_candidates(proposals, rotations, depths))
    if q.shape != rotations.shape:
        raise ValueError("score_candidates must return one score per candidate")
    chosen = select_poses(q, config["switch_margin"])
    rows = np.arange(len(q))
    fused = fuse_scores(proposals.scores, q[rows, chosen], config["fusion_weight"])
    order = np.argsort(-fused, kind="stable")
    return RankedGrasps(
        proposal=order,
        rotation=rotations[rows, chosen][order],
        depth=depths[rows, chosen][order],
        score=fused[order],
    )
