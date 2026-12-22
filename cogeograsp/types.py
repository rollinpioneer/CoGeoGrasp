"""Data passed between the stages of the pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Proposals:
    """Output of a frozen detector for one frame, with M proposals."""

    centers: np.ndarray          # [M, 3] seed points
    approaches: np.ndarray       # [M, 3] approach directions
    rotation_scores: np.ndarray  # [M, A] scores of the in-plane rotation classes
    depth_scores: np.ndarray     # [M, D] scores of the approach-depth classes
    widths: np.ndarray           # [M] predicted jaw openings
    scores: np.ndarray           # [M] detector scores used for ranking
    features: np.ndarray         # [M, F] detector features


@dataclass
class RankedGrasps:
    """One selected pose per proposal, in descending order of the fused score."""

    proposal: np.ndarray  # [M] index into the detector proposals
    rotation: np.ndarray  # [M] selected rotation class
    depth: np.ndarray     # [M] selected depth class
    score: np.ndarray     # [M] fused score
