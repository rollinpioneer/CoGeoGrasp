import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cogeograsp import expand_candidates, fuse_scores, select_poses
from cogeograsp.pipeline import reselect
from cogeograsp.types import Proposals
from pose_selection import should_replace


def test_candidates_start_with_the_decoded_pose():
    rng = np.random.default_rng(1)
    rotation, depth = rng.random((50, 12)), rng.random((50, 4))
    r, d = expand_candidates(rotation, depth)
    assert r.shape == d.shape == (50, 6)
    assert np.array_equal(r[:, 0], rotation.argmax(1))
    assert np.array_equal(d[:, 0], depth.argmax(1))
    assert all(len(set(zip(a, b))) == 6 for a, b in zip(r, d))


def test_selection_requires_more_than_the_margin():
    q = np.array([[0.5, 0.54, 0.1], [0.5, 0.56, 0.1], [0.9, 0.2, 0.3]])
    assert select_poses(q).tolist() == [0, 1, 0]
    assert not should_replace(0.5, 0.54)
    assert should_replace(0.5, 0.56)


def test_fusion_weight_limits():
    s, q = np.array([1.0, 2.0, 3.0]), np.array([0.9, 0.5, 0.1])
    assert np.argmax(fuse_scores(s, q, 0.0)) == 2
    assert np.argmax(fuse_scores(s, q, 1.0)) == 0
    assert np.allclose(fuse_scores(np.ones(3), np.ones(3)), 0)


def test_pipeline_orders_grasps_and_checks_shapes():
    rng = np.random.default_rng(2)
    p = Proposals(None, None, rng.random((20, 12)), rng.random((20, 4)), None, rng.random(20), None)
    config = dict(num_rotations=3, num_depths=2, switch_margin=0.05, fusion_weight=0.7)
    out = reselect(p, lambda _, r, d: rng.random(r.shape), config)
    assert np.all(np.diff(out.score) <= 0)
    assert sorted(out.proposal) == list(range(20))
    with pytest.raises(ValueError):
        reselect(p, lambda _, r, d: np.zeros((20, 2)), config)
