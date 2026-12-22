"""Run the released stages on random inputs.

The scores are random numbers. This script checks the data flow only and does
not reproduce any result from the paper.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cogeograsp.pipeline import reselect  # noqa: E402
from cogeograsp.types import Proposals  # noqa: E402


def main():
    config = json.loads((ROOT / "configs/economicgrasp_kinect.json").read_text())
    rng = np.random.default_rng(0)
    m = 8
    proposals = Proposals(
        centers=rng.normal(size=(m, 3)),
        approaches=rng.normal(size=(m, 3)),
        rotation_scores=rng.random((m, 12)),
        depth_scores=rng.random((m, 4)),
        widths=rng.random(m) * 0.1,
        scores=rng.random(m),
        features=rng.normal(size=(m, 320)),
    )
    grasps = reselect(proposals, lambda p, r, d: rng.random(r.shape), config)
    print("proposal rotation depth score")
    for row in zip(grasps.proposal, grasps.rotation, grasps.depth, grasps.score):
        print("%8d %8d %5d %5.2f" % row)


if __name__ == "__main__":
    main()
