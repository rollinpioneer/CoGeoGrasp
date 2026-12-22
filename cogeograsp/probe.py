"""Contact-geometry probe (Section 4.2 and Appendix C).

Interface only. The implementation is not part of this partial release.
"""

NUM_MEASUREMENTS = 33


def contact_geometry_probe(points, proposals, rotations, depths):
    """Measure the observed points in the gripper frame of each candidate.

    points: [N, 3] single-view point cloud.
    rotations, depths: [M, K] candidate classes from expand_candidates.
    Returns the measurements and the missing-value mask, both [M, K, 33].
    """
    raise NotImplementedError("The contact-geometry probe has not been released yet")
