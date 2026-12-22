"""Pose critic (Section 4.2).

Interface only. The network, training code and weights are not part of this
partial release.
"""


class PoseCriticEnsemble:
    """Average the friction-robustness estimates of several pose critics."""

    @classmethod
    def from_checkpoints(cls, paths):
        raise NotImplementedError("The pose critic has not been released yet")

    def predict(self, features, pose_encoding, measurements, mask):
        """Return an [M, K] array of ensemble scores in [0, 1]."""
        raise NotImplementedError("The pose critic has not been released yet")
