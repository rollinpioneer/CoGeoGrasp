"""Interface for frozen grasp detectors."""

from abc import ABC, abstractmethod

from ..types import Proposals


class FrozenDetector(ABC):
    """Wrap a pretrained detector so that it returns proposals before decoding.

    Adapters for EconomicGrasp and GraspNet-baseline are not part of this
    partial release.
    """

    @abstractmethod
    def propose(self, points) -> Proposals:
        """Return the proposals for one single-view point cloud."""
