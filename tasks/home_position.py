import torch
from isaaclab.assets import Articulation
from isaacsim.core.utils.prims import XFormPrim

from .base import Task

__all__ = ["HomePositionTask"]


class HomePositionTask(Task):
    """Neutral ready pose."""

    def __init__(
        self,
        robot: Articulation,
        target_prim: XFormPrim,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self._device = device
        self._dtype = dtype
        super().__init__(
            robot=robot,
            target_prim=target_prim,
            name="home_position",
            target=self._compute_target(),
            position_tolerance=0.02,
        )

    def _compute_target(self) -> torch.Tensor:
        return torch.tensor(
            [0.45, -0.65, 0.2, 1.05, 0.0, -0.7, 0.1],
            dtype=self._dtype,
            device=self._device,
        )
