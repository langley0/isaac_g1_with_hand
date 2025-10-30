import torch
from isaaclab.assets import Articulation
from isaacsim.core.utils.prims import XFormPrim

from .base import Task
from .utils import resolve_target_label

__all__ = ["SecureGraspTask"]


class SecureGraspTask(Task):
    """Hold the reach pose during hand closure."""

    def __init__(
        self,
        robot: Articulation,
        target_prim: XFormPrim,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self._device = device
        self._dtype = dtype
        self._target_label = resolve_target_label(target_prim)
        super().__init__(
            robot=robot,
            target_prim=target_prim,
            name=f"secure_grasp_{self._target_label}",
            target=self._compute_target(),
            position_tolerance=0.02,
            velocity_tolerance=0.05,
        )

    def _compute_target(self) -> torch.Tensor:
        return torch.tensor(
            [0.95, -1.05, 0.25, 1.45, 0.0, -0.85, 0.35],
            dtype=self._dtype,
            device=self._device,
        )
