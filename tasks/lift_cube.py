import torch
from isaaclab.assets import Articulation
from isaacsim.core.utils.prims import XFormPrim

from .base import Task
from .utils import resolve_target_label

__all__ = ["LiftCubeTask"]


class LiftCubeTask(Task):
    """Lift the cube while maintaining alignment."""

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
            name=f"lift_{self._target_label}",
            target=self._compute_target(),
            position_tolerance=0.02,
            velocity_tolerance=0.05,
        )

    def _compute_target(self) -> torch.Tensor:
        return torch.tensor(
            [0.65, -0.55, 0.15, 1.2, 0.0, -0.55, 0.05],
            dtype=self._dtype,
            device=self._device,
        )
