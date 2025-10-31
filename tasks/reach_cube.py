import torch
from isaaclab.assets import Articulation
from pxr import Usd, UsdGeom

from .base import Task
from .utils import resolve_target_label

__all__ = ["ReachCubeTask"]


class ReachCubeTask(Task):
    """Approach the cube before grasp."""

    def __init__(
        self,
        robot: Articulation,
        target_prim: Usd.Prim,
        device: torch.device,
        dtype: torch.dtype,
        hand_joint_names: list[str],
    ):
        self._device = device
        self._dtype = dtype
        self._target_label = resolve_target_label(target_prim)
        self._hand_joint_names = tuple(hand_joint_names)
        self["target"] = target_prim
        super().__init__(
            robot=robot,
            target_prim=target_prim,
            name=f"reach_{self._target_label}",
            joint_target=self._compute_target(),
            position_tolerance=0.02,
            velocity_tolerance=0.05,
            joint_names=self._hand_joint_names,
        )
        self["palm_target_position"] = self._compute_palm_target_position()

    def _compute_target(self) -> torch.Tensor:
        
        prim = self.usd_target()
        xformable = UsdGeom.Xformable(prim)
        world_transform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        print(world_transform)

        hand_targets = torch.zeros(
            len(self._hand_joint_names),
            dtype=self._dtype,
            device=self._device,
        )
        return hand_targets

    def _compute_palm_target_position(self) -> torch.Tensor:
        prim = self.usd_target()
        xformable = UsdGeom.Xformable(prim)
        world_transform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        translation = world_transform.ExtractTranslation()
    
        return torch.tensor(
            (translation[0], translation[1], translation[2]),
            dtype=self._dtype,
            device=self._device,
        )

    def target(self) -> torch.Tensor:
        self["palm_target_position"] = self._compute_palm_target_position()
        return super().target()
