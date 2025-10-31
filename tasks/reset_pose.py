import torch
from isaaclab.assets import Articulation

from .base import Task

__all__ = ["ResetPoseTask"]


class ResetPoseTask(Task):
    """Neutral ready pose captured from the robot's current joint state."""

    def __init__(
        self,
        robot: Articulation,
        target_prim: any,
        device: torch.device,
        dtype: torch.dtype,
        joint_names: list[str],
    ):
        self._device = device
        self._dtype = dtype
        self._joint_names = tuple(joint_names)
        self._joint_indices = self._resolve_joint_indices(robot, self._joint_names)
        self._target_pose = self._capture_joint_pose(robot)

        super().__init__(
            robot=robot,
            target_prim=target_prim,
            name="reset_pose",
            joint_target=self._target_pose,
            position_tolerance=0.02,
            joint_names=self._joint_names,
        )

    def _resolve_joint_indices(
        self,
        robot: Articulation,
        joint_names: tuple[str, ...],
    ) -> list[int]:
        joint_indices, _ = robot.find_joints(joint_names)
        return [int(index) for index in joint_indices]

    def _capture_joint_pose(self, robot: Articulation) -> torch.Tensor:
        joint_pos = robot.data.joint_pos.to(device=self._device, dtype=self._dtype)
        if joint_pos.ndim > 1:
            joint_pos = joint_pos[0]
        return joint_pos[self._joint_indices].clone()

    def _compute_target(self) -> torch.Tensor:
        return self._target_pose
