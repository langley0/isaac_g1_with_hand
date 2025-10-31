from __future__ import annotations

from typing import Any

from pxr import Usd

from isaaclab.assets import Articulation

__all__ = ["Task"]


class Task(dict):
    """Dictionary-like task container with a callable joint target hook."""

    def __init__(
        self,
        *,
        robot: Articulation,
        target_prim: Any,
        joint_target: Any | None = None,
        **kwargs: Any,
    ):
        resolved_target = self._resolve_target_prim(target_prim)
        super().__init__(**kwargs)
        self._robot = robot
        self._target_prim = target_prim
        self["target"] = resolved_target
        if joint_target is not None:
            self["joint_target"] = joint_target

    def target(self):
        if "joint_target" not in self:
            compute_fn = getattr(self, "_compute_target", None)
            if callable(compute_fn):
                self["joint_target"] = compute_fn()
        return self.get("joint_target")

    def usd_target(self) -> Usd.Prim:
        return self["target"]

    @staticmethod
    def _resolve_target_prim(target_prim: Any) -> Usd.Prim:
        if isinstance(target_prim, Usd.Prim):
            return target_prim

        prim_attr = getattr(target_prim, "prim", None)
        if isinstance(prim_attr, Usd.Prim):
            return prim_attr

        get_prim_fn = getattr(target_prim, "get_prim", None)
        if callable(get_prim_fn):
            prim_candidate = get_prim_fn()
            if isinstance(prim_candidate, Usd.Prim):
                return prim_candidate

        raise TypeError(
            f"Task target must resolve to Usd.Prim, received {type(target_prim).__name__}."
        )
