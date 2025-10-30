from isaaclab.assets import Articulation
from isaacsim.core.utils.prims import XFormPrim

__all__ = ["Task"]


class Task(dict):
    """Dictionary-like task container with a callable target() hook."""

    def __init__(
        self,
        *,
        robot: Articulation,
        target_prim: XFormPrim,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._robot = robot
        self._target_prim = target_prim

    def target(self):
        compute_fn = getattr(self, "_compute_target", None)
        if callable(compute_fn):
            return compute_fn()
        return self.get("target")
