from isaacsim.core.utils.prims import XFormPrim

__all__ = ["resolve_target_label"]


def resolve_target_label(target: XFormPrim) -> str:
    prim_path = getattr(target, "prim_path", None)
    if prim_path:
        prim_path = prim_path.rstrip("/")
        return prim_path.split("/")[-1]
    return getattr(target, "name", "target")
