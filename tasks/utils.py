from pxr import Usd, UsdGeom, Gf

__all__ = [
    "resolve_target_label",
    "get_prim_world_pose",
]


def resolve_target_label(target: any) -> str:
    prim_path = getattr(target, "prim_path", None)
    if prim_path:
        prim_path = prim_path.rstrip("/")
        return prim_path.split("/")[-1]
    return getattr(target, "name", "target")


def get_prim_world_xform(prim: Usd.Prim, time=Usd.TimeCode.Default()):
    """
    prim의 월드 변환을 4x4 행렬로 반환.
    - prim: Usd.Prim (Xformable가 아니어도 상위 트리의 변환을 모두 곱해서 월드행렬을 반환함)
    - time: Usd.TimeCode (키프레임/시뮬레이션 타임 있을 때 사용)
    """
    cache = UsdGeom.XformCache(time)
    return cache.GetLocalToWorldTransform(prim)  # Gf.Matrix4d

def decompose_gf_matrix(M: Gf.Matrix4d):
    """
    Gf.Matrix4d -> (pos, quat_wxyz, scale) 로 분해
    """
    t = M.ExtractTranslation()              # Gf.Vec3d
    r = M.ExtractRotation().GetQuat()       # Gf.Quatd (w + xi + yj + zk)
    s = M.ExtractScaling()                  # Gf.Vec3d
    pos = (float(t[0]), float(t[1]), float(t[2]))
    quat = (float(r.GetReal()),
            float(r.GetImaginary()[0]),
            float(r.GetImaginary()[1]),
            float(r.GetImaginary()[2]))
    scale = (float(s[0]), float(s[1]), float(s[2]))
    return pos, quat, scale

def get_prim_world_pose(prim: Usd.Prim, time=Usd.TimeCode.Default()):
    """
    편의 함수: (pos R3, quat wxyz, scale R3, world_matrix) 반환
    """
    M = get_prim_world_xform(prim, time)
    pos, quat, scale = decompose_gf_matrix(M)
    return pos, quat, scale, M


import torch
import math

def make_goal_from_target(target, approach_dist=0.04):
    # cube_pose: (pos: [x,y,z], quat: [w,x,y,z])  월드좌표의 큐브 포즈
    p = torch.tensor(target, dtype=torch.float32, device="cuda")

    # 위쪽을 향하는 기준 벡터
    z_up = [0, 0, 1]

    # 큐브 윗면 노멀(z+)을 따라 손바닥이 내려오게: 손바닥의 -z가 큐브 +z와 정렬되도록
    # 회전은 사용 환경에 맞춰 바꿔도 됨 (여기선 '손바닥 -Z == 큐브 +Z' 가이드만 반영)
    p_goal = p + z_up * (0.5*0.08 + approach_dist)  # (큐브 half-size 0.04m + 접근 0.04m)

    return p_goal

# def solve_arm_ik(robot, arm_joint_names, eef_link_name, q_init, T_goal,
#                  iters=64, pos_w=1.0, rot_w=0.3, damping=1e-3):
#     """
#     robot: isaaclab.assets.Articulation
#     q_init: (7,) torch tensor (right arm 현재 관절각)
#     T_goal: {"pos": (3,), "quat": (4,)} (wxyz)
#     return: q_star (7,)
#     """
#     q = q_init.clone()

#     for _ in range(iters):
#         # 1) 현재 EEF 포즈/야코비안 얻기 (프로젝트 API로 치환)
#         # 예시: p_eef, q_eef = robot.get_link_pose(eef_link_name)
#         #       J = robot.get_link_geometric_jacobian(eef_link_name, joint_subset=arm_joint_names)
#         p_eef, q_eef = get_link_pose(robot, eef_link_name)        # (3,), (4,)
#         J = get_link_jacobian(robot, eef_link_name, arm_joint_names)  # (6,7) [vx vy vz wx wy wz]

#         # 2) 포즈 오차 만들기 (R3 + SO(3) → se(3) 6D 벡터)
#         dp = (T_goal["pos"] - p_eef)
#         dr = orientation_error(q_eef, T_goal["quat"])  # (3,), 소(3) 벡터
#         err6 = torch.cat([pos_w*dp, rot_w*dr], dim=0)  # (6,)

#         # 3) DLS 역행렬로 안정적 dq 계산
#         #    dq = (J^T (J J^T + λ^2 I)^-1) err
#         JJt = J @ J.T
#         lam = damping
#         dq = (J.T @ torch.linalg.solve(JJt + (lam*lam)*torch.eye(6, device=J.device), err6))

#         # 4) 스텝/한계/속도 제약
#         dq = dq.clamp(min=-0.05, max=0.05)  # per-iter 스텝 제한
#         q = clamp_to_limits(q + dq, arm_joint_names, robot)

#         # 5) 수렴 체크
#         if dp.norm() < 1e-3 and dr.norm() < 1e-2:
#             break

#     return q