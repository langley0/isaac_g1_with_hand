import os

project_root = os.path.dirname(os.path.abspath(__file__))
os.environ["PROJECT_ROOT"] = project_root

import argparse
from isaaclab.app import AppLauncher 

# create argparser
parser = argparse.ArgumentParser(description="Tutorial on creating an empty stage.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
args_cli.headless = False
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch
import isaacsim.core.utils.prims as prim_utils
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from robots.g1 import G129_CFG_WITH_INSPIRE_HAND as G1_CFG  
# (선택) 안전한 PD 설정을 보강 — 팔 관절에만 적용될 정규식 예시
from isaaclab.assets import Articulation

def design_scene():
    """Designs the scene by spawning ground plane, light, objects and meshes from usd files."""
    # Ground-plane
    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func("/World/defaultGroundPlane", cfg_ground)

    # Lights
    cfg_light = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/Light", cfg_light)

    # create a new xform prim for all objects to be spawned under
    prim_utils.create_prim("/World/Objects", "Xform")

    # spawn a rigid table with a top surface at 0.5 m above the ground
    table_height = 0.5
    table_cfg = sim_utils.CuboidCfg(
        size=(0.6, 0.6, table_height),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.2)),
    )
    table_cfg.func(
        "/World/Objects/Table",
        table_cfg,
        translation=(0.55, -0.08, table_height * 0.5),
    )
    # spawn a graspable rigid cube near the robot's right hand
    cube_cfg = sim_utils.CuboidCfg(
        size=(0.08, 0.08, 0.08),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.15),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.9)),
    )
    cube_cfg.func(
        "/World/Objects/Cube",
        cube_cfg,
        translation=(0.55, -0.08, table_height + 0.04),
    )

    # # spawn a usd file of a table into the scene
    cfg_g1 = G1_CFG.copy()
    cfg_g1.prim_path = "/World/Objects/G1"
    g1 = Articulation(cfg=cfg_g1)
    return g1

def _task_home_position(device: torch.device, dtype: torch.dtype):
    # Move the arm to a neutral "ready" pose away from the workspace so other joints
    # can settle; tolerances allow ~1 deg error so we do not wait on micro-adjustments.
    return {
        "name": "home_position",
        "target": torch.tensor(
            [0.45, -0.65, 0.2, 1.05, 0.0, -0.7, 0.1],
            dtype=dtype,
            device=device,
        ),
        "position_tolerance": 0.02,
    }

def _task_reach_cube(device: torch.device, dtype: torch.dtype):
    # Pitch the shoulder forward and pronate the wrist to line the palm up over the cube;
    # tighter tolerances keep the end-effector aligned before attempting a grasp.
    return {
        "name": "reach_cube",
        "target": torch.tensor(
            [0.95, -1.05, 0.25, 1.45, 0.0, -0.85, 0.35],
            dtype=dtype,
            device=device,
        ),
        "position_tolerance": 0.02,
        "velocity_tolerance": 0.05,
    }

def _task_secure_grasp(device: torch.device, dtype: torch.dtype):
    # Maintain the reach pose while the (omitted) hand closes; holding position and velocity
    # within reach tolerances prevents the cube from slipping during finger motion.
    return {
        "name": "secure_grasp",
        "target": torch.tensor(
            [0.95, -1.05, 0.25, 1.45, 0.0, -0.85, 0.35],
            dtype=dtype,
            device=device,
        ),
        "position_tolerance": 0.02,
        "velocity_tolerance": 0.05,
    }

def _task_lift_cube(device: torch.device, dtype: torch.dtype):
    # Retract the elbow and raise the shoulder to lift vertically with minimal yaw change,
    # reusing the strict tolerances to avoid swinging the grasped object.
    return {
        "name": "lift_cube",
        "target": torch.tensor(
            [0.65, -0.55, 0.15, 1.2, 0.0, -0.55, 0.05],
            dtype=dtype,
            device=device,
        ),
        "position_tolerance": 0.02,
        "velocity_tolerance": 0.05,
    }

def _task_hold_pose(device: torch.device, dtype: torch.dtype):
    # Hold the lifted pose indefinitely.
    # Reusing the lift target keeps the cube suspended, and the same 0.02/0.05 tolerances
    # limit drift while the robot remains on display.
    return {
        "name": "hold_pose",
        "target": torch.tensor(
            [0.65, -0.55, 0.15, 1.2, 0.0, -0.55, 0.05],
            dtype=dtype,
            device=device,
        ),
        "position_tolerance": 0.02,
        "velocity_tolerance": 0.05,
    }

def _build_right_arm_task_sequence(device: torch.device, dtype: torch.dtype):
    return [
        _task_home_position(device, dtype),
        _task_reach_cube(device, dtype),
        _task_secure_grasp(device, dtype),
        _task_lift_cube(device, dtype),
        _task_hold_pose(device, dtype),
    ]

def run_simulator(sim: sim_utils.SimulationContext, robot: Articulation):
    """Runs a scripted grasp sequence for the G1 robot."""
    sim_dt = sim.get_physics_dt()

    device = robot.data.joint_pos.device
    dtype = robot.data.joint_pos.dtype

    # Collect the joint indices we want to command.
    right_arm_joint_names = [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]

    arm_ids, _ = robot.find_joints(right_arm_joint_names)

    arm_ids = [int(i) for i in arm_ids]

    task_sequence = _build_right_arm_task_sequence(device, dtype)

    # # PD gains for the right arm to keep the motion stable.
    # arm_kp = torch.tensor([90.0, 85.0, 65.0, 110.0, 40.0, 45.0, 30.0], dtype=dtype, device=device)
    # arm_kd = torch.tensor([14.0, 14.0, 10.0, 18.0, 6.0, 6.0, 5.0], dtype=dtype, device=device)

    # base_damping = 1.5
    # torque_limit = 180.0
    phase_index = 0

    # def _resolve_scale(values, length):
    #     if values is None:
    #         return torch.ones(length, dtype=dtype, device=device)
    #     if isinstance(values, (float, int)):
    #         return torch.full((length,), float(values), dtype=dtype, device=device)
    #     return torch.tensor(values, dtype=dtype, device=device)

    print(f"[INFO] Starting phase '{task_sequence[0]['name']}'.")

    # initial_target = robot.data.joint_pos.to(dtype=dtype)
    # if initial_target.ndim == 1:
    #     smoothed_target_view = initial_target[arm_ids].clone()
    # else:
    #     smoothed_target_view = initial_target[0, arm_ids].clone()

    last_phase_index = -1
    frame_index = 0

    while simulation_app.is_running():
        current_task = task_sequence[phase_index]
        target_arm = current_task["target"]

        joint_pos = robot.data.joint_pos.to(dtype=dtype)
        # joint_vel = robot.data.joint_vel.to(dtype=dtype)

        if joint_pos.ndim == 1:
            joint_pos_view = joint_pos
            # joint_vel_view = joint_vel
        else:
            joint_pos_view = joint_pos[0]
            # joint_vel_view = joint_vel[0]

        if phase_index != last_phase_index:
            # smoothed_target_view = joint_pos_view[arm_ids].clone()
            last_phase_index = phase_index

        # smoothing_alpha = float(current_task.get("target_smoothing", 1.0))
        # smoothing_alpha = max(0.0, min(smoothing_alpha, 1.0))
        # if smoothing_alpha < 1.0:
        #     smoothed_target_view = smoothed_target_view + smoothing_alpha * (target_arm - smoothed_target_view)
        # else:
        #     smoothed_target_view = target_arm

        # phase_kp = arm_kp * _resolve_scale(current_task.get("kp_scale"), len(arm_ids))
        # phase_kd = arm_kd * _resolve_scale(current_task.get("kd_scale"), len(arm_ids))
        # phase_base_damping = base_damping * float(current_task.get("base_damping_scale", 1.0))
        # current_torque_limit = torque_limit * float(current_task.get("torque_limit_scale", 1.0))

        # efforts = torch.zeros_like(joint_vel)

        # def _set_torque(eff_tensor, ids, torque):
        #     if eff_tensor.ndim == 1:
        #         eff_tensor[ids] = torque
        #     else:
        #         eff_tensor[:, ids] = torque.unsqueeze(0)

        robot.set_joint_position_target(target_arm, joint_ids=arm_ids)
        arm_error = target_arm - joint_pos_view[arm_ids]

        # arm_vel = joint_vel_view[arm_ids]
        # arm_torque = phase_kp * arm_error - phase_kd * arm_vel - phase_base_damping * arm_vel
        # _set_torque(efforts, arm_ids, arm_torque)

        # efforts.clamp_(min=-current_torque_limit, max=current_torque_limit)

        # robot.set_joint_effort_target(efforts)
        robot.write_data_to_sim()

        if frame_index % 100 == 0:
            max_abs_error = arm_error.abs().max().item()
            # max_abs_vel = arm_vel.abs().max().item()
            print(
                f"[DEBUG] Phase '{current_task['name']}': max|error|={max_abs_error:.4f}, "
            )

        sim.step()
        robot.update(sim_dt)
        frame_index += 1

        if phase_index < len(task_sequence) - 1:
            next_task = task_sequence[phase_index + 1]
            updated_pos = robot.data.joint_pos.to(dtype=dtype)
            # updated_vel = robot.data.joint_vel.to(dtype=dtype)
            if updated_pos.ndim == 1:
                updated_pos_view = updated_pos
                # updated_vel_view = updated_vel
            else:
                updated_pos_view = updated_pos[0]
                # updated_vel_view = updated_vel[0]

            pos_error = torch.abs(target_arm - updated_pos_view[arm_ids])
            # vel_error = torch.abs(updated_vel_view[arm_ids])

            if torch.all(pos_error <= current_task["position_tolerance"]):
                print(
                    f"[INFO] Phase '{current_task['name']}' complete "
                    f"(max position error {pos_error.max().item():.4f}, "
                    # f"max velocity {vel_error.max().item():.4f})."
                )
                phase_index = min(phase_index + 1, len(task_sequence) - 1)
                print(
                    f"[INFO] Transitioning to phase '{next_task['name']}' "
                    f"(position tolerance {next_task['position_tolerance']}, "
                    # f"velocity tolerance {next_task['velocity_tolerance']})."
                )

def main():
    """Main function."""

    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
    # Design scene
    robot = design_scene()

    # Play the simulator
    sim.reset()
    # 초기 상태를 명시적으로 써주는 것이 좋습니다.
    robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
    robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.reset()

    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, robot)

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
