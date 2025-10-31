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
from pxr import Usd
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg, Camera
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from robots.g1 import G129_CFG_WITH_INSPIRE_HAND as G1_CFG  
# (선택) 안전한 PD 설정을 보강 — 팔 관절에만 적용될 정규식 예시
from isaaclab.assets import Articulation
from tasks import (
    HoldPoseTask,
    ResetPoseTask,
    LiftCubeTask,
    ReachCubeTask,
    SecureGraspTask,
)

def design_scene():

    # 1. room wall configuration - simplified configuration to avoid rigid body property conflicts
    cfg_wall = sim_utils.UsdFileCfg(usd_path=f"{project_root}/assets/objects/small_warehouse/small_warehouse_digital_twin.usd")
    cfg_wall.func(
        "/World/envs/Room",
        cfg_wall,
        translation=(0.0, 0.0, 0.0),
        rotation = (1.0, 0.0, 0.0, 0.0),
    )

    # 2. table configuration
    cfg_packing_table = sim_utils.UsdFileCfg(usd_path=f"{project_root}/assets/objects/PackingTable/PackingTable.usd")
    cfg_packing_table.func(
        "/World/envs/PackingTable",
        cfg_packing_table,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        translation=(-4.3,-4.2,-0.2),
        rotation = (1.0, 0.0, 0.0, 0.0),
    )

    # 3. Lights
    cfg_light = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/Light", cfg_light)

    # 4. Object
    cfg_cuboid =sim_utils.CuboidCfg(
        size=(0.06, 0.06, 0.06),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.01,
            rest_offset=0.0
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.0, 0.0), metallic=0
        ),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="min",
            static_friction=10,
            dynamic_friction=1.5,
            restitution=0.01,
        ),
    )

    cuboid = cfg_cuboid.func(
        "/World/envs/Object", 
        cfg_cuboid,
        translation=(-4.25, -4.03, 0.84),
        rotation = (1.0, 0.0, 0.0, 0.0),
    )

    # 5. Robot
    cfg_g1 = G1_CFG.copy()
    cfg_g1.init_state.pos=(-4.2, -3.7, 0.76)
    cfg_g1.init_state.rot = (0.7071, 0, 0, -0.7071)
    cfg_g1.prim_path = "/World/Objects/G1"
    g1 = Articulation(cfg=cfg_g1)
   
    return g1, cuboid

def _build_right_arm_task_sequence(
    robot: Articulation,
    target: any,
    device: torch.device,
    dtype: torch.dtype,
    arm_joint_names: list[str],
    hand_joint_names: list[str],
):
    # Task instances each compute their own joint targets while keeping the robot/target context.
    return [
        ResetPoseTask(robot, target, device, dtype, arm_joint_names + hand_joint_names),
        ReachCubeTask(robot, target, device, dtype, hand_joint_names),
        # SecureGraspTask(robot, target, device, dtype),
        # LiftCubeTask(robot, target, device, dtype),
        # HoldPoseTask(robot, target, device, dtype),
    ]

def run_simulator(
    sim: sim_utils.SimulationContext,
    robot: Articulation,
    target: any,
):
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

    right_hand_joint_names = [
        "R_index_proximal_joint",
        "R_index_intermediate_joint",
        "R_middle_proximal_joint",
        "R_middle_intermediate_joint",
        "R_pinky_proximal_joint",
        "R_pinky_intermediate_joint",
        "R_ring_proximal_joint",
        "R_ring_intermediate_joint",
        "R_thumb_proximal_yaw_joint",
        "R_thumb_proximal_pitch_joint",
        "R_thumb_intermediate_joint",
        "R_thumb_distal_joint",
    ]

    default_joint_names = tuple(right_arm_joint_names)
    joint_id_cache: dict[tuple[str, ...], list[int]] = {}

    def _resolve_joint_ids(names: list[str] | tuple[str, ...]) -> list[int]:
        key = tuple(names)
        if key not in joint_id_cache:
            joint_indices, _ = robot.find_joints(list(key))
            joint_id_cache[key] = [int(index) for index in joint_indices]
        return joint_id_cache[key]

    task_sequence = _build_right_arm_task_sequence(
        robot,
        target,
        device,
        dtype,
        right_arm_joint_names,
        right_hand_joint_names,
    )

    phase_index = 0

    print(f"[INFO] Starting phase '{task_sequence[0]['name']}'.")
    frame_index = 0

    while simulation_app.is_running():
        current_task = task_sequence[phase_index]
        target_joint_values = current_task.target()
        if target_joint_values is None:
            raise ValueError(f"Task '{current_task['name']}' did not provide a joint target.")
        current_joint_names = current_task.get("joint_names", default_joint_names)
        current_joint_ids = _resolve_joint_ids(current_joint_names)

        robot.set_joint_position_target(target_joint_values, joint_ids=current_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        frame_index += 1

        if phase_index < len(task_sequence) - 1:
            next_task = task_sequence[phase_index + 1]
            updated_pos = robot.data.joint_pos.to(dtype=dtype)
            
            if updated_pos.ndim == 1:
                updated_pos_view = updated_pos
            else:
                updated_pos_view = updated_pos[0]

            pos_error = torch.abs(target_joint_values - updated_pos_view[current_joint_ids])
            max_pos_error = pos_error.max().item()


            if torch.all(pos_error <= current_task["position_tolerance"]):
                print(
                    f"[INFO] Phase '{current_task['name']}' complete "
                    f"(max position error {max_pos_error:.4f}, "
                )
                phase_index = min(phase_index + 1, len(task_sequence) - 1)
                print(
                    f"[INFO] Transitioning to phase '{next_task['name']}' "
                    f"(position tolerance {next_task['position_tolerance']}, "
                )
            elif frame_index % 100 == 0:
                print(
                    f"[DEBUG] Phase '{current_task['name']}': max|error|={max_pos_error:.4f}, "
                )

def main():
    """Main function."""

    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([-5.1, -4.6, 1.2], [-4.1, -3.8, 0.9])
    # Design scene
    robot, target = design_scene()

    # Play the simulator
    sim.reset()

    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, robot, target)

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
