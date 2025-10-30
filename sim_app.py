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
from isaacsim.core.utils.prims import XFormPrim
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from robots.g1 import G129_CFG_WITH_INSPIRE_HAND as G1_CFG  
# (선택) 안전한 PD 설정을 보강 — 팔 관절에만 적용될 정규식 예시
from isaaclab.assets import Articulation
from tasks import (
    HoldPoseTask,
    HomePositionTask,
    LiftCubeTask,
    ReachCubeTask,
    SecureGraspTask,
)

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
    cube_prim_path = "/World/Objects/Cube"
    cube_translation = (0.55, -0.08, table_height + 0.04)
    cube = cube_cfg.func(cube_prim_path, cube_cfg, translation=cube_translation)

    # # spawn a usd file of a table into the scene
    cfg_g1 = G1_CFG.copy()
    cfg_g1.prim_path = "/World/Objects/G1"
    g1 = Articulation(cfg=cfg_g1)
   
    return g1, cube

def _build_right_arm_task_sequence(
    robot: Articulation,
    target: XFormPrim,
    device: torch.device,
    dtype: torch.dtype,
):
    # Task instances each compute their own joint targets while keeping the robot/target context.
    return [
        HomePositionTask(robot, target, device, dtype),
        ReachCubeTask(robot, target, device, dtype),
        SecureGraspTask(robot, target, device, dtype),
        LiftCubeTask(robot, target, device, dtype),
        HoldPoseTask(robot, target, device, dtype),
    ]

def run_simulator(
    sim: sim_utils.SimulationContext,
    robot: Articulation,
    target: XFormPrim,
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

    arm_ids, _ = robot.find_joints(right_arm_joint_names)

    arm_ids = [int(i) for i in arm_ids]

    task_sequence = _build_right_arm_task_sequence(robot, target, device, dtype)

    phase_index = 0

    print(f"[INFO] Starting phase '{task_sequence[0]['name']}'.")
    frame_index = 0

    while simulation_app.is_running():
        current_task = task_sequence[phase_index]
        target_arm = current_task["target"]

        robot.set_joint_position_target(target_arm, joint_ids=arm_ids)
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

            pos_error = torch.abs(target_arm - updated_pos_view[arm_ids])


            if torch.all(pos_error <= current_task["position_tolerance"]):
                print(
                    f"[INFO] Phase '{current_task['name']}' complete "
                    f"(max position error {pos_error.max().item():.4f}, "
                )
                phase_index = min(phase_index + 1, len(task_sequence) - 1)
                print(
                    f"[INFO] Transitioning to phase '{next_task['name']}' "
                    f"(position tolerance {next_task['position_tolerance']}, "
                )
            elif frame_index % 100 == 0:
                print(
                    f"[DEBUG] Phase '{current_task['name']}': max|error|={pos_error:.4f}, "
                )

def main():
    """Main function."""

    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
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
