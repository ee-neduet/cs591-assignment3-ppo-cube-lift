import os
os.environ["MUJOCO_GL"] = "egl"  # use EGL instead of GLFW/OpenGL
import numpy as np

import robosuite
from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.wrappers import GymWrapper


# ---------------------------------------------------------------------- #
# Custom Lift environment
# ---------------------------------------------------------------------- #
class LiftTuned(Lift):
    """
    Tuned Lift environment for cube pickup.

    Changes:
        - Optional fixed cube placement.
        - Success requires both height and grasp.
        - Episode terminates on sustained success (200 consecutive steps).
        - Better staged dense reward.
        - Penalizes pushing the cube sideways.
    """

    def __init__(
        self,
        robots,
        success_height_margin=0.10,
        require_grasp=True,
        fixed_cube=True,
        seed=0,
        **kwargs,
    ):
        self.success_height_margin = success_height_margin
        self.require_grasp = require_grasp
        self.fixed_cube = fixed_cube

        if fixed_cube and "placement_initializer" not in kwargs:
            placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=None,
                x_range=[0.0, 0.0],
                y_range=[0.0, 0.0],
                rotation=0.0,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=(0.0, 0.0, 0.8),
                z_offset=0.01,
                rng=np.random.default_rng(seed),
            )
            kwargs["placement_initializer"] = placement_initializer

        super().__init__(
            robots=robots,
            seed=seed,
            **kwargs,
        )

        self.initial_cube_pos = None
        self._was_ever_grasping = False
        self._post_success_steps = 0

    def _reset_internal(self):
        super()._reset_internal()
        self.initial_cube_pos = np.array(self.sim.data.body_xpos[self.cube_body_id])
        self._was_ever_grasping = False
        self._post_success_steps = 0

    def _check_success(self):
        """
        Success requires:
            - cube is high enough above table
            - gripper was grasping at some point during the episode
        """
        cube_z = self.sim.data.body_xpos[self.cube_body_id][2]
        table_z = self.model.mujoco_arena.table_offset[2]

        height_ok = cube_z > table_z + self.success_height_margin

        if self.require_grasp:
            grasp_ok = self._was_ever_grasping
        else:
            grasp_ok = True

        return height_ok and grasp_ok

    def _post_action(self, action):
        """
        Track grasp state, require sustained success.
        """
        reward, done, info = super()._post_action(action)

        # update the "was ever grasping" flag
        if self.require_grasp:
            gripper = self.robots[0].gripper["right"]
            cube_geoms = self.cube.contact_geoms
            left_contact = any(
                self.check_contact([g], cube_geoms) for g in gripper.important_geoms["left_finger"]
            )
            right_contact = any(
                self.check_contact([g], cube_geoms) for g in gripper.important_geoms["right_finger"]
            )
            if left_contact and right_contact:
                self._was_ever_grasping = True

        success = self._check_success()
        info["success"] = success

        # require 200 consecutive successful steps before terminating
        if success:
            self._post_success_steps += 1
            if self._post_success_steps >= 200:
                done = True
        else:
            self._post_success_steps = 0

        return reward, done, info

    def reward(self, action=None):
        """
        Staged reward:
            1. approach horizontally
            2. get above the cube
            3. descend to grasp height
            4. grasp
            5. lift while grasping
            6. penalize pushing cube sideways
            7. penalize dropping cube below table
            8. success bonus
        """
        cube_pos = np.array(self.sim.data.body_xpos[self.cube_body_id])

        grip_pos = np.array(
            self.sim.data.get_site_xpos(
                self.robots[0].gripper["right"].important_sites["grip_site"]
            )
        )

        diff = cube_pos - grip_pos
        hd = float(np.hypot(diff[0], diff[1]))

        # positive when gripper is above cube
        vertical_gap = grip_pos[2] - cube_pos[2]

        reward = 0.0

        # 1) horizontal approach reward
        reach = np.exp(-8.0 * hd)
        reward += 0.3 * reach

        # 2) reward for being above the cube before descending
        #    target: grip_site about 3 cm above cube center
        pre_grasp = np.exp(-((vertical_gap - 0.03) / 0.02) ** 2) * np.exp(-6.0 * hd)
        reward += 0.2 * pre_grasp

        # 3) reward for descending to grasp height
        #    target: grip_site slightly below cube center
        grasp_height = np.exp(-((vertical_gap + 0.005) / 0.015) ** 2) * np.exp(-6.0 * hd)
        reward += 0.2 * grasp_height

        # 4) actual grasp contact reward
        grasping = self._check_grasp(
            gripper=self.robots[0].gripper,
            object_geoms=self.cube,
        )
        if grasping:
            reward += 0.3

            # 5) reward for lifting the cube while grasping
            if self.initial_cube_pos is not None:
                lift_progress = max(0.0, cube_pos[2] - self.initial_cube_pos[2])
                reward += 2.0 * lift_progress

        # 6) penalize pushing the cube sideways
        if self.initial_cube_pos is not None:
            cube_shift = float(np.linalg.norm(cube_pos[:2] - self.initial_cube_pos[:2]))
            if cube_shift > 0.02:
                reward -= 0.5 * (cube_shift - 0.02)

        # 7) penalize dropping the cube below the table top
        table_z = self.model.mujoco_arena.table_offset[2]
        if cube_pos[2] < table_z - 0.02:
            reward -= 1.0

        # 8) success bonus
        if self._check_success():
            reward += 10.0

        return reward


# ---------------------------------------------------------------------- #
# Controller config: lock orientation during training
# ---------------------------------------------------------------------- #
UR5E_CONTROLLER_LOCKED_ORI = {
    "body_parts": {
        "right": {
            "type": "OSC_POSE",
            "input_max": 1.0,
            "input_min": -1.0,
            "output_max": [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
            "output_min": [-0.05, -0.05, -0.05, -0.0, -0.0, -0.0],
            "kp": 150.0,
            "damping_ratio": 1.0,
            "impedance_mode": "fixed",
            "kp_limits": [0, 300],
            "damping_ratio_limits": [0, 10],
            "position_limits": None,
            "orientation_limits": None,
            "uncouple_pos_ori": True,
            "input_type": "delta",
            "input_ref_frame": "base",
            "interpolation": None,
            "ramp_ratio": 0.2,
            "gripper": {
                "type": "GRIP",
            },
        }
    }
}


# ---------------------------------------------------------------------- #
# Environment factory
# ---------------------------------------------------------------------- #
def make_env(render=False, seed=0):
    """
    Create a single LiftTuned environment wrapped in GymWrapper.
    Used for both training (headless) and evaluation/rendering.
    """
    env = LiftTuned(
        robots="UR5e",
        controller_configs=UR5E_CONTROLLER_LOCKED_ORI,
        has_renderer=render,
        render_camera="frontview",
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=False,  # we provide our own reward in LiftTuned
        control_freq=20,
        horizon=500,           # 25 seconds at 20 Hz
        hard_reset=False,
        success_height_margin=0.05,
        require_grasp=True,
        fixed_cube=True,
        seed=seed,
    )

    genv = GymWrapper(env)
    genv.metadata = {}
    return genv
