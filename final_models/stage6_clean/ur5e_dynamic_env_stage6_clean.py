import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco

from mpc_controller import KinematicMPC


class UR5eDynamicEnv(gym.Env):
    """
    RL + MPC dynamic obstacle avoidance environment.

    This version randomizes the target point and the single obstacle trajectory
    parameters at every episode. The RL policy outputs normalized MPC weights:
        action = [w_target, w_smooth, w_obs, w_posture] in [-1, 1]

    Observation:
        q_curr(6), p_ee(3), p_target(3), p_obs(3), v_obs(3), min_dist_to_arm(1)
        total dimension = 19
    """

    metadata = {"render_modes": []}#

    def __init__(
        self,
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=True,
        success_threshold=0.08,
        max_steps=320,
    ):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("universal_robots_ur5e/scene.xml")
        self.data = mujoco.MjData(self.model)

        self.obs_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "obstacle",
        )
        self.target_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "target",
        )#

        if self.obs_id == -1:
            raise ValueError("Obstacle body 'obstacle' was not found.")
        if self.target_id == -1:
            raise ValueError("Target body 'target' was not found.")

        self.obs_mocap_id = self.model.body_mocapid[self.obs_id]
        self.target_mocap_id = self.model.body_mocapid[self.target_id]

        if self.obs_mocap_id == -1:
            raise ValueError("Obstacle body 'obstacle' is not a mocap body.")
        if self.target_mocap_id == -1:
            raise ValueError("Target body 'target' is not a mocap body.")

        self.mpc = KinematicMPC(nq=6, N=10, dt=0.05)

        if hasattr(self.mpc, "use_hard_constraint"):
            self.mpc.use_hard_constraint = False#
        if hasattr(self.mpc, "safe_dist"):
            self.mpc.safe_dist = 0.22
        if hasattr(self.mpc, "critical_dist"):
            self.mpc.critical_dist = 0.11

        self.control_dt = 0.05
        self.q_rest_pose = np.array(
            [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
            dtype=np.float64,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(19,),
            dtype=np.float32,
        )

        self.max_steps = int(max_steps)
        self.current_step = 0

        self.success_threshold = float(success_threshold)
        self.collision_threshold = 0.13
        self.warning_dist = 0.22
        self.danger_dist = 0.16

        self.randomize_target = bool(randomize_target)
        self.randomize_obstacle = bool(randomize_obstacle)
        self.randomize_scenario = bool(randomize_scenario)

        self.target_x_range = (0.35, 0.58)
        self.target_y_range = (-0.22, 0.22)
        self.target_z_range = (0.30, 0.52)

        self.obs_amp_range = (0.10, 0.24)
        self.obs_freq_range = (0.8, 2.0)
        self.obs_phase_range = (0.0, 2.0 * np.pi)

        self.obs_base_x_range = (0.34, 0.50)
        self.obs_base_y_range = (-0.05, 0.05)
        self.obs_base_z_range = (0.30, 0.50)

        self.min_target_obs_init_dist = 0.18

        # 0: lateral crossing, 1: diagonal crossing, 2: near-target crossing.
        self.scenario_type = 0
        self.obs_amp = 0.20
        self.obs_freq = 1.5
        self.obs_phase = 0.0
        self.obs_base = np.array([0.4, 0.0, 0.4], dtype=np.float64)
        self.current_target_pos = np.array([0.5, 0.0, 0.4], dtype=np.float64)

        self.prev_dist_to_target = None
        self.last_action = np.zeros(4, dtype=np.float32)
        self.last_obs_pos = None
        self.last_u_cmd = np.zeros(6, dtype=np.float64)

    def _map_action_to_weights(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        w_target = float(np.interp(action[0], [-1, 1], [30.0, 150.0]))
        w_smooth = float(np.interp(action[1], [-1, 1], [0.01, 0.20]))
        w_obs = float(np.interp(action[2], [-1, 1], [500.0, 20000.0]))
        w_posture = float(np.interp(action[3], [-1, 1], [0.0, 0.50]))

        return [w_target, w_smooth, w_obs, w_posture]

    def _sample_target_position(self):
        if not self.randomize_target:
            return np.array([0.5, 0.0, 0.4], dtype=np.float64)

        x = self.np_random.uniform(*self.target_x_range)
        y = self.np_random.uniform(*self.target_y_range)
        z = self.np_random.uniform(*self.target_z_range)
        return np.array([x, y, z], dtype=np.float64)

    def _sample_obstacle_params(self, p_target):
        if not self.randomize_obstacle:
            self.obs_amp = 0.20
            self.obs_freq = 1.5
            self.obs_phase = 0.0
            self.obs_base = np.array([0.4, 0.0, 0.4], dtype=np.float64)
            self.scenario_type = 0
            return

        self.obs_amp = float(self.np_random.uniform(*self.obs_amp_range))
        self.obs_freq = float(self.np_random.uniform(*self.obs_freq_range))
        self.obs_phase = float(self.np_random.uniform(*self.obs_phase_range))

        if self.randomize_scenario:
            self.scenario_type = int(self.np_random.integers(0, 3))
        else:
            self.scenario_type = 0

        base_x = self.np_random.uniform(*self.obs_base_x_range)
        base_y = self.np_random.uniform(*self.obs_base_y_range)
        base_z = self.np_random.uniform(*self.obs_base_z_range)
        self.obs_base = np.array([base_x, base_y, base_z], dtype=np.float64)

        if self.scenario_type == 2:
            self.obs_base = np.array(
                [
                    np.clip(
                        p_target[0] - 0.06,
                        self.obs_base_x_range[0],
                        self.obs_base_x_range[1],
                    ),
                    p_target[1],
                    np.clip(
                        p_target[2],
                        self.obs_base_z_range[0],
                        self.obs_base_z_range[1],
                    ),
                ],
                dtype=np.float64,
            )

    def _compute_obstacle_position(self, t):
        tau = self.obs_freq * t + self.obs_phase

        if self.scenario_type == 0:
            x = self.obs_base[0]
            y = self.obs_base[1] + self.obs_amp * np.sin(tau)
            z = self.obs_base[2]

        elif self.scenario_type == 1:
            x = self.obs_base[0] + 0.08 * np.sin(tau)
            y = self.obs_base[1] + self.obs_amp * np.sin(tau)
            z = self.obs_base[2] + 0.05 * np.cos(tau)

        elif self.scenario_type == 2:
            p_target = self.current_target_pos
            x = p_target[0] - 0.06 + 0.04 * np.cos(tau)
            y = p_target[1] + self.obs_amp * np.sin(tau)
            z = p_target[2] + 0.04 * np.cos(tau)

        else:
            x = self.obs_base[0]
            y = self.obs_base[1] + self.obs_amp * np.sin(tau)
            z = self.obs_base[2]

        x = float(np.clip(x, 0.25, 0.65))
        y = float(np.clip(y, -0.35, 0.35))
        z = float(np.clip(z, 0.20, 0.65))
        return np.array([x, y, z], dtype=np.float64)

    def _update_dynamic_obstacle(self):
        t = self.data.time
        p_obs = self._compute_obstacle_position(t)
        self.data.mocap_pos[self.obs_mocap_id][:] = p_obs

    def _estimate_obstacle_velocity(self, p_obs):
        if self.last_obs_pos is None:
            v_obs = np.zeros(3, dtype=np.float64)
        else:
            v_obs = (p_obs - self.last_obs_pos) / self.control_dt

        self.last_obs_pos = p_obs.copy()
        return np.clip(v_obs, -1.5, 1.5)

    def step(self, action):
        self.current_step += 1

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        weights = self._map_action_to_weights(action)

        self._update_dynamic_obstacle()
        mujoco.mj_forward(self.model, self.data)

        q_curr = self.data.qpos[:6].copy()
        p_target = self.data.xpos[self.target_id].copy()
        p_obs = self.data.xpos[self.obs_id].copy()

        p_ee_before = self.mpc.get_current_ee_position(q_curr)
        dist_before = np.linalg.norm(p_ee_before - p_target)
        v_obs = self._estimate_obstacle_velocity(p_obs)
        q_rest = self.mpc.get_safe_rest_pose(q_curr, p_target)

        u_cmd = self.mpc.solve(
            q_curr=q_curr,
            p_target=p_target,
            p_obs=p_obs,
            q_rest=q_rest,
            weights=weights,
            v_obs=v_obs,
        )

        u_cmd = np.asarray(u_cmd, dtype=np.float64).flatten()
        u_cmd = np.clip(u_cmd, -self.mpc.v_max, self.mpc.v_max)
        self.last_u_cmd = u_cmd.copy()

        q_cmd = q_curr + u_cmd * self.control_dt
        if hasattr(self.mpc, "q_min") and hasattr(self.mpc, "q_max"):
            q_cmd = np.minimum(
                np.maximum(q_cmd, self.mpc.q_min + 1e-3),
                self.mpc.q_max - 1e-3,
            )

        self.data.ctrl[:6] = q_cmd

        sim_steps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        for _ in range(sim_steps):
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        q_next = self.data.qpos[:6].copy()
        p_target_next = self.data.xpos[self.target_id].copy()
        p_obs_next = self.data.xpos[self.obs_id].copy()

        p_ee = self.mpc.get_current_ee_position(q_next)
        dist_to_target = np.linalg.norm(p_ee - p_target_next)
        min_dist_to_arm = self._get_min_distance_to_arm(q_next, p_obs_next)

        obs = self._get_obs(
            q_curr=q_next,
            p_ee=p_ee,
            p_target=p_target_next,
            p_obs=p_obs_next,
            v_obs=v_obs,
            min_dist=min_dist_to_arm,
        )

        reward = 0.0
        terminated = False
        truncated = False
        info = {}

        reward -= dist_to_target * 3.0

        if self.prev_dist_to_target is not None:
            progress = self.prev_dist_to_target - dist_to_target
            reward += progress * 120.0
            if progress < -0.005:
                reward += progress * 50.0

        self.prev_dist_to_target = dist_to_target

        if min_dist_to_arm < self.warning_dist:
            reward -= (self.warning_dist - min_dist_to_arm) * 30.0
        if min_dist_to_arm < self.danger_dist:
            reward -= (self.danger_dist - min_dist_to_arm) * 100.0

        action_diff = np.linalg.norm(action - self.last_action)
        reward -= action_diff * 0.3
        self.last_action = action.copy()

        if np.linalg.norm(u_cmd) < 0.02 and dist_to_target > self.success_threshold:
            reward -= 1.0

        if min_dist_to_arm > self.warning_dist and dist_to_target < dist_before:
            reward += 0.2

        if dist_to_target < 0.20:
            reward += (0.20 - dist_to_target) * 2.0
        if dist_to_target < 0.12:
            reward += (0.12 - dist_to_target) * 8.0

        if dist_to_target < self.success_threshold:
            reward += 300.0
            terminated = True
            info["is_success"] = True
            info["terminal_reason"] = "success"

        elif min_dist_to_arm < self.collision_threshold:
            reward -= 300.0
            terminated = True
            info["is_success"] = False
            info["terminal_reason"] = "collision"

        elif self.current_step >= self.max_steps:
            truncated = True
            info["is_success"] = False
            info["terminal_reason"] = "timeout"

        info["dist_to_target"] = float(dist_to_target)
        info["min_dist_to_arm"] = float(min_dist_to_arm)
        info["weights"] = {
            "w_target": weights[0],
            "w_smooth": weights[1],
            "w_obs": weights[2],
            "w_posture": weights[3],
        }
        info["u_norm"] = float(np.linalg.norm(u_cmd))
        info["target_pos"] = p_target_next.copy()
        info["obs_pos"] = p_obs_next.copy()
        info["obs_velocity"] = v_obs.copy()
        info["scenario_type"] = int(self.scenario_type)
        info["obs_amp"] = float(self.obs_amp)
        info["obs_freq"] = float(self.obs_freq)

        return obs, float(reward), terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        noise = self.np_random.uniform(-0.08, 0.08, size=6)
        q_init = self.q_rest_pose + noise

        if hasattr(self.mpc, "q_min") and hasattr(self.mpc, "q_max"):
            q_init = np.minimum(
                np.maximum(q_init, self.mpc.q_min + 1e-3),
                self.mpc.q_max - 1e-3,
            )

        self.data.qpos[:6] = q_init
        self.data.ctrl[:6] = q_init

        max_resample = 50
        for _ in range(max_resample):
            p_target = self._sample_target_position()
            self.current_target_pos = p_target.copy()

            self._sample_obstacle_params(p_target)
            p_obs_init = self._compute_obstacle_position(t=0.0)

            if np.linalg.norm(p_target - p_obs_init) >= self.min_target_obs_init_dist:
                break
        else:
            p_target = np.array([0.50, 0.00, 0.40], dtype=np.float64)
            self.current_target_pos = p_target.copy()
            self.obs_amp = 0.18
            self.obs_freq = 1.2
            self.obs_phase = 0.0
            self.scenario_type = 0
            self.obs_base = np.array([0.40, 0.0, 0.40], dtype=np.float64)
            p_obs_init = self._compute_obstacle_position(t=0.0)

        self.data.mocap_pos[self.target_mocap_id][:] = p_target
        self.data.mocap_pos[self.obs_mocap_id][:] = p_obs_init

        mujoco.mj_forward(self.model, self.data)

        self.current_step = 0
        self.prev_dist_to_target = None
        self.last_action = np.zeros(4, dtype=np.float32)
        self.last_u_cmd = np.zeros(6, dtype=np.float64)
        self.last_obs_pos = self.data.xpos[self.obs_id].copy()

        self.mpc._reset_hotstart(self.data.qpos[:6])

        q_curr = self.data.qpos[:6].copy()
        p_ee = self.mpc.get_current_ee_position(q_curr)
        p_target_now = self.data.xpos[self.target_id].copy()
        p_obs_now = self.data.xpos[self.obs_id].copy()
        v_obs = np.zeros(3, dtype=np.float64)
        min_dist = self._get_min_distance_to_arm(q_curr, p_obs_now)

        obs = self._get_obs(
            q_curr=q_curr,
            p_ee=p_ee,
            p_target=p_target_now,
            p_obs=p_obs_now,
            v_obs=v_obs,
            min_dist=min_dist,
        )

        info = {
            "target_pos": p_target_now.copy(),
            "obs_pos": p_obs_now.copy(),
            "scenario_type": int(self.scenario_type),
            "obs_amp": float(self.obs_amp),
            "obs_freq": float(self.obs_freq),
            "success_threshold": float(self.success_threshold),
        }
        return obs, info

    def _get_obs(self, q_curr, p_ee, p_target, p_obs, v_obs, min_dist):
        return np.concatenate(
            [
                np.asarray(q_curr, dtype=np.float64).flatten(),
                np.asarray(p_ee, dtype=np.float64).flatten(),
                np.asarray(p_target, dtype=np.float64).flatten(),
                np.asarray(p_obs, dtype=np.float64).flatten(),
                np.asarray(v_obs, dtype=np.float64).flatten(),
                np.array([min_dist], dtype=np.float64),
            ]
        ).astype(np.float32)

    def _get_min_distance_to_arm(self, q, p_obs):
        if hasattr(self.mpc, "get_min_distance_to_obstacle"):
            return float(self.mpc.get_min_distance_to_obstacle(q, p_obs))

        p_sh, p_el, p_wr, p_ee = self.mpc._fk_numerical(q)

        def segment_dist(a, b, p):
            ab = b - a
            ap = p - a
            t = np.clip(np.dot(ap, ab) / (np.dot(ab, ab) + 1e-8), 0.0, 1.0)
            closest = a + t * ab
            return np.linalg.norm(p - closest)

        d1 = segment_dist(p_sh, p_el, p_obs)
        d2 = segment_dist(p_el, p_wr, p_obs)
        d3 = segment_dist(p_wr, p_ee, p_obs)
        return float(min(d1, d2, d3))