import os
import time
import csv
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ur5e_dynamic_env import UR5eDynamicEnv


# ============================================================
# 1. Path configuration
# ============================================================
MODEL_DIR = "./models_rl_mpc_stage7_scenario_random"

STAGE7_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7_scenario_random_final.zip",
)

STAGE7_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7_scenario_random_interrupted.zip",
)

STAGE7_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model",
    "best_model.zip",
)

VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)

RESULT_DIR = "./test_results"
os.makedirs(RESULT_DIR, exist_ok=True)

SUMMARY_CSV = os.path.join(
    RESULT_DIR,
    "stage7_scenario_random_summary.csv",
)


# ============================================================
# 2. Test settings
# ============================================================
SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360
NUM_EPISODES = 100
DETERMINISTIC = True


FULL_TARGET_X_RANGE = (0.35, 0.58)
FULL_TARGET_Y_RANGE = (-0.22, 0.22)
FULL_TARGET_Z_RANGE = (0.30, 0.52)

HIGH_RISK_TARGET_X_RANGE = (0.38, 0.56)
HIGH_RISK_TARGET_Y_RANGE = (0.08, 0.22)
HIGH_RISK_TARGET_Z_RANGE = (0.30, 0.52)


# ============================================================
# 3. Test cases
# ============================================================
# fixed_scenario:
#   None 表示 randomize_scenario=True，由环境随机选择 0/1/2
#   0 表示横向穿越
#   1 表示斜向穿越
#   2 表示目标附近穿越
TEST_CASES = [
    {
        "name": "stage7_full_random_scenario",
        "description": "Full target range + random scenario_type",
        "target_x_range": FULL_TARGET_X_RANGE,
        "target_y_range": FULL_TARGET_Y_RANGE,
        "target_z_range": FULL_TARGET_Z_RANGE,
        "fixed_scenario": None,
    },
    {
        "name": "stage7_high_risk_random_scenario",
        "description": "High-risk positive-y range + random scenario_type",
        "target_x_range": HIGH_RISK_TARGET_X_RANGE,
        "target_y_range": HIGH_RISK_TARGET_Y_RANGE,
        "target_z_range": HIGH_RISK_TARGET_Z_RANGE,
        "fixed_scenario": None,
    },
    {
        "name": "stage7_full_scenario0_lateral",
        "description": "Full target range + scenario_type 0 lateral crossing",
        "target_x_range": FULL_TARGET_X_RANGE,
        "target_y_range": FULL_TARGET_Y_RANGE,
        "target_z_range": FULL_TARGET_Z_RANGE,
        "fixed_scenario": 0,
    },
    {
        "name": "stage7_full_scenario1_diagonal",
        "description": "Full target range + scenario_type 1 diagonal crossing",
        "target_x_range": FULL_TARGET_X_RANGE,
        "target_y_range": FULL_TARGET_Y_RANGE,
        "target_z_range": FULL_TARGET_Z_RANGE,
        "fixed_scenario": 1,
    },
    {
        "name": "stage7_full_scenario2_near_target",
        "description": "Full target range + scenario_type 2 near-target crossing",
        "target_x_range": FULL_TARGET_X_RANGE,
        "target_y_range": FULL_TARGET_Y_RANGE,
        "target_z_range": FULL_TARGET_Z_RANGE,
        "fixed_scenario": 2,
    },
]


# ============================================================
# 4. Model selection
# ============================================================
def choose_model_path():
    """
    优先测试 Stage7 final。
    如果 final 不存在，则依次使用 interrupted / best。
    """
    candidates = [
        ("stage7 final", STAGE7_FINAL_MODEL_PATH),
        ("stage7 interrupted", STAGE7_INTERRUPTED_MODEL_PATH),
        ("stage7 best", STAGE7_BEST_MODEL_PATH),
    ]

    for name, path in candidates:
        if os.path.exists(path):
            print(f"✅ Using {name}: {path}")
            return path

    raise FileNotFoundError(
        "No Stage7 model was found. Please check:\n"
        "./models_rl_mpc_stage7_scenario_random/"
    )


# ============================================================
# 5. Test environment wrapper
# ============================================================
class Stage7TestEnv(UR5eDynamicEnv):
    """
    Stage7 test environment.

    支持：
        1. scenario_type 随机
        2. scenario_type 固定为 0 / 1 / 2

    注意：
        ur5e_dynamic_env.py 应保持 Stage6 clean / Stage7 设置：
        w_obs upper = 20000
        distance penalty = 3.0
        progress reward = 120.0
    """

    def __init__(
        self,
        target_x_range,
        target_y_range,
        target_z_range,
        fixed_scenario=None,
    ):
        randomize_scenario = fixed_scenario is None

        super().__init__(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=randomize_scenario,
            success_threshold=SUCCESS_THRESHOLD,
            max_steps=MAX_STEPS,
        )

        self.target_x_range = target_x_range
        self.target_y_range = target_y_range
        self.target_z_range = target_z_range

        self.fixed_scenario = fixed_scenario
        self.test_case_name = "unknown"

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        # 如果指定固定 scenario，则在 reset 之后强制覆盖 scenario_type，
        # 并重新计算障碍物初始位置。
        if self.fixed_scenario is not None:
            self.scenario_type = int(self.fixed_scenario)

            p_target = self.current_target_pos.copy()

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

            p_obs_init = self._compute_obstacle_position(t=0.0)
            self.data.mocap_pos[self.obs_mocap_id][:] = p_obs_init

            import mujoco
            mujoco.mj_forward(self.model, self.data)

            self.last_obs_pos = self.data.xpos[self.obs_id].copy()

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

            info["target_pos"] = p_target_now.copy()
            info["obs_pos"] = p_obs_now.copy()
            info["scenario_type"] = int(self.scenario_type)
            info["obs_amp"] = float(self.obs_amp)
            info["obs_freq"] = float(self.obs_freq)

        info["fixed_scenario"] = (
            -1 if self.fixed_scenario is None else int(self.fixed_scenario)
        )
        info["test_case_name"] = self.test_case_name

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        info["fixed_scenario"] = (
            -1 if self.fixed_scenario is None else int(self.fixed_scenario)
        )
        info["test_case_name"] = self.test_case_name

        return obs, reward, terminated, truncated, info


def make_test_env(test_case):
    env = Stage7TestEnv(
        target_x_range=test_case["target_x_range"],
        target_y_range=test_case["target_y_range"],
        target_z_range=test_case["target_z_range"],
        fixed_scenario=test_case["fixed_scenario"],
    )
    env.test_case_name = test_case["name"]
    return env


def _vector_from_info(info, key, default=np.nan):
    value = info.get(key, None)

    if value is None:
        return np.array([default, default, default], dtype=float)

    arr = np.asarray(value, dtype=float).flatten()

    if arr.shape[0] < 3:
        padded = np.array([default, default, default], dtype=float)
        padded[: arr.shape[0]] = arr
        return padded

    return arr[:3]


# ============================================================
# 6. Single test-case batch test
# ============================================================
def run_test_case(
    model_path,
    test_case,
    num_episodes=100,
    deterministic=True,
):
    test_name = test_case["name"]

    if not os.path.exists(VECNORM_PATH):
        raise FileNotFoundError(
            f"VecNormalize file not found:\n{VECNORM_PATH}\n"
            "Please finish Stage7 training first."
        )

    raw_env = make_test_env(test_case)
    vec_env = DummyVecEnv([lambda: raw_env])

    vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    print(f"✅ Loaded VecNormalize: {VECNORM_PATH}")

    model = PPO.load(
        model_path,
        env=vec_env,
        device="cpu",
    )

    result_csv = os.path.join(
        RESULT_DIR,
        f"{test_name}_batch_test.csv",
    )

    success_count = 0
    collision_count = 0
    timeout_count = 0
    unknown_count = 0

    scenario0_count = 0
    scenario1_count = 0
    scenario2_count = 0

    scenario_success = {0: 0, 1: 0, 2: 0}
    scenario_collision = {0: 0, 1: 0, 2: 0}
    scenario_timeout = {0: 0, 1: 0, 2: 0}
    scenario_total = {0: 0, 1: 0, 2: 0}

    episode_records = []

    print("\n" + "=" * 100)
    print(f"🚀 Starting Stage7 test: {test_name}")
    print(f"   description       = {test_case['description']}")
    print(f"   model             = {model_path}")
    print(f"   vecnormalize      = {VECNORM_PATH}")
    print(f"   episodes          = {num_episodes}")
    print(f"   deterministic     = {deterministic}")
    print(f"   success_threshold = {SUCCESS_THRESHOLD}")
    print(f"   max_steps         = {MAX_STEPS}")
    print(f"   target_x_range    = {test_case['target_x_range']}")
    print(f"   target_y_range    = {test_case['target_y_range']}")
    print(f"   target_z_range    = {test_case['target_z_range']}")
    print(f"   fixed_scenario    = {test_case['fixed_scenario']}")
    print("=" * 100 + "\n")

    start_time = time.time()

    for ep in range(num_episodes):
        obs = vec_env.reset()

        done = False
        ep_reward = 0.0
        step_count = 0

        terminal_reason = "unknown"
        is_success = False

        final_dist = np.nan
        final_min_dist = np.nan
        final_u_norm = np.nan

        target_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
        obs_pos = np.array([np.nan, np.nan, np.nan], dtype=float)

        scenario_type = -1
        fixed_scenario = -1
        obs_amp = np.nan
        obs_freq = np.nan

        while not done:
            action, _ = model.predict(
                obs,
                deterministic=deterministic,
            )

            obs, reward, dones, infos = vec_env.step(action)

            done = bool(dones[0])
            info = infos[0]

            ep_reward += float(reward[0])
            step_count += 1

            terminal_reason = info.get("terminal_reason", terminal_reason)
            is_success = bool(info.get("is_success", is_success))

            final_dist = float(info.get("dist_to_target", final_dist))
            final_min_dist = float(info.get("min_dist_to_arm", final_min_dist))
            final_u_norm = float(info.get("u_norm", final_u_norm))

            target_pos = _vector_from_info(info, "target_pos")
            obs_pos = _vector_from_info(info, "obs_pos")

            scenario_type = int(info.get("scenario_type", scenario_type))
            fixed_scenario = int(info.get("fixed_scenario", fixed_scenario))

            obs_amp = float(info.get("obs_amp", obs_amp))
            obs_freq = float(info.get("obs_freq", obs_freq))

        if scenario_type in scenario_total:
            scenario_total[scenario_type] += 1

        if scenario_type == 0:
            scenario0_count += 1
        elif scenario_type == 1:
            scenario1_count += 1
        elif scenario_type == 2:
            scenario2_count += 1

        if terminal_reason == "success":
            success_count += 1
            if scenario_type in scenario_success:
                scenario_success[scenario_type] += 1

        elif terminal_reason == "collision":
            collision_count += 1
            if scenario_type in scenario_collision:
                scenario_collision[scenario_type] += 1

        elif terminal_reason == "timeout":
            timeout_count += 1
            if scenario_type in scenario_timeout:
                scenario_timeout[scenario_type] += 1

        else:
            unknown_count += 1

        record = {
            "test_case": test_name,
            "episode": ep + 1,
            "terminal_reason": terminal_reason,
            "is_success": int(is_success),
            "steps": step_count,
            "reward": ep_reward,
            "final_dist_to_target": final_dist,
            "final_min_dist_to_arm": final_min_dist,
            "final_u_norm": final_u_norm,
            "target_x": float(target_pos[0]),
            "target_y": float(target_pos[1]),
            "target_z": float(target_pos[2]),
            "obs_x": float(obs_pos[0]),
            "obs_y": float(obs_pos[1]),
            "obs_z": float(obs_pos[2]),
            "scenario_type": scenario_type,
            "fixed_scenario": fixed_scenario,
            "obs_amp": obs_amp,
            "obs_freq": obs_freq,
            "success_threshold": SUCCESS_THRESHOLD,
            "max_steps": MAX_STEPS,
            "target_x_range": str(test_case["target_x_range"]),
            "target_y_range": str(test_case["target_y_range"]),
            "target_z_range": str(test_case["target_z_range"]),
            "model_path": model_path,
            "vecnormalize_path": VECNORM_PATH,
        }

        episode_records.append(record)

        print(
            f"[{ep + 1:03d}/{num_episodes}] "
            f"case={test_name:34s} | "
            f"scenario={scenario_type} | "
            f"result={terminal_reason:9s} | "
            f"steps={step_count:3d} | "
            f"reward={ep_reward:8.2f} | "
            f"dist={final_dist:.3f} | "
            f"min_obs={final_min_dist:.3f} | "
            f"target=({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f}) | "
            f"obs_amp={obs_amp:.3f} | "
            f"obs_freq={obs_freq:.3f}"
        )

    elapsed = time.time() - start_time

    total = success_count + collision_count + timeout_count + unknown_count

    success_rate = success_count / total if total > 0 else 0.0
    collision_rate = collision_count / total if total > 0 else 0.0
    timeout_rate = timeout_count / total if total > 0 else 0.0
    unknown_rate = unknown_count / total if total > 0 else 0.0

    rewards = np.array([r["reward"] for r in episode_records], dtype=float)
    steps = np.array([r["steps"] for r in episode_records], dtype=float)
    dists = np.array([r["final_dist_to_target"] for r in episode_records], dtype=float)
    min_dists = np.array([r["final_min_dist_to_arm"] for r in episode_records], dtype=float)

    target_x = np.array([r["target_x"] for r in episode_records], dtype=float)
    target_y = np.array([r["target_y"] for r in episode_records], dtype=float)
    target_z = np.array([r["target_z"] for r in episode_records], dtype=float)

    obs_amp_arr = np.array([r["obs_amp"] for r in episode_records], dtype=float)
    obs_freq_arr = np.array([r["obs_freq"] for r in episode_records], dtype=float)

    def scenario_rate(stats_dict, s):
        if scenario_total[s] <= 0:
            return np.nan
        return stats_dict[s] / scenario_total[s]

    summary = {
        "test_case": test_name,
        "description": test_case["description"],
        "model_path": model_path,
        "vecnormalize_path": VECNORM_PATH,
        "num_episodes": total,
        "success": success_count,
        "collision": collision_count,
        "timeout": timeout_count,
        "unknown": unknown_count,
        "success_rate": success_rate,
        "collision_rate": collision_rate,
        "timeout_rate": timeout_rate,
        "unknown_rate": unknown_rate,
        "mean_reward": float(np.nanmean(rewards)),
        "std_reward": float(np.nanstd(rewards)),
        "mean_steps": float(np.nanmean(steps)),
        "std_steps": float(np.nanstd(steps)),
        "mean_final_dist": float(np.nanmean(dists)),
        "std_final_dist": float(np.nanstd(dists)),
        "mean_final_min_obs": float(np.nanmean(min_dists)),
        "std_final_min_obs": float(np.nanstd(min_dists)),
        "target_x_mean": float(np.nanmean(target_x)),
        "target_y_mean": float(np.nanmean(target_y)),
        "target_z_mean": float(np.nanmean(target_z)),
        "obs_amp_mean": float(np.nanmean(obs_amp_arr)),
        "obs_freq_mean": float(np.nanmean(obs_freq_arr)),
        "scenario0_count": scenario0_count,
        "scenario1_count": scenario1_count,
        "scenario2_count": scenario2_count,
        "scenario0_success_rate": scenario_rate(scenario_success, 0),
        "scenario1_success_rate": scenario_rate(scenario_success, 1),
        "scenario2_success_rate": scenario_rate(scenario_success, 2),
        "scenario0_collision_rate": scenario_rate(scenario_collision, 0),
        "scenario1_collision_rate": scenario_rate(scenario_collision, 1),
        "scenario2_collision_rate": scenario_rate(scenario_collision, 2),
        "scenario0_timeout_rate": scenario_rate(scenario_timeout, 0),
        "scenario1_timeout_rate": scenario_rate(scenario_timeout, 1),
        "scenario2_timeout_rate": scenario_rate(scenario_timeout, 2),
        "elapsed_min": elapsed / 60.0,
        "success_threshold": SUCCESS_THRESHOLD,
        "max_steps": MAX_STEPS,
        "target_x_range": str(test_case["target_x_range"]),
        "target_y_range": str(test_case["target_y_range"]),
        "target_z_range": str(test_case["target_z_range"]),
        "fixed_scenario": (
            -1 if test_case["fixed_scenario"] is None else int(test_case["fixed_scenario"])
        ),
    }

    print("\n" + "=" * 100)
    print(f"📊 Stage7 test summary: {test_name}")
    print(f"   total episodes      : {total}")
    print(f"   success             : {success_count}")
    print(f"   collision           : {collision_count}")
    print(f"   timeout             : {timeout_count}")
    print(f"   unknown             : {unknown_count}")
    print(f"   success_rate        : {success_rate:.3f}")
    print(f"   collision_rate      : {collision_rate:.3f}")
    print(f"   timeout_rate        : {timeout_rate:.3f}")
    print(f"   unknown_rate        : {unknown_rate:.3f}")
    print(f"   mean_reward         : {summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f}")
    print(f"   mean_steps          : {summary['mean_steps']:.2f} +/- {summary['std_steps']:.2f}")
    print(f"   mean_final_dist     : {summary['mean_final_dist']:.3f} m")
    print(f"   mean_final_min_obs  : {summary['mean_final_min_obs']:.3f} m")
    print(
        "   target_mean         : "
        f"({summary['target_x_mean']:.3f}, "
        f"{summary['target_y_mean']:.3f}, "
        f"{summary['target_z_mean']:.3f})"
    )
    print(f"   obs_amp_mean        : {summary['obs_amp_mean']:.3f}")
    print(f"   obs_freq_mean       : {summary['obs_freq_mean']:.3f}")
    print(
        "   scenario counts     : "
        f"s0={scenario0_count}, s1={scenario1_count}, s2={scenario2_count}"
    )
    print(
        "   scenario success    : "
        f"s0={summary['scenario0_success_rate']:.3f}, "
        f"s1={summary['scenario1_success_rate']:.3f}, "
        f"s2={summary['scenario2_success_rate']:.3f}"
    )
    print(
        "   scenario timeout    : "
        f"s0={summary['scenario0_timeout_rate']:.3f}, "
        f"s1={summary['scenario1_timeout_rate']:.3f}, "
        f"s2={summary['scenario2_timeout_rate']:.3f}"
    )
    print(f"   elapsed             : {summary['elapsed_min']:.2f} min")
    print("=" * 100 + "\n")

    if episode_records:
        with open(result_csv, mode="w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(episode_records[0].keys()),
            )
            writer.writeheader()
            writer.writerows(episode_records)

        print(f"✅ Episode CSV saved to: {result_csv}")

    vec_env.close()

    return summary


# ============================================================
# 7. Main
# ============================================================
if __name__ == "__main__":
    model_path = choose_model_path()

    all_summaries = []

    for test_case in TEST_CASES:
        summary = run_test_case(
            model_path=model_path,
            test_case=test_case,
            num_episodes=NUM_EPISODES,
            deterministic=DETERMINISTIC,
        )
        all_summaries.append(summary)

    with open(SUMMARY_CSV, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    print("\n" + "=" * 100)
    print("✅ Stage7 all tests finished.")
    print(f"✅ Summary CSV saved to: {SUMMARY_CSV}")
    print("=" * 100 + "\n")