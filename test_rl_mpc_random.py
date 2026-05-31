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
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"

# Stage6b timeout-fix model
STAGE6B_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6b_timeout_fix_final.zip",
)

STAGE6B_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6b_timeout_fix_interrupted.zip",
)

STAGE6B_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model_stage6b_timeout_fix",
    "best_model.zip",
)

# Stage6 final / continued models
STAGE6_CONTINUED_50K_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k.zip",
)

STAGE6_CONTINUED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued.zip",
)

STAGE6_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_final.zip",
)

STAGE6_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_interrupted.zip",
)

STAGE6_CONTINUED_50K_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k_interrupted.zip",
)

STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_interrupted.zip",
)

# Best models from different training rounds
STAGE6_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model",
    "best_model.zip",
)

STAGE6_CONTINUE_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model_continue",
    "best_model.zip",
)

STAGE6_CONTINUE_50K_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model_continue_50k",
    "best_model.zip",
)

VECNORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")

RESULT_DIR = "./test_results"
RESULT_CSV = os.path.join(
    RESULT_DIR,
    "stage6b_timeout_fix_batch_test_results.csv",
)

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. Test environment
# ============================================================
def make_test_env():
    """
    Stage6b test:
        random target
        random obstacle amplitude / frequency / phase / base
        fixed scenario type: lateral crossing
        success_threshold = 0.08
        max_steps = 360

    注意：
        ur5e_dynamic_env.py 当前应已经包含：
        - w_obs upper bound = 15000
        - distance penalty = 4.0
        - progress reward = 150.0
    """
    return UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=360,
    )


# ============================================================
# 3. Model selection
# ============================================================
def choose_model_path():
    """
    优先测试 Stage6b timeout-fix final model。
    如果不存在，再依次退回到 Stage6b best / Stage6 continued / Stage6 final。
    """
    candidates = [
        ("stage6b timeout-fix final", STAGE6B_FINAL_MODEL_PATH),
        ("stage6b timeout-fix best", STAGE6B_BEST_MODEL_PATH),
        ("stage6b timeout-fix interrupted", STAGE6B_INTERRUPTED_MODEL_PATH),
        ("stage6 continued 50k final", STAGE6_CONTINUED_50K_MODEL_PATH),
        ("stage6 continued 50k best", STAGE6_CONTINUE_50K_BEST_MODEL_PATH),
        ("stage6 continued final", STAGE6_CONTINUED_MODEL_PATH),
        ("stage6 continued best", STAGE6_CONTINUE_BEST_MODEL_PATH),
        ("stage6 final", STAGE6_FINAL_MODEL_PATH),
        ("stage6 best", STAGE6_BEST_MODEL_PATH),
        ("stage6 continued 50k interrupted", STAGE6_CONTINUED_50K_INTERRUPTED_MODEL_PATH),
        ("stage6 continued interrupted", STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH),
        ("stage6 interrupted", STAGE6_INTERRUPTED_MODEL_PATH),
    ]

    for name, path in candidates:
        if os.path.exists(path):
            print(f"✅ Using {name}: {path}")
            return path

    raise FileNotFoundError(
        "No Stage6/Stage6b model was found. Please check ./models_rl_mpc_stage6_obstacle_random."
    )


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
# 4. Batch test without viewer
# ============================================================
def batch_test_model(num_episodes=100, deterministic=True, sleep_time=0.0):
    model_path = choose_model_path()

    raw_env = make_test_env()
    vec_env = DummyVecEnv([lambda: raw_env])

    if os.path.exists(VECNORM_PATH):
        vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"✅ Loaded VecNormalize: {VECNORM_PATH}")
    else:
        print("⚠️ VecNormalize was not found. Raw observations will be used.")

    model = PPO.load(
        model_path,
        env=vec_env,
        device="cpu",
    )

    success_count = 0
    collision_count = 0
    timeout_count = 0
    unknown_count = 0

    episode_records = []

    print("\n" + "=" * 70)
    print("🚀 Starting Stage6b timeout-fix batch test")
    print(f"   episodes      = {num_episodes}")
    print(f"   deterministic = {deterministic}")
    print(f"   model         = {model_path}")
    print(f"   vecnormalize  = {VECNORM_PATH}")
    print("   env           = target random + obstacle random + fixed lateral scenario")
    print("   success_th    = 0.08")
    print("   max_steps     = 360")
    print("=" * 70 + "\n")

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
            obs_amp = float(info.get("obs_amp", obs_amp))
            obs_freq = float(info.get("obs_freq", obs_freq))

            if sleep_time > 0:
                time.sleep(sleep_time)

        if terminal_reason == "success":
            success_count += 1
        elif terminal_reason == "collision":
            collision_count += 1
        elif terminal_reason == "timeout":
            timeout_count += 1
        else:
            unknown_count += 1

        record = {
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
            "obs_amp": obs_amp,
            "obs_freq": obs_freq,
        }

        episode_records.append(record)

        print(
            f"[{ep + 1:03d}/{num_episodes}] "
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

    print("\n" + "=" * 70)
    print("📊 Stage6b timeout-fix batch test statistics")
    print(f"   total episodes      : {total}")
    print(f"   success             : {success_count}")
    print(f"   collision           : {collision_count}")
    print(f"   timeout             : {timeout_count}")
    print(f"   unknown             : {unknown_count}")
    print(f"   success_rate        : {success_rate:.3f}")
    print(f"   collision_rate      : {collision_rate:.3f}")
    print(f"   timeout_rate        : {timeout_rate:.3f}")
    print(f"   unknown_rate        : {unknown_rate:.3f}")
    print(f"   mean_reward         : {np.nanmean(rewards):.2f} +/- {np.nanstd(rewards):.2f}")
    print(f"   mean_steps          : {np.nanmean(steps):.2f} +/- {np.nanstd(steps):.2f}")
    print(f"   mean_final_dist     : {np.nanmean(dists):.3f} m")
    print(f"   mean_final_min_obs  : {np.nanmean(min_dists):.3f} m")
    print(
        "   target_mean         : "
        f"({np.nanmean(target_x):.3f}, "
        f"{np.nanmean(target_y):.3f}, "
        f"{np.nanmean(target_z):.3f})"
    )
    print(f"   obs_amp_mean        : {np.nanmean(obs_amp_arr):.3f}")
    print(f"   obs_freq_mean       : {np.nanmean(obs_freq_arr):.3f}")
    print(f"   elapsed             : {elapsed / 60.0:.2f} min")
    print("=" * 70 + "\n")

    if episode_records:
        with open(RESULT_CSV, mode="w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(episode_records[0].keys()),
            )
            writer.writeheader()
            writer.writerows(episode_records)

        print(f"✅ Test results saved to: {RESULT_CSV}")
    else:
        print("⚠️ No episode records were collected, CSV was not written.")

    vec_env.close()


# ============================================================
# 5. Entry point
# ============================================================
if __name__ == "__main__":
    batch_test_model(
        num_episodes=100,
        deterministic=True,
        sleep_time=0.0,
    )